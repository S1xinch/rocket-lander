"""Checks GitHub Releases for a newer version and swaps the running app in place.

Windows lets a running .exe be renamed but not overwritten, so the update:
  1. downloads the new exe next to the current one (RocketLander.new.exe)
  2. renames the running exe to RocketLander.old.exe
  3. renames the new exe to the original name and starts it
  4. the new copy deletes RocketLander.old.exe when it starts

macOS: downloads RocketLander-mac.zip, unpacks it with ditto, swaps the .app bundle
the same way (old one becomes RocketLander.app.old) and reopens it.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.request

from . import REPO, __version__

API = f"https://api.github.com/repos/{REPO}/releases/latest"


def _ssl_context():
    """Trust the system's certificates plus certifi's. A packaged app can't always find the system's
    (every HTTPS call then fails), and antivirus or work networks may add their own to the system store."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


SSL = _ssl_context()
IS_MAC = sys.platform == "darwin"
GPU_EDITION = os.path.basename(sys.executable).lower().startswith("rocketlander-gpu")
if IS_MAC:
    ASSET = "RocketLander-mac.zip"
elif GPU_EDITION:
    ASSET = "RocketLander-GPU-windows.zip"
else:
    ASSET = "RocketLander.exe"


def is_frozen():
    return getattr(sys, "frozen", False)


def parse_version(tag):
    parts = []
    for p in tag.lstrip("vV").split("."):
        digits = "".join(c for c in p if c.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts + [0] * (3 - len(parts)))


def check_latest(timeout=8):
    """Returns dict(version, url, notes, newer) or raises on network errors."""
    req = urllib.request.Request(API, headers={"User-Agent": "RocketLander-updater",
                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout, context=SSL) as r:
        data = json.load(r)
    tag = data.get("tag_name", "0.0.0")
    url = None
    for asset in data.get("assets", []):
        if asset.get("name", "").lower() == ASSET.lower():
            url = asset.get("browser_download_url")
    return {"version": tag.lstrip("vV"), "url": url, "notes": data.get("body") or "",
            "newer": parse_version(tag) > parse_version(__version__)}


def app_path():
    """The thing to swap: the .exe on Windows, the .app bundle on macOS."""
    exe = sys.executable
    if IS_MAC:  # .../RocketLander.app/Contents/MacOS/RocketLander
        return os.path.dirname(os.path.dirname(os.path.dirname(exe)))
    return exe


def old_path(app):
    return app + ".old" if IS_MAC else os.path.join(os.path.dirname(app), "RocketLander.old.exe")


def cleanup_old():
    if not is_frozen():
        return
    old = old_path(app_path())
    try:
        if os.path.isdir(old):
            shutil.rmtree(old)
        elif os.path.exists(old):
            os.remove(old)
    except OSError:
        pass


def download(url, dest, progress=None):
    req = urllib.request.Request(url, headers={"User-Agent": "RocketLander-updater"})
    with urllib.request.urlopen(req, timeout=30, context=SSL) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(done / total)
    if os.path.getsize(dest) < 1_000_000:
        os.remove(dest)
        raise RuntimeError("Download looks incomplete, update cancelled.")


def fresh_env():
    """Environment for starting the new version as a separate app.

    A packaged app keeps notes in its environment about the temporary folder it unpacked into.
    If the restarted app inherits them it tries to run from the old copy's folder, which is being
    deleted, and fails with "Failed to start embedded python interpreter". So drop them."""
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("_PYI") or k.startswith("_MEIPASS") or k == "TCL_LIBRARY" or k == "TK_LIBRARY")}
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def swap_script(pid, new_dir, app_dir, exe, tmp):
    """Windows batch file: wait for this app to close, copy the new files over it, start it again.
    Copies over (robocopy /E), never mirrors, so nothing else in the folder can be deleted."""
    return "\r\n".join([
        "@echo off",
        ":wait",
        f'tasklist /FI "PID eq {pid}" | find "{pid}" >nul && (timeout /t 1 /nobreak >nul & goto wait)',
        f'robocopy "{new_dir}" "{app_dir}" /E /IS /IT /NFL /NDL /NJH /NJS /NP >nul',
        f'start "" "{exe}"',
        f'rmdir /s /q "{tmp}"',
        'del "%~f0"',
    ])


def install_gpu_edition(url, progress=None):
    import zipfile
    tmp = tempfile.mkdtemp(prefix="rocketlander-update-")
    zipf = os.path.join(tmp, ASSET)
    download(url, zipf, progress)
    with zipfile.ZipFile(zipf) as z:
        z.extractall(os.path.join(tmp, "new"))
    found = glob.glob(os.path.join(tmp, "new", "**", "RocketLander-GPU.exe"), recursive=True)
    if not found:
        raise RuntimeError("Update zip has no RocketLander-GPU.exe in it.")
    new_dir = os.path.dirname(found[0])
    app_dir = os.path.dirname(sys.executable)
    bat = os.path.join(tmp, "swap.bat")
    with open(bat, "w") as f:
        f.write(swap_script(os.getpid(), new_dir, app_dir, sys.executable, tmp))
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(["cmd", "/c", bat], creationflags=flags, close_fds=True, env=fresh_env())
    os._exit(0)


def install(url, progress=None):
    """Download and swap in the new version, then restart. Only works for the packaged app."""
    if not is_frozen():
        raise RuntimeError("Running from source: update with 'git pull' instead.")
    app = app_path()
    old = old_path(app)
    folder = os.path.dirname(app)
    if GPU_EDITION:
        install_gpu_edition(url, progress)
        return
    if IS_MAC:
        tmp = tempfile.mkdtemp(prefix="rocketlander-update-")
        zipf = os.path.join(tmp, ASSET)
        download(url, zipf, progress)
        subprocess.run(["ditto", "-x", "-k", zipf, tmp], check=True)  # keeps symlinks and permissions
        new = os.path.join(tmp, "RocketLander.app")
        if not os.path.isdir(new):
            raise RuntimeError("Update zip has no RocketLander.app in it.")
        if os.path.exists(old):
            shutil.rmtree(old)
        os.replace(app, old)
        shutil.move(new, app)
        subprocess.Popen(["open", "-n", app], env=fresh_env())
    else:
        new = os.path.join(folder, "RocketLander.new.exe")
        download(url, new, progress)
        if os.path.exists(old):
            os.remove(old)
        os.replace(app, old)
        os.replace(new, app)
        subprocess.Popen([app], close_fds=True, env=fresh_env())
    os._exit(0)
