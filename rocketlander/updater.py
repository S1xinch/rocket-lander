"""Checks GitHub Releases for a newer version and updates the app in place.

Windows (normal and GPU editions) are folder apps. Each release publishes, per edition:
  manifest-<edition>.json   every file in the app with its size, SHA-256 and the pack holding it
  <edition>-pack-*.zip      the app's files, grouped by folder into packs
The app hashes its own files, downloads only the packs holding files that differ, checks every
extracted file against the manifest, and swaps them in after it has closed. If anything is missing
or looks wrong, or the patch would be nearly as big as the whole app, it downloads the full zip.

Windows lets a running .exe or loaded DLL be renamed but not overwritten, so the update
renames each old file aside (*.rlold), moves the new one in, starts the new version and closes.
The leftovers are deleted the next time the app starts.

Older one-file installs (a single RocketLander.exe) move to the folder app on their next update:
the folder goes next to the old exe as "RocketLander", and the old exe is replaced by a shortcut.

macOS: downloads RocketLander-mac.zip, unpacks it with ditto, swaps the .app bundle (the old one
becomes RocketLander.app.old) and reopens it.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

from . import REPO, __version__

# the recent releases, not /releases/latest: GitHub only counts three-part tags as "latest", so it skips 0.8.1.1
API = f"https://api.github.com/repos/{REPO}/releases?per_page=20"
LOCAL_MANIFEST = "update-manifest.json"
FULL_IF_PATCH_OVER = 0.7      # download the full zip instead when the patch is this share of it or more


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


def is_frozen():
    return getattr(sys, "frozen", False)


def is_folder_app():
    """True for the folder builds (exe next to an _internal folder), False for the old one-file exe."""
    return GPU_EDITION or os.path.isdir(os.path.join(os.path.dirname(sys.executable), "_internal"))


def edition():
    if IS_MAC:
        return "mac"
    return "gpu" if GPU_EDITION else "win"


def full_asset():
    """The full download for this install, used for first installs and as the fallback."""
    if IS_MAC:
        return "RocketLander-mac.zip"
    if GPU_EDITION:
        return "RocketLander-GPU-windows.zip"
    return "RocketLander-windows.zip"


def parse_version(tag):
    parts = []
    for p in tag.lstrip("vV").split("."):
        digits = "".join(c for c in p if c.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts + [0] * (3 - len(parts)))


def newest_release(releases):
    """The published (not draft, not pre-release) release with the highest version number."""
    ok = [r for r in releases if not r.get("draft") and not r.get("prerelease") and r.get("tag_name")]
    return max(ok, key=lambda r: parse_version(r["tag_name"]), default={})


def check_latest(timeout=8):
    """Returns dict(version, url, notes, newer, assets) or raises on network errors.
    url is the full download; assets maps every asset name to (url, size)."""
    req = urllib.request.Request(API, headers={"User-Agent": "RocketLander-updater",
                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout, context=SSL) as r:
        data = newest_release(json.load(r))
    tag = data.get("tag_name", "0.0.0")
    assets = {a.get("name", ""): (a.get("browser_download_url"), a.get("size") or 0)
              for a in data.get("assets", [])}
    full = {k.lower(): v for k, v in assets.items()}.get(full_asset().lower())
    return {"version": tag.lstrip("vV"), "url": full[0] if full else None, "notes": data.get("body") or "",
            "newer": parse_version(tag) > parse_version(__version__), "assets": assets}


def app_path():
    """The thing to swap: the .exe on Windows, the .app bundle on macOS."""
    exe = sys.executable
    if IS_MAC:  # .../RocketLander.app/Contents/MacOS/RocketLander
        return os.path.dirname(os.path.dirname(os.path.dirname(exe)))
    return exe


def old_path(app):
    return app + ".old" if IS_MAC else os.path.join(os.path.dirname(app), "RocketLander.old.exe")


def cleanup_old():
    """Remove what the last update left behind: the old exe or .app, and after a move from the
    one-file exe to the folder app, the old exe in the folder above."""
    if not is_frozen():
        return
    app = app_path()
    olds = [old_path(app)]
    if not IS_MAC:
        olds.append(os.path.join(os.path.dirname(os.path.dirname(app)), "RocketLander.old.exe"))
        olds += glob.glob(os.path.join(os.path.dirname(app), "**", "*" + OLD_SUFFIX), recursive=True)
    for old in olds:
        try:
            if os.path.isdir(old):
                shutil.rmtree(old)
            elif os.path.exists(old):
                os.remove(old)
        except OSError:
            pass


def download(url, dest, progress=None, expected_size=None):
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
    size = os.path.getsize(dest)
    if (size != expected_size) if expected_size else size < 1_000_000:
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


# ------------------------------------------------------------------ manifests and patching
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_rel(rel):
    """A manifest path must stay inside the app folder."""
    parts = rel.replace("\\", "/").split("/")
    if not rel or rel.startswith(("/", "\\")) or ":" in rel or any(p in ("", ".", "..") for p in parts):
        raise RuntimeError(f"Unsafe path in update manifest: {rel!r}")
    return os.path.join(*parts)


def read_local_manifest(app_dir):
    try:
        with open(os.path.join(app_dir, LOCAL_MANIFEST)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def plan_patch(manifest, app_dir):
    """Compare the release's manifest with the files on disk.
    Returns (changed files, packs to download, files to delete).
    Hashing the real files (not trusting a saved list) means a half-finished update fixes itself."""
    changed = []
    for rel, info in manifest["files"].items():
        path = os.path.join(app_dir, safe_rel(rel))
        try:
            if os.path.getsize(path) == info["size"] and sha256_file(path) == info["sha256"]:
                continue
        except OSError:
            pass
        changed.append(rel)
    packs = sorted({manifest["files"][rel]["pack"] for rel in changed})
    removed = []
    old = read_local_manifest(app_dir)
    if old and isinstance(old.get("files"), dict):   # only ever delete files an earlier update put there
        removed = sorted(rel for rel in old["files"] if rel not in manifest["files"])
        for rel in removed:
            safe_rel(rel)
    return changed, packs, removed


def build_patch(manifest, changed, pack_files, staging):
    """Extract the changed files from the downloaded packs into staging and check every one."""
    want = {}
    for rel in changed:
        want.setdefault(manifest["files"][rel]["pack"], []).append(rel)
    for pack, rels in want.items():
        with zipfile.ZipFile(pack_files[pack]) as z:
            names = set(z.namelist())
            for rel in rels:
                if rel not in names:
                    raise RuntimeError(f"{pack} is missing {rel}.")
                dest = os.path.join(staging, safe_rel(rel))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(rel) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                info = manifest["files"][rel]
                if os.path.getsize(dest) != info["size"] or sha256_file(dest) != info["sha256"]:
                    raise RuntimeError(f"{rel} failed its check after downloading.")
    with open(os.path.join(staging, LOCAL_MANIFEST), "w") as f:
        json.dump(manifest, f)


OLD_SUFFIX = ".rlold"
LOCK_WAIT = 15.0      # seconds to keep retrying a file something else has open (usually a virus scanner)


def _patient(fn, *args):
    """Windows antivirus opens freshly unpacked files to scan them, and while it does they can't be moved
    or renamed (WinError 32). The scan takes a moment, so wait it out instead of failing the update."""
    end = time.monotonic() + LOCK_WAIT
    while True:
        try:
            return fn(*args)
        except PermissionError:
            if time.monotonic() >= end:
                raise
            time.sleep(0.25)


def swap_in(new_dir, app_dir, removed=()):
    """Move the new files into the app folder while the app is still running. Windows won't let a running
    exe or loaded DLL be overwritten, but it does let it be renamed, so each old file is renamed to
    *.rlold first (cleanup_old deletes them next start). If any step fails, everything done so far is put
    back and the error is raised, so a failed update leaves the app as it was. Copies over, never mirrors,
    and the update manifest goes in last, so it only records a finished swap."""
    done = []                                   # (path, backup or None, new file goes here)

    def set_aside(dest):
        backup, n = dest + OLD_SUFFIX, 1
        while os.path.exists(backup):           # a leftover still in use from the last update
            try:
                os.remove(backup)
            except OSError:
                backup, n = f"{dest}.{n}{OLD_SUFFIX}", n + 1
        _patient(os.replace, dest, backup)
        return backup

    files = []
    for dirpath, _, names in os.walk(new_dir):
        for name in names:
            rel = os.path.relpath(os.path.join(dirpath, name), new_dir)
            files.append(rel)
    files.sort(key=lambda r: r == LOCAL_MANIFEST)
    try:
        for rel in files:
            dest = os.path.join(app_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            backup = set_aside(dest) if os.path.exists(dest) else None
            done.append((dest, backup, True))
            _patient(shutil.move, os.path.join(new_dir, rel), dest)
        for rel in removed:
            dest = os.path.join(app_dir, safe_rel(rel))
            if os.path.isfile(dest):
                done.append((dest, set_aside(dest), False))
    except Exception:
        for path, backup, placed in reversed(done):
            try:
                if placed and os.path.exists(path):
                    os.remove(path)
                if backup:
                    os.replace(backup, path)
            except OSError:
                pass
        raise


def swap_check(out):
    """Build check (--swap-check): swap in copies of the running exe and a loaded DLL, which is the part
    of an update Windows is fussy about, and write down whether it worked."""
    import pygame.base
    app_dir = os.path.dirname(sys.executable)
    tmp = tempfile.mkdtemp(prefix="rocketlander-swapcheck-")
    for f in (sys.executable, pygame.base.__file__):
        dest = os.path.join(tmp, os.path.relpath(f, app_dir))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(f, dest)
    try:
        swap_in(tmp, app_dir)
        msg = "swap ok"
    except Exception as e:
        msg = f"swap failed: {e!r}"
    with open(out, "w") as f:
        f.write(msg + "\n")


def run_swap(new_dir, app_dir, exe, tmp, removed=()):
    """Swap the new files in, then start the new version and close this one."""
    try:
        swap_in(new_dir, app_dir, removed)
    except PermissionError:
        if os.name != "nt":
            raise
        swap_after_exit(new_dir, app_dir, exe, tmp, removed)   # swap_in put everything back first
        os._exit(0)
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.Popen([exe], cwd=app_dir, close_fds=True, env=fresh_env())
    os._exit(0)


def swap_after_exit(new_dir, app_dir, exe, tmp, removed=()):
    """Something still has one of the app's files open (WinError 32) even after waiting. Hand the swap to a
    small script that runs once this app has closed: it ends any copy of the app still running (a leftover
    background process can hold files), copies the new files over, retrying while anything is still locked,
    and starts the new version. The update manifest goes in last, so it only records a finished swap."""
    q = lambda p: '"' + p + '"'
    lines = ["@echo off", ":wait",
             f'tasklist /FI "PID eq {os.getpid()}" 2>nul | find "{os.getpid()}" >nul',
             "if not errorlevel 1 (ping -n 2 127.0.0.1 >nul & goto wait)",
             f"taskkill /F /IM {q(os.path.basename(exe))} >nul 2>&1",
             f"robocopy {q(new_dir)} {q(app_dir)} /E /MOVE /XF {LOCAL_MANIFEST} /R:60 /W:1 /NFL /NDL /NJH /NJS /NP >nul"]
    lines += [f"del /f /q {q(os.path.join(app_dir, safe_rel(r)))} >nul 2>&1" for r in removed]
    if os.path.exists(os.path.join(new_dir, LOCAL_MANIFEST)):
        lines.append(f"move /y {q(os.path.join(new_dir, LOCAL_MANIFEST))} {q(os.path.join(app_dir, LOCAL_MANIFEST))} >nul")
    lines += [f'start "" /d {q(app_dir)} {q(exe)}', f"rmdir /s /q {q(tmp)} >nul 2>&1"]
    script = os.path.join(tempfile.gettempdir(), f"rocketlander-swap-{os.getpid()}.cmd")
    with open(script, "w") as f:
        f.write("\r\n".join(lines) + "\r\n")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(["cmd", "/c", script], close_fds=True, env=fresh_env(), creationflags=flags)
    return script


def fetch_manifest(info, tmp):
    name = f"manifest-{edition()}.json"
    asset = info.get("assets", {}).get(name)
    if not asset:
        return None
    path = os.path.join(tmp, name)
    download(asset[0], path, expected_size=asset[1] or None)
    with open(path) as f:
        manifest = json.load(f)
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise RuntimeError("Update manifest is empty.")
    return manifest


def try_patch(info, app_dir, tmp, progress=None, status=None):
    """Patch the folder app in place. Returns False when a full download is the better choice."""
    manifest = fetch_manifest(info, tmp)
    if not manifest:
        return False
    if status:
        status("Checking which files changed...")
    changed, packs, removed = plan_patch(manifest, app_dir)
    assets = info.get("assets", {})
    if any(p not in assets for p in packs):
        return False
    patch_bytes = sum(assets[p][1] for p in packs)
    full = assets.get(full_asset())
    if full and full[1] and patch_bytes >= FULL_IF_PATCH_OVER * full[1]:
        return False
    total = max(patch_bytes, 1)
    done = 0
    pack_files = {}
    for p in packs:
        if status:
            status(f"Downloading {len(packs)} changed part{'s' * (len(packs) != 1)} "
                   f"({patch_bytes / 1e6:.0f} MB instead of {(full[1] if full else 0) / 1e6:.0f} MB)...")
        dest = os.path.join(tmp, p)
        size = assets[p][1]
        download(assets[p][0], dest, expected_size=size or None,
                 progress=(lambda f, d=done, s=size: progress((d + f * s) / total)) if progress else None)
        done += size
        pack_files[p] = dest
    staging = os.path.join(tmp, "new")
    os.makedirs(staging, exist_ok=True)
    build_patch(manifest, changed, pack_files, staging)
    for p in pack_files.values():
        os.remove(p)
    exe = os.path.join(app_dir, manifest.get("exe") or os.path.basename(sys.executable))
    run_swap(staging, app_dir, exe, tmp, removed)
    return True


def install_folder_full(url, app_dir, exe_name, tmp, progress=None, info=None):
    """Download the whole zip and copy it over the app folder."""
    zipf = os.path.join(tmp, "full.zip")
    download(url, zipf, progress)
    with zipfile.ZipFile(zipf) as z:
        z.extractall(os.path.join(tmp, "unzipped"))
    os.remove(zipf)
    found = glob.glob(os.path.join(tmp, "unzipped", "**", exe_name), recursive=True)
    if not found:
        raise RuntimeError(f"Update zip has no {exe_name} in it.")
    new_dir = os.path.dirname(found[0])
    removed = ()
    try:   # with the manifest, files the new version dropped can be cleaned up too
        manifest = fetch_manifest(info or {}, tmp)
        if manifest:
            with open(os.path.join(new_dir, LOCAL_MANIFEST), "w") as f:
                json.dump(manifest, f)
            old = read_local_manifest(app_dir)
            if old and isinstance(old.get("files"), dict):
                removed = [r for r in old["files"] if r not in manifest["files"] and safe_rel(r)]
    except Exception:
        pass
    return new_dir, removed


def install_folder(info, progress=None, status=None):
    app_dir = os.path.dirname(sys.executable)
    exe_name = os.path.basename(sys.executable)
    tmp = tempfile.mkdtemp(prefix="rocketlander-update-")
    try:
        if try_patch(info, app_dir, tmp, progress, status):
            return
    except Exception as e:
        if status:
            status(f"Patch didn't work ({e}), downloading the full app instead...")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp = tempfile.mkdtemp(prefix="rocketlander-update-")
    if not info.get("url"):
        raise RuntimeError("This release has no download for this edition yet.")
    if status:
        status("Downloading the full app...")
    new_dir, removed = install_folder_full(info["url"], app_dir, exe_name, tmp, progress, info)
    run_swap(new_dir, app_dir, sys.executable, tmp, removed)


def shortcut_command(lnk, target):
    """PowerShell that makes a Windows shortcut."""
    q = lambda s: "'" + s.replace("'", "''") + "'"
    return ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut(" + q(lnk) + ");"
            "$s.TargetPath=" + q(target) + ";$s.WorkingDirectory=" + q(os.path.dirname(target)) + ";$s.Save()")


def migrate_onefile(info, progress=None, status=None):
    """Move an old one-file install to the folder app, which can be patched from then on."""
    url = info.get("url")
    if not url:
        raise RuntimeError("This release has no folder download yet.")
    exe = sys.executable
    folder = os.path.dirname(exe)
    tmp = tempfile.mkdtemp(prefix="rocketlander-update-")
    if status:
        status("Moving to the folder version of the app (one time only)...")
    new_dir, _ = install_folder_full(url, folder, "RocketLander.exe", tmp, progress, info)
    dest = os.path.join(folder, "RocketLander")
    n = 2
    while os.path.exists(dest) and not os.path.isdir(os.path.join(dest, "_internal")):
        dest = os.path.join(folder, f"RocketLander {n}")   # never touch a folder that isn't ours
        n += 1
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    shutil.move(new_dir, dest)
    new_exe = os.path.join(dest, "RocketLander.exe")
    old = old_path(exe)
    if os.path.exists(old):
        os.remove(old)
    os.replace(exe, old)   # the new app deletes this when it starts
    lnk = os.path.join(folder, "Rocket Lander.lnk")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", shortcut_command(lnk, new_exe)],
                       timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        pass
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.Popen([new_exe], close_fds=True, env=fresh_env(), cwd=dest)
    os._exit(0)


def install(info, progress=None, status=None):
    """Download and swap in the new version, then restart. Only works for the packaged app.
    info is what check_latest returned."""
    if not is_frozen():
        raise RuntimeError("Running from source: update with 'git pull' instead.")
    if IS_MAC:
        install_mac(info["url"], progress)
    elif is_folder_app():
        install_folder(info, progress, status)
    else:
        migrate_onefile(info, progress, status)


def install_mac(url, progress=None):
    app = app_path()
    old = old_path(app)
    tmp = tempfile.mkdtemp(prefix="rocketlander-update-")
    zipf = os.path.join(tmp, "RocketLander-mac.zip")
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
    os._exit(0)
