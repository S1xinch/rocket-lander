"""Checks GitHub Releases for a newer version and swaps the running .exe in place.

Windows lets a running .exe be renamed but not overwritten, so the update does:
  1. download the new exe next to the current one (RocketLander.new.exe)
  2. rename the running exe to RocketLander.old.exe
  3. rename the new exe to the original name and start it
  4. the new copy deletes RocketLander.old.exe when it starts
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request

from . import EXE_NAME, REPO, __version__

API = f"https://api.github.com/repos/{REPO}/releases/latest"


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
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    tag = data.get("tag_name", "0.0.0")
    url = None
    for asset in data.get("assets", []):
        if asset.get("name", "").lower() == EXE_NAME.lower():
            url = asset.get("browser_download_url")
    return {"version": tag.lstrip("vV"), "url": url, "notes": data.get("body") or "",
            "newer": parse_version(tag) > parse_version(__version__)}


def cleanup_old():
    if not is_frozen():
        return
    old = os.path.join(os.path.dirname(sys.executable), "RocketLander.old.exe")
    try:
        if os.path.exists(old):
            os.remove(old)
    except OSError:
        pass


def install(url, progress=None):
    """Download and swap in the new exe, then restart. Only works for the packaged exe."""
    if not is_frozen():
        raise RuntimeError("Running from source: update with 'git pull' instead.")
    exe = sys.executable
    folder = os.path.dirname(exe)
    new = os.path.join(folder, "RocketLander.new.exe")
    old = os.path.join(folder, "RocketLander.old.exe")
    req = urllib.request.Request(url, headers={"User-Agent": "RocketLander-updater"})
    with urllib.request.urlopen(req, timeout=30) as r, open(new, "wb") as f:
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
    if os.path.getsize(new) < 1_000_000:
        os.remove(new)
        raise RuntimeError("Download looks incomplete, update cancelled.")
    if os.path.exists(old):
        os.remove(old)
    os.replace(exe, old)
    os.replace(new, exe)
    subprocess.Popen([exe], close_fds=True)
    os._exit(0)
