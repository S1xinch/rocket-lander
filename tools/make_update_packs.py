"""Make the patch-update files for one built app folder.

    python tools/make_update_packs.py dist/RocketLander-GPU gpu RocketLander-GPU.exe 0.6.0 dist/update

Writes manifest-<edition>.json (every file's size, SHA-256 and pack) and <edition>-pack-*.zip.
Files are grouped by folder; a folder bigger than PACK_LIMIT is split into its subfolders, so a
change to one library only re-downloads that library. The exe gets a pack of its own, because
it holds the app's own code and changes every release.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import zipfile

PACK_LIMIT = 48 * 1024 * 1024
MAX_DEPTH = 4


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files(root):
    out = []
    for dirpath, _, names in os.walk(root):
        for n in names:
            full = os.path.join(dirpath, n)
            out.append((os.path.relpath(full, root).replace(os.sep, "/"), os.path.getsize(full)))
    return sorted(out)


def group(files, prefix="", depth=0):
    """files: [(rel, size)] all under prefix. Returns {group name: [rel, ...]}."""
    if sum(s for _, s in files) <= PACK_LIMIT or depth >= MAX_DEPTH:
        return {prefix.rstrip("/") or "root": [r for r, _ in files]}
    loose, sub = [], {}
    for rel, size in files:
        rest = rel[len(prefix):]
        if "/" in rest:
            sub.setdefault(rest.split("/", 1)[0], []).append((rel, size))
        else:
            loose.append((rel, size))
    groups = {}
    if loose:
        groups[(prefix.rstrip("/") or "root") + "/files"] = [r for r, _ in loose]
    for name, items in sub.items():
        groups.update(group(items, prefix + name + "/", depth + 1))
    return groups


def pack_name(edition, group_name):
    return f"{edition}-pack-" + re.sub(r"[^A-Za-z0-9_-]+", ".", group_name).strip(".") + ".zip"


def make(app_dir, edition, exe, version, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = [(r, s) for r, s in list_files(app_dir) if r != "update-manifest.json"]
    if not any(r == exe for r, _ in files):
        raise SystemExit(f"{exe} not found in {app_dir}")
    groups = group([(r, s) for r, s in files if r != exe])
    groups["app"] = [exe]
    sizes = dict(files)
    manifest = {"version": version, "edition": edition, "exe": exe, "files": {}, "packs": {}}
    for gname, rels in sorted(groups.items()):
        pname = pack_name(edition, gname)
        if pname in manifest["packs"]:
            raise SystemExit(f"Two groups map to the same pack name {pname}")
        path = os.path.join(out_dir, pname)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for rel in rels:
                z.write(os.path.join(app_dir, *rel.split("/")), rel)
                manifest["files"][rel] = {"size": sizes[rel], "sha256": sha256_file(os.path.join(app_dir, *rel.split("/"))),
                                          "pack": pname}
        manifest["packs"][pname] = {"size": os.path.getsize(path), "files": len(rels)}
    with open(os.path.join(out_dir, f"manifest-{edition}.json"), "w") as f:
        json.dump(manifest, f, indent=0, sort_keys=True)
    with open(os.path.join(app_dir, "update-manifest.json"), "w") as f:   # ships inside the app too
        json.dump(manifest, f, sort_keys=True)
    total = sum(p["size"] for p in manifest["packs"].values())
    print(f"{edition}: {len(manifest['files'])} files in {len(manifest['packs'])} packs, {total / 1e6:.0f} MB")
    for name, p in sorted(manifest["packs"].items(), key=lambda kv: -kv[1]["size"])[:12]:
        print(f"  {name}: {p['size'] / 1e6:.1f} MB, {p['files']} files")
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    make(*sys.argv[1:])
