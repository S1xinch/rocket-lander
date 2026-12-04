import json
import os
import shutil
import sys
import zipfile

import pytest

from rocketlander import updater

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import make_update_packs  # noqa: E402


@pytest.fixture
def fake_frozen(monkeypatch):
    launched = []
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(updater.subprocess, "Popen", lambda args, **k: launched.append(args))
    monkeypatch.setattr(updater.subprocess, "run", lambda args, **k: launched.append(args))
    monkeypatch.setattr(updater.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    return launched


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode())


def make_app(root, exe, files):
    for rel, data in files.items():
        write(os.path.join(root, *rel.split("/")), data)
    write(os.path.join(root, exe), files.get(exe, b"exe"))
    return root


def release(tmp_path, app_dir, edition, exe, version="9.9.9", full_name=None):
    """Build the patch files and a full zip like the release workflow, as file:// assets."""
    out = tmp_path / "release"
    make_update_packs.make(str(app_dir), edition, exe, version, str(out))
    full_name = full_name or ("RocketLander-GPU-windows.zip" if edition == "gpu" else "RocketLander-windows.zip")
    shutil.make_archive(str(out / full_name)[:-4], "zip", os.path.dirname(app_dir), os.path.basename(app_dir))
    assets = {p.name: (p.as_uri(), p.stat().st_size) for p in out.iterdir()}
    return {"version": version, "url": assets[full_name][0], "assets": assets, "newer": True, "notes": ""}


def test_pack_grouping_splits_big_folders(monkeypatch):
    monkeypatch.setattr(make_update_packs, "PACK_LIMIT", 100)
    files = [("_internal/nvidia/cublas/a.dll", 80), ("_internal/nvidia/cudart/b.dll", 60),
             ("_internal/numpy/c.pyd", 10), ("_internal/python312.dll", 30)]
    groups = make_update_packs.group(files)
    assert groups["_internal/nvidia/cublas"] == ["_internal/nvidia/cublas/a.dll"]
    assert groups["_internal/nvidia/cudart"] == ["_internal/nvidia/cudart/b.dll"]
    assert groups["_internal/files"] == ["_internal/python312.dll"]
    assert make_update_packs.pack_name("gpu", "_internal/nvidia/cublas") == "gpu-pack-_internal.nvidia.cublas.zip"


def test_patch_downloads_only_changed_packs(tmp_path, monkeypatch, fake_frozen):
    monkeypatch.setattr(updater, "IS_MAC", False)
    monkeypatch.setattr(updater, "GPU_EDITION", True)
    monkeypatch.setattr(make_update_packs, "PACK_LIMIT", 1000)
    big = os.urandom(5000)
    old = {"_internal/nvidia/cublas.dll": big, "_internal/numpy/core.pyd": b"numpy1",
           "_internal/dropped.txt": b"bye", "RocketLander-GPU.exe": b"exe v1"}
    installed = make_app(str(tmp_path / "Games" / "RocketLander-GPU"), "RocketLander-GPU.exe", old)
    release(tmp_path / "r1", installed, "gpu", "RocketLander-GPU.exe", "1.0.0")   # writes its update-manifest.json
    user_file = os.path.join(installed, "my notes.txt")
    write(user_file, "keep me")

    new = dict(old, **{"RocketLander-GPU.exe": b"exe v2", "_internal/numpy/core.pyd": b"numpy2",
                       "_internal/numpy/new.pyd": b"added"})
    del new["_internal/dropped.txt"]
    build = make_app(str(tmp_path / "build" / "RocketLander-GPU"), "RocketLander-GPU.exe", new)
    info = release(tmp_path / "r2", build, "gpu", "RocketLander-GPU.exe", "2.0.0")
    monkeypatch.setattr(sys, "executable", os.path.join(installed, "RocketLander-GPU.exe"))

    fetched = []
    real_download = updater.download
    monkeypatch.setattr(updater, "download", lambda url, *a, **k: (fetched.append(os.path.basename(url)),
                                                                   real_download(url, *a, **k)))
    with pytest.raises(SystemExit):
        updater.install(info)
    assert "RocketLander-GPU-windows.zip" not in fetched                 # no full download
    assert not any("nvidia" in f for f in fetched)                       # the big unchanged pack stayed put
    exe = os.path.join(installed, "RocketLander-GPU.exe")
    assert fake_frozen == [[exe]]                                        # new version started straight away
    assert open(exe + ".rlold", "rb").read() == b"exe v1"                # running exe renamed aside, not overwritten
    assert open(os.path.join(installed, "RocketLander-GPU.exe"), "rb").read() == b"exe v2"
    assert open(os.path.join(installed, "_internal", "numpy", "new.pyd"), "rb").read() == b"added"
    assert not os.path.exists(os.path.join(installed, "_internal", "dropped.txt"))
    assert open(user_file).read() == "keep me"                           # never deletes files it didn't install
    manifest = json.load(open(os.path.join(installed, "update-manifest.json")))
    assert updater.plan_patch(manifest, installed) == ([], [], [])       # now matches the release exactly
    updater.cleanup_old()                                                # next start tidies the leftovers
    assert not [f for _, _, fs in os.walk(installed) for f in fs if f.endswith(".rlold")]


def test_corrupt_pack_falls_back_to_full_download(tmp_path, monkeypatch, fake_frozen):
    monkeypatch.setattr(updater, "IS_MAC", False)
    monkeypatch.setattr(updater, "GPU_EDITION", False)
    exe = os.urandom(1_200_000)   # same exe in both, so the patch is small and gets tried
    installed = make_app(str(tmp_path / "RocketLander"), "RocketLander.exe",
                         {"_internal/a.pyd": b"a1", "RocketLander.exe": exe})
    build = make_app(str(tmp_path / "build" / "RocketLander"), "RocketLander.exe",
                     {"_internal/a.pyd": b"a2", "RocketLander.exe": exe})
    info = release(tmp_path, build, "win", "RocketLander.exe")
    pack = [n for n in info["assets"] if n.startswith("win-pack-") and n != "win-pack-app.zip"][0]
    path = info["assets"][pack][0][len("file://"):]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("_internal/a.pyd", b"tampered")                        # wrong hash, same name
    info["assets"][pack] = (info["assets"][pack][0], os.path.getsize(path))
    monkeypatch.setattr(sys, "executable", os.path.join(installed, "RocketLander.exe"))
    statuses = []
    with pytest.raises(SystemExit):
        updater.install(info, status=statuses.append)
    assert any("full app" in s for s in statuses)
    assert open(os.path.join(installed, "_internal", "a.pyd"), "rb").read() == b"a2"


def test_failed_swap_puts_everything_back(tmp_path, monkeypatch):
    app = make_app(str(tmp_path / "app"), "RocketLander.exe", {"_internal/a.pyd": b"a1", "_internal/b.pyd": b"b1"})
    new = make_app(str(tmp_path / "new"), "RocketLander.exe",
                   {"RocketLander.exe": b"exe2", "_internal/a.pyd": b"a2", "_internal/b.pyd": b"b2"})
    real_move = updater.shutil.move

    def move(src, dst):
        if dst.endswith("b.pyd"):
            raise PermissionError("in use")
        return real_move(src, dst)
    monkeypatch.setattr(updater.shutil, "move", move)
    monkeypatch.setattr(updater, "LOCK_WAIT", 0.3)
    with pytest.raises(PermissionError):
        updater.swap_in(new, app, removed=["_internal/a.pyd"])
    got = {f: open(os.path.join(dp, f), "rb").read() for dp, _, fs in os.walk(app) for f in fs}
    assert got == {"RocketLander.exe": b"exe", "a.pyd": b"a1", "b.pyd": b"b1"}


def test_unsafe_manifest_paths_are_refused():
    for bad in ["../evil.dll", "/etc/passwd", "C:/Windows/x.dll", "a/../../b", ""]:
        with pytest.raises(RuntimeError):
            updater.safe_rel(bad)
    assert updater.safe_rel("_internal/a.dll") == os.path.join("_internal", "a.dll")


def test_onefile_install_moves_to_folder_app(tmp_path, monkeypatch, fake_frozen):
    monkeypatch.setattr(updater, "IS_MAC", False)
    monkeypatch.setattr(updater, "GPU_EDITION", False)
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    exe = downloads / "RocketLander.exe"
    exe.write_text("old onefile")
    monkeypatch.setattr(sys, "executable", str(exe))
    build = make_app(str(tmp_path / "build" / "RocketLander"), "RocketLander.exe",
                     {"_internal/a.pyd": b"a", "RocketLander.exe": os.urandom(1_200_000)})
    info = release(tmp_path, build, "win", "RocketLander.exe")
    assert not updater.is_folder_app()
    with pytest.raises(SystemExit):
        updater.install(info)
    new_exe = downloads / "RocketLander" / "RocketLander.exe"
    assert new_exe.stat().st_size == 1_200_000 and (downloads / "RocketLander" / "_internal" / "a.pyd").exists()
    assert (downloads / "RocketLander" / "update-manifest.json").exists()
    assert (downloads / "RocketLander.old.exe").read_text() == "old onefile" and not exe.exists()
    assert fake_frozen[0][0] == "powershell" and "Rocket Lander.lnk" in fake_frozen[0][-1]
    assert fake_frozen[-1] == [str(new_exe)]
    monkeypatch.setattr(sys, "executable", str(new_exe))   # the new app tidies the old exe away
    updater.cleanup_old()
    assert not (downloads / "RocketLander.old.exe").exists()


def test_onefile_migration_never_overwrites_someone_elses_folder(tmp_path, monkeypatch, fake_frozen):
    monkeypatch.setattr(updater, "IS_MAC", False)
    monkeypatch.setattr(updater, "GPU_EDITION", False)
    (tmp_path / "RocketLander").mkdir()
    (tmp_path / "RocketLander" / "save.dat").write_text("mine")
    exe = tmp_path / "RocketLander.exe"
    exe.write_text("old")
    monkeypatch.setattr(sys, "executable", str(exe))
    build = make_app(str(tmp_path / "build" / "RocketLander"), "RocketLander.exe",
                     {"RocketLander.exe": os.urandom(1_200_000)})
    with pytest.raises(SystemExit):
        updater.install(release(tmp_path, build, "win", "RocketLander.exe"))
    assert (tmp_path / "RocketLander" / "save.dat").read_text() == "mine"
    assert (tmp_path / "RocketLander 2" / "RocketLander.exe").exists()


def test_mac_swap(tmp_path, monkeypatch, fake_frozen):
    monkeypatch.setattr(updater, "IS_MAC", True)
    app = tmp_path / "Applications" / "RocketLander.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "MacOS" / "RocketLander").write_text("old")
    monkeypatch.setattr(sys, "executable", str(app / "Contents" / "MacOS" / "RocketLander"))
    build = tmp_path / "build" / "RocketLander.app" / "Contents" / "MacOS"
    build.mkdir(parents=True)
    (build / "RocketLander").write_bytes(os.urandom(1_200_000))
    zpath = tmp_path / "RocketLander-mac.zip"
    shutil.make_archive(str(zpath)[:-4], "zip", tmp_path / "build")
    # ditto only exists on macOS: unzip with python instead
    monkeypatch.setattr(updater.subprocess, "run",
                        lambda args, **k: zipfile.ZipFile(args[3]).extractall(args[4]))
    with pytest.raises(SystemExit):
        updater.install({"url": zpath.as_uri(), "assets": {}})
    assert (app / "Contents" / "MacOS" / "RocketLander").stat().st_size == 1_200_000
    assert (tmp_path / "Applications" / "RocketLander.app.old").is_dir()
    assert fake_frozen == [["open", "-n", str(app)]]
    updater.cleanup_old()
    assert not (tmp_path / "Applications" / "RocketLander.app.old").exists()


def test_restart_drops_old_app_environment(monkeypatch):
    monkeypatch.setenv("_PYI_APPLICATION_HOME_DIR", r"C:\Temp\_MEI123")
    monkeypatch.setenv("_MEIPASS2", r"C:\Temp\_MEI123")
    monkeypatch.setenv("PATH", "keep-me")
    env = updater.fresh_env()
    assert "_PYI_APPLICATION_HOME_DIR" not in env and "_MEIPASS2" not in env
    assert env["PYINSTALLER_RESET_ENVIRONMENT"] == "1" and env["PATH"] == "keep-me"


def test_app_starts_only_one_update_at_a_time(monkeypatch):
    import os
    import threading
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from rocketlander import app as A
    calls, release = [], threading.Event()
    monkeypatch.setattr(A.updater, "is_frozen", lambda: True)
    monkeypatch.setattr(A.updater, "install", lambda info, **kw: (calls.append(1), release.wait(5)))
    a = A.App(selftest=True)
    a.update_info = {"version": "9.9.9", "url": "https://example.invalid/x.zip", "assets": {}}
    a.install_update()
    a.install_update()          # a second click (or the banner, or an automatic check) while downloading
    a.check_updates(True)
    release.set()
    for t in threading.enumerate():
        if t is not threading.current_thread() and t.daemon:
            t.join(1)
    assert calls == [1] and a.update_dismissed


def test_four_part_versions_order_correctly():
    from rocketlander.updater import parse_version as v
    assert v("0.8.1") < v("v0.8.1.1") < v("0.8.2") < v("0.9.0")


def test_newest_release_picks_highest_version_not_githubs_latest():
    from rocketlander.updater import newest_release
    rels = [{"tag_name": "v0.8.1"}, {"tag_name": "v0.8.1.1"}, {"tag_name": "v0.9.0", "draft": True},
            {"tag_name": "v0.9.1", "prerelease": True}, {"tag_name": "v0.8.0"}]
    assert newest_release(rels)["tag_name"] == "v0.8.1.1"
    assert newest_release([]) == {}


def test_swap_waits_for_a_virus_scan_to_let_go(tmp_path, monkeypatch):
    app = make_app(str(tmp_path / "app"), "RocketLander.exe", {"_internal/a.pyd": b"a1"})
    new = make_app(str(tmp_path / "new"), "RocketLander.exe", {"RocketLander.exe": b"exe2", "_internal/a.pyd": b"a2"})
    real_move, busy = updater.shutil.move, [3]

    def move(src, dst):
        if dst.endswith("a.pyd") and busy[0]:
            busy[0] -= 1
            raise PermissionError(32, "being used by another process")
        return real_move(src, dst)
    monkeypatch.setattr(updater.shutil, "move", move)
    updater.swap_in(new, app)
    assert open(os.path.join(app, "_internal", "a.pyd"), "rb").read() == b"a2"
    assert open(os.path.join(app, "RocketLander.exe"), "rb").read() == b"exe2"


def test_locked_file_hands_the_swap_to_a_script_after_exit(tmp_path, monkeypatch):
    app = make_app(str(tmp_path / "app"), "RocketLander.exe", {"_internal/a.pyd": b"a1"})
    new = make_app(str(tmp_path / "new"), "RocketLander.exe", {"RocketLander.exe": b"exe2"})
    open(os.path.join(new, updater.LOCAL_MANIFEST), "w").write("{}")
    started = []
    monkeypatch.setattr(updater, "swap_in", lambda *a: (_ for _ in ()).throw(PermissionError(32, "in use")))
    monkeypatch.setattr(updater.os, "name", "nt")
    monkeypatch.setattr(updater.subprocess, "Popen", lambda cmd, **kw: started.append(cmd))
    monkeypatch.setattr(updater.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    exe = os.path.join(app, "RocketLander.exe")
    with pytest.raises(SystemExit):
        updater.run_swap(new, app, exe, str(tmp_path / "tmp"), removed=["_internal/old.pyd"])
    assert started[0][:2] == ["cmd", "/c"]
    script = open(started[0][2]).read()
    assert "robocopy" in script and "taskkill" in script and "old.pyd" in script
    assert script.index("robocopy") < script.index(updater.LOCAL_MANIFEST + '"') < script.index("start ")
