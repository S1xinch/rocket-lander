import os
import shutil
import sys
import zipfile

import pytest

from rocketlander import updater


@pytest.fixture
def fake_frozen(monkeypatch):
    launched = []
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(updater.subprocess, "Popen", lambda args, **k: launched.append(args))
    monkeypatch.setattr(updater.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    return launched


def test_windows_swap(tmp_path, monkeypatch, fake_frozen):
    monkeypatch.setattr(updater, "IS_MAC", False)
    exe = tmp_path / "RocketLander.exe"
    exe.write_text("old")
    new = tmp_path / "srv.exe"
    new.write_bytes(os.urandom(1_200_000))
    monkeypatch.setattr(sys, "executable", str(exe))
    with pytest.raises(SystemExit):
        updater.install(new.as_uri())
    assert exe.stat().st_size == 1_200_000 and (tmp_path / "RocketLander.old.exe").exists()
    assert fake_frozen == [[str(exe)]]
    updater.cleanup_old()
    assert not (tmp_path / "RocketLander.old.exe").exists()


def test_mac_swap(tmp_path, monkeypatch, fake_frozen):
    monkeypatch.setattr(updater, "IS_MAC", True)
    app = tmp_path / "Applications" / "RocketLander.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "MacOS" / "RocketLander").write_text("old")
    monkeypatch.setattr(sys, "executable", str(app / "Contents" / "MacOS" / "RocketLander"))
    # update zip holding a new bundle
    build = tmp_path / "build" / "RocketLander.app" / "Contents" / "MacOS"
    build.mkdir(parents=True)
    (build / "RocketLander").write_bytes(os.urandom(1_200_000))
    zpath = tmp_path / "RocketLander-mac.zip"
    shutil.make_archive(str(zpath)[:-4], "zip", tmp_path / "build")
    # ditto only exists on macOS: unzip with python instead
    monkeypatch.setattr(updater.subprocess, "run",
                        lambda args, **k: zipfile.ZipFile(args[3]).extractall(args[4]))
    with pytest.raises(SystemExit):
        updater.install(zpath.as_uri())
    assert (app / "Contents" / "MacOS" / "RocketLander").stat().st_size == 1_200_000
    assert (tmp_path / "Applications" / "RocketLander.app.old").is_dir()
    assert fake_frozen == [["open", "-n", str(app)]]
    updater.cleanup_old()
    assert not (tmp_path / "Applications" / "RocketLander.app.old").exists()
