from __future__ import annotations

import json
import os
import sys

DEFAULTS = {
    "check_updates_on_start": True,
    "auto_install_updates": False,
    "rockets": 6,
    "speed": 1,
    "trails": True,
    "show_rays": False,
    "train_workers": 0,          # 0 = automatic (CPU cores minus one)
    "train_device": "auto",      # "auto" (GPU if usable), "cpu" or "gpu"
    "train_method": "ppo",       # "ppo", "es" (evolution strategies) or "sac"
    "max_steps": 500,            # flight time limit in sim steps (30 a second)
    "random_spawn": False,       # training rockets start anywhere clear on the map, not just along the top
    "engine_failures": False,    # engines cut out for a moment mid-flight, so the brain learns to recover
    "surprises": False,          # half of all flights get a curveball (weak engine, tumble, leak) or a mid-flight switch
    "map_size": 1.0,             # world is this many times wider and taller than 20 x 30 m (sim.MAP_SIZES)
    "fullscreen": False,         # F11 switches
    "dark": False,               # dark mode (Mission Control colours) instead of Paper Lab
}


def settings_path():
    if sys.platform == "win32":
        base = os.environ.get("APPDATA", os.path.expanduser("~"))
    else:
        base = os.path.join(os.path.expanduser("~"), ".config")
    folder = os.path.join(base, "RocketLander")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "settings.json")


def app_dir():
    return os.path.dirname(settings_path())


def brain_dir():
    """Where training progress is kept."""
    d = os.path.join(app_dir(), "brain")
    os.makedirs(os.path.join(d, "checkpoints"), exist_ok=True)
    return d


def load():
    s = dict(DEFAULTS)
    try:
        with open(settings_path()) as f:
            s.update(json.load(f))
    except (OSError, ValueError):
        pass
    return s


def save(s):
    try:
        with open(settings_path(), "w") as f:
            json.dump(s, f, indent=1)
    except OSError:
        pass


def resource(*parts):
    """Path to a bundled file, both from source and inside the PyInstaller exe."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(base, *parts)
    if not os.path.exists(path) and not hasattr(sys, "_MEIPASS"):  # from legacy/: fonts and icon are at the repo root
        path = os.path.join(base, "..", *parts)
    return path
