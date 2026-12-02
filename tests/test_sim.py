import numpy as np

from rocketlander import updater
from rocketlander.levels import LEVEL_NAMES, make_level
from rocketlander.sim import OBS_DIM, Level, Rocket


def test_every_level_builds_and_observes():
    rng = np.random.default_rng(1)
    for n in LEVEL_NAMES:
        for _ in range(5):
            r = Rocket(make_level(n, rng))
            obs = r.observe()
            assert obs.shape == (OBS_DIM,)
            assert np.isfinite(obs).all()


def test_free_fall_crashes():
    r = Rocket(Level(pad_x=3.0, spawn=(15.0, 20.0)))
    while not r.done:
        r.step([-1.0, 0.0])
    assert r.result == "crashed"


def test_gentle_touchdown_lands():
    lv = Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5))
    r = Rocket(lv)
    while not r.done:
        r.step([-1.0, 0.0])
    assert r.result == "landed"


def test_route_goes_through_the_gap():
    # barrier with a hole on the left, pad on the right below it
    lv = Level(pad_x=16.0, pad_top=2.0, pad_w=3.0, spawn=(16.0, 25.0),
               obstacles=[(0.0, 14.0, 3.0, 14.5), (6.5, 14.0, 20.0, 14.5)])
    r = Rocket(lv)
    _, gx, _ = r.route.query(16.0, 18.0)
    assert gx < -0.5          # above the barrier, the route points left towards the hole
    straight = 25.0 - 3.15
    d, _, _ = r.route.query(16.0, 25.0)
    assert d > straight + 7   # and it is a lot longer than flying straight down


def test_version_compare():
    assert updater.parse_version("v0.2.0") > updater.parse_version("0.1.9")
    assert updater.parse_version("1.0") == (1, 0, 0)
