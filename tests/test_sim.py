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


def test_flying_away_from_the_route_costs_but_heading_along_it_does_not(monkeypatch):
    import copy
    import rocketlander.sim as sim
    full = sim.PATH_COST

    def path_cost(vx):
        lv = Level(pad_x=10.0, spawn=(10.0, 20.0), spawn_v=(vx, -2.0))
        totals = []
        for cost in (full, 0.0):
            monkeypatch.setattr(sim, "PATH_COST", cost)
            r = Rocket(copy.deepcopy(lv))
            totals.append(sum(r.step(np.array([0.2, 0.0, 0.0])) for _ in range(20)))
        return totals[1] - totals[0]

    assert path_cost(3.0) > 0.3           # swinging out sideways: an arc it will have to undo
    assert path_cost(0.0) < 0.1           # dropping straight down onto the pad: free


def test_jerky_controls_and_spin_cost_more_than_steady_ones():
    import copy
    lv = Level(pad_x=10.0, spawn=(10.0, 20.0))

    def total(acts):
        r = Rocket(copy.deepcopy(lv))
        return sum(r.step(np.array(a)) for a in acts)

    steady = [[0.1, 0.0, 0.0]] * 20
    jerky = [[0.1, s, -s] for s in [0.3, -0.3] * 10]    # same throttle, engine angle and side thrusters flapping
    assert total(steady) - total(jerky) > 0.5
