import numpy as np

from rocketlander.levels import make_level
from rocketlander.sim import DT, G, Level, Rocket, wind_at


def test_wind_swings_both_ways_and_trend_matches():
    lv = Level(wind=0.2, wind_amp=2.0, wind_period=6.0, gust=0.5)
    ts = np.arange(0, 12, DT)
    w, dw = wind_at(lv, ts)
    assert w.min() < -1 and w.max() > 1
    np.testing.assert_allclose(np.gradient(w, ts)[5:-5], dw[5:-5], atol=0.05)


def test_empty_tank_cuts_the_engine():
    r = Rocket(Level(fuel=0.5, spawn=(10.0, 20.0)))
    for _ in range(40):
        r.step([1.0, 0.0])
    assert abs(r.fuel_used - 0.5) < 1e-9 and r.throttle == 0.0 and r.vy < 0


def test_weaker_gravity_falls_slower():
    def drop(g):
        r = Rocket(Level(gravity=g, spawn=(10.0, 20.0)))
        for _ in range(30):
            r.step([-1.0, 0.0])
        return r.vy
    assert abs(drop(1.6) - (-1.6)) < 0.01 and abs(drop(G) - (-G)) < 0.01


def test_barge_bobs_and_landing_uses_its_speed():
    lv = Level(pad_x=10.0, pad_top=2.0, bob_amp=0.4, bob_period=4.0, spawn=(10.0, 20.0))
    r = Rocket(lv)
    tops = []
    for _ in range(120):
        r.step([2 * G / 18 - 1, 0.0])
        tops.append(lv.pad_rect()[3])
    assert max(tops) - min(tops) > 0.7
    # rocket falling at exactly the barge's speed touches down softly
    lv = Level(pad_x=10.0, pad_top=2.0, bob_amp=0.4, bob_period=4.0, bob_phase=np.pi, spawn=(10.0, 3.2))
    r = Rocket(lv)
    r.vy = r.pad_vy() - 2.5
    while not r.done:
        r.step([2 * G / 18 - 1, 0.0])
    assert r.result == "landed"


def test_every_level_is_flyable():
    rng = np.random.default_rng(1)
    for n in range(1, 12):
        for _ in range(20):
            lv = make_level(n, rng)
            assert 1.0 <= lv.gravity <= 15.0 and len(lv.obstacles) <= 6
            assert np.isfinite(Rocket(lv).observe()).all()


def test_pad_switch_moves_the_goal_mid_flight():
    lv = Level(pad_x=5.0, pad_top=2.0, spawn=(10.0, 20.0), switch_at=0.5, switch_kind=1, switch_x=15.0, switch_y=3.0)
    r = Rocket(lv)
    before = r.observe()[8]                    # how far right the target is
    for _ in range(15):
        r.step([2 * G / 18.0 - 1, 0.0, 0.0])
    assert (lv.pad_x, lv.pad_top) == (15.0, 3.0) and r.observe()[8] > 0 > before


def test_weak_engine_leak_and_tumble():
    def climb(thrust):
        r = Rocket(Level(thrust=thrust, spawn=(10.0, 10.0)))
        for _ in range(30):
            r.step([1.0, 0.0, 0.0])
        return r.vy
    assert climb(0.7) < climb(1.0) - 4
    r = Rocket(Level(fuel=5.0, leak=0.3, spawn=(10.0, 25.0)))
    for _ in range(30):
        r.step([-1.0, 0.0, 0.0])
    assert abs(r.fuel_used - 0.3) < 1e-9
    lv = make_level(13, np.random.default_rng(0))
    lv.tumble = True
    from rocketlander.levels import respawn
    respawn(lv, 13, np.random.default_rng(1))
    assert abs(lv.spawn_angle) >= 0.5 and abs(Rocket(lv).w) >= 0.8
