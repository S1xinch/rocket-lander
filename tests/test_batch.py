import copy

import numpy as np

from rocketlander.batch import RESULT_NAMES, BatchSim
from rocketlander.levels import LEVEL_NAMES, make_level
from rocketlander.sim import G, MAX_THRUST, Level, Rocket


def test_batch_matches_single_rocket_step_for_step():
    """Same levels and actions through both simulators must give the same sensors, rewards and endings."""
    rng = np.random.default_rng(0)
    levels = [make_level(n, rng) for n in LEVEL_NAMES for _ in range(4)]
    n_random = len(levels)
    hover = Level(pad_x=15.0, spawn=(5.0, 20.0))                      # holds still until time runs out
    touchdown = Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5))
    moving_touchdown = Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, pad_vx=0.4, spawn=(10.0, 3.3),
                             spawn_v=(0.4, -0.5))
    levels += [hover, touchdown, moving_touchdown]
    singles = [Rocket(copy.deepcopy(lv)) for lv in levels]
    sim = BatchSim(len(levels))
    for i, lv in enumerate(levels):
        sim.set_level(i, copy.deepcopy(lv))
    done = np.zeros(len(levels), dtype=bool)
    endings = set()
    for _ in range(600):
        np.testing.assert_allclose(sim.observe()[~done],
                                   np.stack([r.observe() for r in singles])[~done], atol=1e-5)
        acts = rng.uniform(-1, 1, (len(levels), 3))     # throttle, engine angle, side thrusters
        acts[:, 0] = np.clip(acts[:, 0] + 0.6, -1, 1)          # enough thrust to fly about
        acts[n_random] = [2 * G / MAX_THRUST - 1, 0.0, 0.0]    # exact hover
        acts[n_random + 1:] = [-1.0, 0.0, 0.0]               # engine off, drop onto the pad
        rew, res = sim.step(acts)
        for i, r in enumerate(singles):
            if done[i]:
                continue
            ref = r.step(acts[i])
            assert abs(ref - rew[i]) < 1e-6, (i, ref, rew[i])
            assert RESULT_NAMES.get(res[i]) == r.result, (i, res[i], r.result)
            if r.done:
                done[i] = True
                endings.add(r.result)
                sim.set_level(i, copy.deepcopy(levels[i]))     # keep the batch stepping something
        if done.all():
            break
    assert done.all()
    assert endings == {"crashed", "timeout", "landed"}


def test_flight_time_limit_can_change(monkeypatch):
    import rocketlander.sim as sim
    monkeypatch.setattr(sim, "MAX_STEPS", sim.MAX_STEPS)     # put it back afterwards
    sim.set_max_steps(40)
    hover = Level(pad_x=15.0, spawn=(5.0, 20.0))
    hold = np.array([[-(1 - G / MAX_THRUST) * 2 + 1, 0.0, 0.0]])    # throttle that just cancels gravity
    single, batch = Rocket(copy.deepcopy(hover)), BatchSim(1)
    batch.set_level(0, copy.deepcopy(hover))
    for step in range(40):
        single.step(hold[0])
        _, res = batch.step(hold)
    assert single.result == "timeout" and RESULT_NAMES[int(res[0])] == "timeout"
