import copy

import numpy as np
import pytest

from rocketlander import sim as _sim
from rocketlander.batch import RESULT_NAMES, BatchSim
from rocketlander.levels import LEVEL_NAMES, make_level, set_engine_failures, set_surprises
from rocketlander.sim import G, MAX_THRUST, Level, Rocket


@pytest.fixture
def map_size(request):
    _sim.set_map_size(request.param)
    yield request.param
    _sim.set_map_size(1.0)


@pytest.mark.parametrize("map_size", [1.0, 2.0], indirect=True)
def test_batch_matches_single_rocket_step_for_step(map_size):
    """Same levels and actions through both simulators must give the same sensors, rewards and endings."""
    rng = np.random.default_rng(0)
    levels = [make_level(n, rng) for n in LEVEL_NAMES for _ in range(4)]
    set_engine_failures(True)
    set_surprises(True)
    try:
        levels += [make_level(n, rng) for n in LEVEL_NAMES for _ in range(2)]
    finally:
        set_engine_failures(False)
        set_surprises(False)
    levels += [make_level(14, rng) for _ in range(12)]     # every kind of mid-flight switch
    assert any(lv.fail_for for lv in levels) and any(lv.checkpoint for lv in levels)
    assert {1, 2, 3} <= {lv.switch_kind for lv in levels} and any(lv.leak for lv in levels)
    assert any(lv.thrust < 1 for lv in levels) and any(lv.spawn_w for lv in levels)
    n_random = len(levels)
    hover = Level(pad_x=15.0, spawn=(5.0, 20.0))                      # holds still until time runs out
    touchdown = Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5))
    moving_touchdown = Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, pad_vx=0.4, spawn=(10.0, 3.3),
                             spawn_v=(0.4, -0.5))
    via_checkpoint = Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5),
                           checkpoint=(10.0, 4.5))                  # ticks it off at once, then lands
    too_early = Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5),
                      checkpoint=(10.0, 25.0))                      # touches down before the checkpoint
    levels += [hover, touchdown, moving_touchdown, via_checkpoint, too_early]
    singles = [Rocket(copy.deepcopy(lv)) for lv in levels]
    sim = BatchSim(len(levels))
    for i, lv in enumerate(levels):
        sim.set_level(i, copy.deepcopy(lv))
    done = np.zeros(len(levels), dtype=bool)
    endings = set()
    for _ in range(_sim.flight_steps() + 100):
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
    assert singles[-2].result == "landed" and singles[-1].result == "crashed"


def test_engine_failure_cuts_the_main_engine_for_its_window():
    lv = Level(spawn=(10.0, 20.0), fail_at=0.5, fail_for=0.5, fail_part=1)
    r = Rocket(lv)
    thrust = []
    for _ in range(40):
        r.step([1.0, 0.0, 0.0])
        thrust.append(r.throttle)
    assert thrust[10] == 1.0 and thrust[20] == 0.0 and thrust[35] == 1.0     # out from 0.5 s to 1 s
    assert r.observe()[-3] == 0.0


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


def test_bigger_map_has_more_blocks_and_room_to_fly():
    rng = np.random.default_rng(1)
    small = [len(make_level(5, rng).obstacles) for _ in range(200)]
    try:
        _sim.set_map_size(2.0)
        k_max = BatchSim(1).k_max
        big = [make_level(n, rng) for n in LEVEL_NAMES for _ in range(50)]
        for lv in big:
            assert len(lv.obstacles) <= k_max
            assert 0 < lv.spawn[0] < _sim.W and 0 < lv.spawn[1] < _sim.H
            assert 0 < lv.pad_x < _sim.W and lv.pad_range[1] == _sim.W - 2.0
        blocks = [len(lv.obstacles) for lv in big if lv.name == LEVEL_NAMES[5]]
        assert np.mean(blocks) > 3 * np.mean(small)        # four times the area, about four times the blocks
        assert max(lv.spawn[1] for lv in big) > 50          # starts up near the new, higher top
    finally:
        _sim.set_map_size(1.0)
