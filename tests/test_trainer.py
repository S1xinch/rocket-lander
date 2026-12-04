import os

import numpy as np

from rocketlander import trainer
from rocketlander.trainer import Trainer, check_brain, take_lock


def test_brain_saves_and_loads_back(tmp_path):
    tr = Trainer(str(tmp_path), n_workers=1, envs_per_worker=1, seed=3)
    tr.start_workers()
    tr.iterate()
    tr.save()
    tr.lock.close()
    again = Trainer(str(tmp_path), n_workers=1, seed=99)
    for a, b in zip(tr.agent.all_params(), again.agent.all_params()):
        assert np.array_equal(a, b)
    assert again.progress["timesteps"] == tr.progress["timesteps"] > 0
    assert again.agent.opt.t == tr.agent.opt.t


def test_second_trainer_is_locked_out(tmp_path):
    first = take_lock(str(tmp_path))
    assert first is not None
    assert take_lock(str(tmp_path)) is None
    first.close()
    assert take_lock(str(tmp_path)) is not None


def test_incompatible_brain_is_moved_aside(tmp_path):
    brain = tmp_path / "brain"
    os.makedirs(brain / "checkpoints")
    np.savez(brain / "policy.npz", w0=np.zeros((10, 4)))
    assert check_brain(str(brain)) is False
    assert not (brain / "policy.npz").exists()
    assert any(p.name.startswith("brain-old-") for p in tmp_path.iterdir())


def test_pooled_layouts_give_each_rocket_the_right_route_map():
    from rocketlander.ppo import Agent
    from rocketlander.sim import ACT_DIM, OBS_DIM, RouteMap
    from rocketlander.trainer import EnvSet
    envs = EnvSet(48, seed=5)
    envs.max_level = 8
    agent = Agent(OBS_DIM, ACT_DIM, seed=1)
    for _ in range(3):
        envs.rollout(agent, 64)
    sim = envs.sim
    assert sum(len(p) for p in envs.pool.values()) > 0
    for i in range(sim.n):
        lv = sim.levels[i]
        fresh = RouteMap()
        fresh.build(lv, np.vstack([np.array(lv.obstacles, dtype=float).reshape(-1, 4), [lv.pad_rect()]]))
        np.testing.assert_array_equal(sim.dist[i], fresh.dist)
        sx, sy = lv.spawn
        assert not any(x0 < sx < x1 and y0 < sy < y1 for x0, y0, x1, y1 in lv.obstacles)


def test_random_start_spots_stay_clear_and_spread_out(monkeypatch):
    from rocketlander import levels, sim
    monkeypatch.setattr(levels, "RANDOM_SPAWN", False)
    monkeypatch.setattr(sim, "MAX_STEPS", sim.MAX_STEPS)
    trainer.apply_options({"max_steps": 750, "random_spawn": True})
    assert sim.MAX_STEPS == 750 and levels.RANDOM_SPAWN
    rng = np.random.default_rng(0)
    ys = []
    for n in range(2, 12):
        for _ in range(100):
            lv = levels.respawn(levels.make_level(n, rng), n, rng)
            sx, sy = lv.spawn
            m = levels.SPAWN_CLEAR
            assert not any(x0 - m < sx < x1 + m and y0 - m < sy < y1 + m for x0, y0, x1, y1 in lv.obstacles)
            ys.append(sy)
    assert min(ys) < 12 and max(ys) > 24      # not just along the top any more
    lv = levels.respawn(levels.make_level(1, rng), 1, rng)
    assert lv.spawn[1] >= 14                  # level 1 keeps its easy start
