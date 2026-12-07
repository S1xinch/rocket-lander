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
    for n in range(1, 12):
        for _ in range(100):
            lv = levels.respawn(levels.make_level(n, rng), n, rng)
            sx, sy = lv.spawn
            m = levels.SPAWN_CLEAR
            assert not any(x0 - m < sx < x1 + m and y0 - m < sy < y1 + m for x0, y0, x1, y1 in lv.obstacles)
            ys.append(sy)
    assert min(ys) < 12 and max(ys) > 24      # not just along the top any more


def test_saves_are_swapped_in_whole_and_old_compressed_files_still_load(tmp_path):
    from rocketlander.policy import NumpyPolicy
    tr = Trainer(str(tmp_path), n_workers=1, seed=3)
    pol = str(tmp_path / "policy.npz")
    np.savez_compressed(pol, w0=np.ones((2, 2), np.float32), b0=np.zeros(2, np.float32), n_layers=np.array(1))
    assert NumpyPolicy(pol).weights[0][0].sum() == 4          # brains saved by 0.9.0 and earlier
    tr.save()
    assert not [p for p in os.listdir(tmp_path) if ".tmp" in p]
    assert len(NumpyPolicy(pol).weights) == len(tr.agent.hidden) + 1


def test_last_level_gives_every_level_an_equal_turn():
    from rocketlander.trainer import EnvSet, TOP_LEVEL
    envs = EnvSet(2, seed=1)
    envs.max_level = TOP_LEVEL
    picks = np.bincount([envs.pick() for _ in range(5600)], minlength=TOP_LEVEL + 1)[1:]
    assert picks.min() > 300 and picks.max() < 500          # about 400 each, not half on the last level
    envs.max_level = 5
    assert sum(envs.pick() == 5 for _ in range(1000)) > 500  # earlier on, the newest level still gets most turns


def test_level_picks_follow_focus_and_weak_levels():
    envs = trainer.EnvSet(1, 0)
    envs.max_level = trainer.TOP_LEVEL
    envs.rates = {n: 1.0 for n in range(1, trainer.TOP_LEVEL + 1)}
    envs.rates[3] = 0.0          # one weak level among mastered ones gets most of the practice
    picks = [envs.pick() for _ in range(2000)]
    assert picks.count(3) > 1000
    trainer.apply_options({"focus_level": 7})
    try:
        picks = [envs.pick() for _ in range(2000)]
        assert picks.count(7) > 1400
    finally:
        trainer.apply_options({})


def test_sandbox_scenario_gets_most_flights_from_its_own_start():
    import dataclasses
    from rocketlander.sim import Level
    lv = Level(pad_x=13.0, pad_top=3.0, pad_w=3.0, spawn=(5.0, 26.0), spawn_v=(0.0, -1.0),
               obstacles=[(0.0, 14.0, 7.0, 14.5)], wind=1.5)
    trainer.apply_options({"sandbox": dataclasses.asdict(lv)})
    try:
        envs = trainer.EnvSet(4, 0)
        assert sum(envs.pick() == 0 for _ in range(1000)) > 700
        picks = [envs.choose() for _ in range(20)]
        sandbox = [(got, route) for got, route, n in picks if n == 0]
        got, route = sandbox[0]
        assert (got.spawn, got.wind, got.obstacles) == (lv.spawn, 1.5, lv.obstacles)
        assert all(r is route for _, r in sandbox)        # its route map is built once and reused
        batch, episodes = envs.rollout(trainer.Agent(trainer.OBS_DIM, trainer.ACT_DIM, seed=0), 400)
        assert any(level == 0 for level, _ in episodes)
    finally:
        trainer.apply_options({})
