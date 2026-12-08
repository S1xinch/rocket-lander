import os

import numpy as np

from rocketlander import es, trainer
from rocketlander.levels import make_level
from rocketlander.ppo import MLP, Agent
from rocketlander.sim import ACT_DIM, NEW_INPUTS, OBS_DIM, Level, Rocket


def test_side_thrusters_push_sideways_and_turn_the_nose():
    r = Rocket(Level(spawn=(10.0, 20.0)))
    r.step([-1.0, 0.0, 1.0])
    assert r.vx > 0 and r.w < 0               # pushed right, nose turning clockwise
    a, b = Rocket(make_level(4, np.random.default_rng(2))), Rocket(make_level(4, np.random.default_rng(2)))
    for _ in range(30):                      # a brain from before side thrusters flies exactly as it did
        assert a.step([0.3, 0.2]) == b.step([0.3, 0.2, 0.0])
    assert (a.x, a.y, a.a) == (b.x, b.y, b.a)


def test_old_two_output_brain_gets_side_thrusters_switched_off(tmp_path):
    old = Agent(OBS_DIM, 2, seed=4)
    for p in old.actor.params:
        p += np.random.default_rng(0).normal(0, 0.3, p.shape).astype(np.float32)
    np.savez(tmp_path / "state.npz", **old.state())
    old.export_policy(str(tmp_path / "policy.npz"))
    (tmp_path / "progress.json").write_text('{"timesteps": 5}')
    obs = np.random.default_rng(1).normal(0, 1, (50, OBS_DIM)).astype(np.float32)
    before = np.clip(old.actor.forward(obs)[0], -1, 1)
    assert trainer.check_brain(str(tmp_path))
    tr = trainer.Trainer(str(tmp_path), n_workers=1, log=lambda *_: None)
    out = np.clip(tr.agent.actor.forward(obs)[0], -1, 1)
    assert out.shape[1] == ACT_DIM and np.allclose(out[:, :2], before) and not out[:, 2].any()
    assert tr.agent.log_std[2] == -0.5 and tr.agent.opt.t == old.opt.t
    assert not trainer.add_side_thrusters(str(tmp_path))      # only once


def test_brain_from_before_new_inputs_flies_the_same(tmp_path):
    old = Agent(OBS_DIM - NEW_INPUTS, ACT_DIM, seed=4)
    np.savez(tmp_path / "state.npz", **old.state())
    old.export_policy(str(tmp_path / "policy.npz"))
    os.makedirs(tmp_path / "checkpoints")
    old.export_policy(str(tmp_path / "checkpoints" / "a.npz"))
    (tmp_path / "progress.json").write_text('{"timesteps": 5}')
    obs = np.random.default_rng(1).normal(0, 1, (50, OBS_DIM)).astype(np.float32)
    before = old.actor.forward(obs[:, :-NEW_INPUTS])[0]
    assert trainer.check_brain(str(tmp_path))
    tr = trainer.Trainer(str(tmp_path), n_workers=1, log=lambda *_: None)
    assert np.allclose(tr.agent.actor.forward(obs)[0], before)
    assert np.load(tmp_path / "checkpoints" / "a.npz")["w0"].shape[0] == OBS_DIM
    assert not trainer.add_inputs(str(tmp_path))      # only once


def test_mlp_input_gradient_matches_numbers():
    net = MLP([5, 7, 1], np.random.default_rng(0), out_scale=1.0)
    x = np.random.default_rng(1).normal(size=(3, 5)).astype(np.float64)
    out, acts = net.forward(x)
    _, g = net.backward(acts, np.ones_like(out), input_grad=True)
    e = np.zeros_like(x)
    e[1, 2] = 1e-5
    num = (net.forward(x + e)[0].sum() - net.forward(x - e)[0].sum()) / 2e-5
    assert abs(num - g[1, 2]) < 1e-4


def test_es_generation_moves_the_brain_and_counts_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "ES_ENVS", {"cpu": 20, "gpu": 20})
    tr = trainer.Trainer(str(tmp_path), seed=1, method="es", log=lambda *_: None)
    tr.start_workers()
    before = [p.copy() for p in tr.agent.actor.params]
    critic = [p.copy() for p in tr.agent.critic.params]
    tr.iterate()
    assert tr.progress["episodes"] == 20 // es.CLEAN and tr.progress["timesteps"] > 0   # only un-nudged rockets count
    assert any(not np.array_equal(a, b) for a, b in zip(before, tr.agent.actor.params))
    assert all(np.array_equal(a, b) for a, b in zip(critic, tr.agent.critic.params))


def test_landing_rate_window_covers_every_rocket(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "ES_ENVS", {"cpu": 4000, "gpu": 4000})
    tr = trainer.Trainer(str(tmp_path), seed=1, method="es", log=lambda *_: None)
    assert tr.window == 4000 // es.CLEAN and tr.hist[1].maxlen == tr.window
    tr = trainer.Trainer(str(tmp_path), seed=1, n_workers=1, log=lambda *_: None)
    assert tr.window == trainer.PASS_WINDOW


def test_sac_learns_saves_and_picks_up_again(tmp_path, monkeypatch):
    import rocketlander.sac as sac
    monkeypatch.setattr(trainer, "SAC_SETUP", {d: dict(envs=16, steps=16, updates=4, batch=64, memory=2000)
                                              for d in ("cpu", "gpu")})
    monkeypatch.setattr(sac, "WARMUP", 200)
    tr = trainer.Trainer(str(tmp_path), seed=1, method="sac", log=lambda *_: None)
    tr.start_workers()
    stats = {}
    for _ in range(3):
        stats = tr.iterate()
    assert {"q_loss", "alpha", "entropy"} <= set(stats) and np.isfinite(stats["q_loss"])
    tr.save()
    tr.lock.close()
    assert os.path.exists(tmp_path / "sac.npz")
    again = trainer.Trainer(str(tmp_path), seed=2, method="sac", log=lambda *_: None)
    for a, b in zip(tr.sac.q[0].params, again.sac.q[0].params):
        assert np.array_equal(a, b)
    assert np.array_equal(tr.sac.log_std, again.sac.log_std)


def test_sac_holds_a_handed_over_brain_until_its_critics_know_it(tmp_path):
    from rocketlander.sac import SAC, CRITIC_WARMUP, HANDOVER
    sac = SAC(Agent(OBS_DIM, ACT_DIM, hidden=(16,), seed=1), np.random.default_rng(0), 10, 4, 1)
    assert sac.actor_wait == CRITIC_WARMUP and sac.hold == HANDOVER     # fresh critics: learn first, then hold
    sac.save(str(tmp_path / "sac.npz"), steps=500)
    again = SAC(Agent(OBS_DIM, ACT_DIM, hidden=(16,), seed=1), np.random.default_rng(0), 10, 4, 1)
    assert again.load(str(tmp_path / "sac.npz"), steps=500) == "" and again.actor_wait == again.hold == 0
    later = SAC(Agent(OBS_DIM, ACT_DIM, hidden=(16,), seed=1), np.random.default_rng(0), 10, 4, 1)
    assert later.load(str(tmp_path / "sac.npz"), steps=900) == ""      # PPO or ES trained it since
    assert later.actor_wait == CRITIC_WARMUP and later.hold == HANDOVER


def test_sac_critics_that_dont_fit_say_why(tmp_path):
    from rocketlander.sac import SAC
    small = SAC(Agent(OBS_DIM, ACT_DIM, hidden=(16,), seed=1), np.random.default_rng(0), 10, 4, 1)
    small.save(str(tmp_path / "sac.npz"))
    big = SAC(Agent(OBS_DIM, ACT_DIM, hidden=(32,), seed=1), np.random.default_rng(0), 10, 4, 1)
    assert f"({OBS_DIM + ACT_DIM}, 16)" in big.load(str(tmp_path / "sac.npz"))
    assert small.load(str(tmp_path / "sac.npz")) == ""
    (tmp_path / "bad.npz").write_bytes(b"not a zip")
    assert small.load(str(tmp_path / "bad.npz"))


def test_guard_puts_back_a_brain_a_method_wrecked(tmp_path):
    tr = trainer.Trainer(str(tmp_path), n_workers=1, seed=1, method="sac", log=lambda *_: None)
    assert 0 <= tr.exam() <= 1
    scores = iter([0.8, 0.75, 0.3])
    tr.exam = lambda: next(scores)
    tr.guard()                                    # 80%: remembered as the last good brain
    kept = [p.copy() for p in tr.agent.actor.params]
    tr.agent.actor.params[0] += 0.5
    tr.guard()                                    # 75%: close enough, becomes the last good brain
    assert tr.good[1] == 0.75 and np.array_equal(tr.good[0][0], tr.agent.actor.params[0])
    good = tr.agent.actor.params[0].copy()
    tr.agent.actor.params[0] += 3.0
    tr.sac.hold = 0
    tr.guard()                                    # 30%: wrecked, so the 75% brain comes back
    assert np.array_equal(tr.agent.actor.params[0], good) and not np.array_equal(good, kept[0])
    assert tr.sac.hold > 0                        # and SAC holds it again while it relearns


def test_guard_stops_putting_back_a_brain_that_only_had_a_lucky_test(tmp_path):
    tr = trainer.Trainer(str(tmp_path), n_workers=1, seed=1, log=lambda *_: None)
    scores = iter([0.55] + [0.0] * (trainer.GIVE_UP + 1))
    tr.exam = lambda: next(scores)
    tr.guard()                                    # a fluke 55%: remembered as the last good brain
    lucky = tr.agent.actor.params[0].copy()
    for _ in range(trainer.GIVE_UP):
        tr.agent.actor.params[0] += 1.0
        tr.guard()                                # 0%: put back
        assert np.array_equal(tr.agent.actor.params[0], lucky)
    tr.agent.actor.params[0] += 1.0
    new = tr.agent.actor.params[0].copy()
    tr.guard()                                    # put back GIVE_UP times in a row: keep the new brain
    assert np.array_equal(tr.agent.actor.params[0], new) and tr.good[1] == 0.0 and tr.put_backs == 0
