import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from rocketlander import mlxlearn
from rocketlander.ppo import Agent


def _batch(agent, rng, n=512, obs_dim=10):
    obs = rng.normal(size=(n, obs_dim)).astype(np.float32)
    mu, _ = agent.actor.forward(obs)
    act = (mu + rng.normal(0, 0.6, mu.shape)).astype(np.float32)
    return {"obs": obs, "act": act, "logp": (agent.log_prob(act, mu) + rng.normal(0, 0.1, n)).astype(np.float32),
            "adv": rng.normal(size=n).astype(np.float32), "ret": rng.normal(size=n).astype(np.float32),
            "obs_next": rng.normal(size=(n, obs_dim)).astype(np.float32),
            "has_next": (rng.random(n) > 0.1).astype(np.float32)}


def test_mlx_gradients_match_the_hand_written_ones():
    rng = np.random.default_rng(0)
    agent = Agent(10, 2, hidden=(16, 16), seed=1)
    agent.actor.params[-2] += rng.normal(0, 0.3, agent.actor.params[-2].shape).astype(np.float32)
    b = _batch(agent, rng, n=64)
    noise = rng.normal(0, 0.05, b["obs"].shape).astype(np.float32)
    want, _ = agent.losses_and_grads(b["obs"], b["act"], b["logp"], b["adv"], b["ret"], obs_next=b["obs_next"],
                                     has_next=b["has_next"], noise=noise, caps_scale=0.7)
    mlxlearn.MlxLearner(agent)            # sets up the module
    params = [mx.array(p) for p in agent.all_params()]
    args = [mx.array(b[k]) for k in ("obs", "act", "logp", "adv", "ret", "obs_next", "has_next")] + [mx.array(noise)]
    _, got = mx.value_and_grad(mlxlearn._loss)(params, len(agent.actor.params), *args, mx.array(0.7), 0.2, 0.5)
    for w, g in zip(want, got):
        assert np.allclose(w, np.array(g), rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("target_kl", [None, 0.01])
def test_mlx_update_matches_numpy_update(target_kl):
    rng = np.random.default_rng(2)
    a, b = Agent(10, 2, hidden=(16, 16), seed=3), Agent(10, 2, hidden=(16, 16), seed=3)
    batch = _batch(a, rng)
    kw = dict(epochs=2, minibatch=128, target_kl=target_kl)
    sa = a.update(batch, rng=np.random.default_rng(7), **kw)
    sb = mlxlearn.MlxLearner(b).update(batch, rng=np.random.default_rng(7), **kw)
    for p, q in zip(a.all_params(), b.all_params()):
        assert isinstance(q, np.ndarray) and np.allclose(p, q, atol=2e-5)
    assert a.opt.t == b.opt.t and abs(a.opt.lr - b.opt.lr) < 1e-12
    assert abs(sa["approx_kl"] - sb["approx_kl"]) < 1e-5


def test_trainer_tries_mlx_then_keeps_the_faster(tmp_path, monkeypatch):
    from rocketlander import trainer as T
    monkeypatch.setattr(mlxlearn, "available", lambda: (True, ""))
    logs = []
    tr = T.Trainer(str(tmp_path), n_workers=1, log=logs.append)
    assert tr.learner is not None
    tr.start_workers()
    calls = []
    real = tr.learner.update
    tr.learner.update = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    try:
        for _ in range(5):
            tr.iterate()
    finally:
        tr.stop_workers()
    assert len(tr.learn_times) == 4
    kept = tr.learner is not None
    assert len(calls) == (4 if kept else 3)      # round 2 was the CPU's turn
    assert any("Apple GPU" in m for m in logs)
    assert np.isfinite(np.concatenate([p.ravel() for p in tr.agent.all_params()])).all()


def test_mlx_update_with_smoothness_penalty_runs():
    rng = np.random.default_rng(4)
    agent = Agent(10, 2, hidden=(16, 16), seed=5)
    agent.caps_scale = 0.5
    before = [p.copy() for p in agent.all_params()]
    stats = mlxlearn.MlxLearner(agent).update(_batch(agent, rng), epochs=1, minibatch=256)
    assert stats["caps_time"] > 0 and stats["caps_space"] > 0
    assert any(not np.array_equal(p, q) for p, q in zip(before, agent.all_params()))
