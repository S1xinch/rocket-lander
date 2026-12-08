import numpy as np

from rocketlander.ppo import Agent

CAPS_ARGS = {}


def numeric_check(agent, obs, act, old_logp, adv, ret, param, idx):
    eps = 1e-6
    orig = param[idx]
    def total():
        g, s = agent.losses_and_grads(obs, act, old_logp, adv, ret, **CAPS_ARGS)
        return s["pi_loss"] + 0.5 * s["v_loss"] + s["caps_time"] + s["caps_space"]
    param[idx] = orig + eps
    up = total()
    param[idx] = orig - eps
    down = total()
    param[idx] = orig
    return (up - down) / (2 * eps)


def test_hand_written_gradients_match_numeric():
    rng = np.random.default_rng(0)
    agent = Agent(6, 2, hidden=(8, 8), seed=1)
    # check the maths in float64: float32 is too coarse for finite differences
    agent.actor.params = [p.astype(np.float64) for p in agent.actor.params]
    agent.critic.params = [p.astype(np.float64) for p in agent.critic.params]
    agent.log_std = agent.log_std.astype(np.float64)
    agent.actor.params[-2] += rng.normal(0, 0.3, agent.actor.params[-2].shape)
    obs = rng.normal(size=(16, 6))
    mu, _ = agent.actor.forward(obs)
    act = mu + rng.normal(0, 0.5, mu.shape)
    old_logp = agent.log_prob(act, mu) + rng.normal(0, 0.05, 16)   # small ratio changes, inside clip
    adv = rng.normal(size=16)
    ret = rng.normal(size=16)
    CAPS_ARGS.update(obs_next=rng.normal(size=(16, 6)), has_next=(rng.random(16) > 0.2).astype(float),
                     noise=rng.normal(0, 0.05, (16, 6)))
    grads, _ = agent.losses_and_grads(obs, act, old_logp, adv, ret, **CAPS_ARGS)
    params = agent.all_params()
    for k in [0, 1, 4, 5, 6, 9, len(params) - 1]:
        p = params[k]
        idx = tuple(rng.integers(0, s) for s in p.shape)
        num = numeric_check(agent, obs, act, old_logp, adv, ret, p, idx)
        assert abs(num - grads[k][idx]) < 1e-5 + 1e-3 * abs(num), (k, num, grads[k][idx])


def test_growing_the_brain_keeps_what_it_does(tmp_path):
    from rocketlander import trainer
    from rocketlander.policy import NumpyPolicy
    from rocketlander.sim import OBS_DIM
    tr = trainer.Trainer(str(tmp_path), n_workers=1, log=lambda *_: None)
    for p in tr.agent.actor.params:          # a brain that does something, not the near-zero start
        p += np.random.default_rng(0).normal(0, 0.3, p.shape).astype(np.float32)
    tr.save()
    obs = np.random.default_rng(1).normal(0, 1, (200, OBS_DIM)).astype(np.float32)
    before = NumpyPolicy(str(tmp_path / "policy.npz")).act(obs)
    assert trainer.resize_brain(str(tmp_path), (192, 192)) == "grown"      # wider: exact
    np.testing.assert_allclose(NumpyPolicy(str(tmp_path / "policy.npz")).act(obs), before, atol=1e-5)
    assert trainer.resize_brain(str(tmp_path), (192, 192, 192)) == "grown"  # deeper: nearly exact
    after = NumpyPolicy(str(tmp_path / "policy.npz"))
    assert [w.shape[1] for w, _ in after.weights] == [192, 192, 192, 3]
    assert np.abs(after.act(obs) - before).max() < 0.05
    tr2 = trainer.Trainer(str(tmp_path), n_workers=1, log=lambda *_: None)   # loads and trains at the new size
    assert tr2.agent.hidden == (192, 192, 192)
    assert trainer.resize_brain(str(tmp_path), (64,)) == "reset"
    assert trainer.brain_shape(str(tmp_path)) == (64,) and not (tmp_path / "policy.npz").exists()


def test_saved_critic_gives_the_same_confidence(tmp_path):
    from rocketlander.policy import NumpyPolicy
    agent = Agent(6, 2, hidden=(8, 8), seed=1)
    agent.critic.params[-2] += 0.5                      # a critic that says something
    obs = np.random.default_rng(0).normal(size=6).astype(np.float32)
    agent.export_policy(str(tmp_path / "a.npz"), critic=True)
    assert abs(NumpyPolicy(str(tmp_path / "a.npz")).value(obs) - float(agent.value(obs[None])[0])) < 1e-5
    agent.export_policy(str(tmp_path / "b.npz"))
    assert NumpyPolicy(str(tmp_path / "b.npz")).value(obs) is None
