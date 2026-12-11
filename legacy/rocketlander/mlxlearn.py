"""The PPO learning step on a Mac's GPU, with Apple's MLX.

It's the same loss as Agent.losses_and_grads (clipped policy loss, value loss, smoothness
penalties), the same gradient clipping and the same Adam. The difference is that MLX works the
gradients out itself and compiles each learning step into a few GPU programs. The rockets are
still flown by numpy on the CPU processes; only the learning moves to the GPU, and the
weights are copied back to the numpy Agent after every round so saving and flying don't change.
"""
from __future__ import annotations

import sys

import numpy as np

from .ppo import CAPS_NOISE, CAPS_SPACE, CAPS_TIME


def available():
    """(True, "") on an Apple Silicon Mac where MLX can run a tiny GPU program, else (False, why)."""
    if sys.platform != "darwin":
        return False, "MLX is only used on Macs."
    try:
        import mlx.core as mx
        x = mx.arange(8, dtype=mx.float32)
        return float((x * 2 + 1).sum().item()) == 64.0, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"


def _forward(params, x):
    n = len(params) // 2
    for i in range(n):
        x = x @ params[2 * i] + params[2 * i + 1]
        if i < n - 1:
            x = _mx.tanh(x)
    return x


def _loss(params, n_actor, obs, act, old_logp, adv, ret, obs_next, has_next, noise, caps, clip, vf_coef):
    mx = _mx
    actor, critic, log_std = params[:n_actor], params[n_actor:-1], params[-1]
    mu = _forward(actor, obs)
    z = (act - mu) / mx.exp(log_std)
    logp = -0.5 * (z ** 2).sum(-1) - log_std.sum() - 0.5 * log_std.shape[0] * float(np.log(2 * np.pi))
    ratio = mx.exp(logp - old_logp)
    pi_loss = -mx.minimum(ratio * adv, mx.clip(ratio, 1 - clip, 1 + clip) * adv).mean()
    v = _forward(critic, obs)[:, 0]
    v_loss = 0.5 * ((v - ret) ** 2).mean()
    total = pi_loss + vf_coef * v_loss
    stats = {"pi_loss": pi_loss, "v_loss": v_loss,
             "clip_frac": (mx.abs(ratio - 1) > clip).astype(mx.float32).mean(),
             "approx_kl": ((ratio - 1) - mx.log(ratio)).mean()}
    if obs_next is not None:
        diff = (mu - _forward(actor, obs_next)) * has_next[:, None]
        stats["caps_time"] = CAPS_TIME * caps * (diff ** 2).sum(1).mean()
        stats["caps_space"] = CAPS_SPACE * caps * ((_forward(actor, obs + noise) - mu) ** 2).sum(1).mean()
        total = total + stats["caps_time"] + stats["caps_space"]
    return total, stats


def _step(params, m, v, t, lr, batch, caps, n_actor, clip, max_grad, b1, b2, eps):
    """One minibatch: gradients, clipping to max_grad, then Adam. Pure, so MLX can compile it."""
    mx = _mx
    batch = tuple(batch) + (None,) * (8 - len(batch))      # no smoothness arrays before level 2
    (_, stats), grads = mx.value_and_grad(_loss)(params, n_actor, *batch, caps, clip, 0.5)
    norm = mx.sqrt(sum((g ** 2).sum() for g in grads))
    scale = mx.minimum(1.0, max_grad / mx.maximum(norm, 1e-12))
    new_p, new_m, new_v = [], [], []
    for p, g, mi, vi in zip(params, grads, m, v):
        g = g * scale
        mi = b1 * mi + (1 - b1) * g
        vi = b2 * vi + (1 - b2) * g * g
        mh = mi / (1 - b1 ** t)
        vh = vi / (1 - b2 ** t)
        new_p.append(p - lr * mh / (mx.sqrt(vh) + eps))
        new_m.append(mi)
        new_v.append(vi)
    return new_p, new_m, new_v, stats


_mx = None


class MlxLearner:
    """Does Agent.update's job on the GPU. Keep using the Agent for acting and saving."""

    def __init__(self, agent):
        global _mx
        import mlx.core as mx
        _mx = mx
        self.agent = agent
        self.compiled = {}

    def _compiled(self, key):
        if key not in self.compiled:
            n_actor, clip, max_grad, b1, b2, eps, _ = key
            mx = _mx
            self.compiled[key] = mx.compile(
                lambda params, m, v, t, lr, batch, caps: _step(params, m, v, t, lr, batch, caps,
                                                               n_actor, clip, max_grad, b1, b2, eps))
        return self.compiled[key]

    def update(self, batch, epochs=6, minibatch=1024, clip=0.2, max_grad=0.5, rng=None, target_kl=None):
        """Same arguments and behaviour as Agent.update."""
        mx, agent, opt = _mx, self.agent, self.agent.opt
        rng = rng or np.random.default_rng()
        params = [mx.array(np.asarray(p)) for p in agent.all_params()]
        m = [mx.array(np.asarray(x)) for x in opt.m]
        v = [mx.array(np.asarray(x)) for x in opt.v]
        adv = np.asarray(batch["adv"], np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        cols = {k: mx.array(np.asarray(batch[k], np.float32)) for k in ("obs", "act", "logp", "ret")}
        cols["adv"] = mx.array(adv)
        use_caps = batch.get("obs_next") is not None and agent.caps_scale > 0
        if use_caps:
            cols["obs_next"] = mx.array(np.asarray(batch["obs_next"], np.float32))
            cols["has_next"] = mx.array(np.asarray(batch["has_next"], np.float32))
        step = self._compiled((len(agent.actor.params), float(clip), float(max_grad), opt.b1, opt.b2, opt.eps,
                               use_caps))
        caps = mx.array(float(agent.caps_scale), dtype=mx.float32)
        n, t, stats = len(adv), opt.t, {}
        for _ in range(epochs):
            perm = rng.permutation(n)
            kls = []
            for s in range(0, n, minibatch):
                mb = mx.array(perm[s:s + minibatch])
                obs = cols["obs"][mb]
                extra = ()
                if use_caps:
                    noise = CAPS_NOISE * mx.random.normal(obs.shape, dtype=mx.float32)
                    extra = (cols["obs_next"][mb], cols["has_next"][mb], noise)
                mbatch = (obs, cols["act"][mb], cols["logp"][mb], cols["adv"][mb], cols["ret"][mb]) + extra
                t += 1
                params, m, v, st = step(params, m, v, mx.array(float(t)), mx.array(float(opt.lr)), mbatch, caps)
                mx.eval(params, m, v, st)
                stats = {k: float(x.item()) for k, x in st.items()}
                kls.append(stats["approx_kl"])
                if target_kl:
                    if stats["approx_kl"] > 2 * target_kl:
                        opt.lr = max(opt.lr / 1.5, 1e-5)
                    elif stats["approx_kl"] < target_kl / 2:
                        opt.lr = min(opt.lr * 1.5, 3e-3)
            if np.mean(kls) > (4 * target_kl if target_kl else 0.03):
                break
        # back into the numpy Agent, which flies, saves and exports as before
        for dst, src in zip(agent.all_params(), params):
            dst[...] = np.array(src)
        for dst, src in zip(opt.m, m):
            dst[...] = np.array(src)
        for dst, src in zip(opt.v, v):
            dst[...] = np.array(src)
        opt.t = t
        np.clip(agent.log_std, -2.5, 0.5, out=agent.log_std)
        stats.setdefault("caps_time", 0.0)
        stats.setdefault("caps_space", 0.0)
        return stats


def bench(rounds=3):
    """Time one learning round (8192 steps, the default brain) with numpy and with MLX. Used by
    --learn-bench, which the Mac build runs to check MLX made it into the app and how much it helps."""
    import time

    from .ppo import Agent
    from .sim import ACT_DIM, OBS_DIM
    ok, why = available()
    print(f"mlx: {'yes' if ok else 'no'} {why}".strip())
    rng = np.random.default_rng(0)
    n = 8192
    obs = rng.normal(size=(n, OBS_DIM)).astype(np.float32)
    ref = Agent(OBS_DIM, ACT_DIM, seed=0)
    mu, _ = ref.actor.forward(obs)
    act = mu + 0.6 * rng.normal(size=mu.shape).astype(np.float32)
    batch = {"obs": obs, "act": act, "logp": ref.log_prob(act, mu), "adv": rng.normal(size=n),
             "ret": rng.normal(size=n), "obs_next": rng.normal(size=(n, OBS_DIM)), "has_next": np.ones(n)}
    batch = {k: np.asarray(v, np.float32) for k, v in batch.items()}
    learners = {"numpy": Agent(OBS_DIM, ACT_DIM, seed=0)}
    if ok:
        learners["mlx"] = MlxLearner(Agent(OBS_DIM, ACT_DIM, seed=0))
    for name, learner in learners.items():
        agent = getattr(learner, "agent", learner)
        agent.caps_scale = 1.0
        times = []
        for _ in range(rounds + 1):          # the first round compiles, so it isn't counted
            t0 = time.perf_counter()
            learner.update(dict(batch), epochs=6, minibatch=1024, rng=np.random.default_rng(1))
            times.append(time.perf_counter() - t0)
        print(f"{name}: {min(times[1:]):.3f} s per learning round")
