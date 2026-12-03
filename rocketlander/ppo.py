"""PPO (Proximal Policy Optimization) written with plain numpy.

Two small neural networks:
  actor:  48 sensor numbers -> 2 actions (throttle, engine angle), plus a learned noise level
  critic: 48 sensor numbers -> 1 number (how good this situation looks)

Gradients are worked out by hand (backprop) so no PyTorch is needed.
"""
from __future__ import annotations

import json

import numpy as np

GAMMA = 0.995


class MLP:
    """Fully connected network with tanh hidden layers and a linear output."""

    def __init__(self, sizes, rng, out_scale=0.01):
        self.params = []
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i]) if i < len(sizes) - 2 else out_scale
            self.params.append(rng.normal(0, scale, (sizes[i], sizes[i + 1])).astype(np.float32))
            self.params.append(np.zeros(sizes[i + 1], dtype=np.float32))

    def forward(self, x):
        acts = [x]
        n = len(self.params) // 2
        for i in range(n):
            x = x @ self.params[2 * i] + self.params[2 * i + 1]
            if i < n - 1:
                x = np.tanh(x)
            acts.append(x)
        return x, acts

    def backward(self, acts, grad_out):
        grads = [None] * len(self.params)
        n = len(self.params) // 2
        g = grad_out
        for i in reversed(range(n)):
            grads[2 * i] = acts[i].T @ g
            grads[2 * i + 1] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.params[2 * i].T) * (1 - acts[i] ** 2)
        return grads


class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


class Agent:
    def __init__(self, obs_dim, act_dim, hidden=(128, 128), seed=0, lr=3e-4):
        rng = np.random.default_rng(seed)
        self.actor = MLP([obs_dim, *hidden, act_dim], rng, out_scale=0.01)
        self.critic = MLP([obs_dim, *hidden, 1], rng, out_scale=1.0)
        self.log_std = np.full(act_dim, -0.5, dtype=np.float32)
        self.lr = lr
        self.opt = Adam(self.all_params(), lr)

    def all_params(self):
        return self.actor.params + self.critic.params + [self.log_std]

    # -------------------------------------------------------- acting
    def act(self, obs, rng):
        mu, _ = self.actor.forward(obs)
        std = np.exp(self.log_std)
        a = mu + std * rng.standard_normal(mu.shape, dtype=np.float32)
        return a, self.log_prob(a, mu), self.value(obs)

    def log_prob(self, a, mu):
        std = np.exp(self.log_std)
        z = (a - mu) / std
        return -0.5 * (z ** 2).sum(-1) - self.log_std.sum() - 0.5 * len(self.log_std) * np.log(2 * np.pi)

    def value(self, obs):
        v, _ = self.critic.forward(obs)
        return v[..., 0]

    # -------------------------------------------------------- learning
    def losses_and_grads(self, obs, act, old_logp, adv, ret, clip=0.2, vf_coef=0.5, ent_coef=0.0):
        B = len(obs)
        mu, a_acts = self.actor.forward(obs)
        std = np.exp(self.log_std)
        logp = self.log_prob(act, mu)
        ratio = np.exp(logp - old_logp)
        s1 = ratio * adv
        s2 = np.clip(ratio, 1 - clip, 1 + clip) * adv
        pi_loss = -np.minimum(s1, s2).mean()
        # gradient of the clipped objective w.r.t. logp: only where the unclipped term is the minimum
        use = (s1 <= s2).astype(np.float32)
        d_logp = -(use * adv * ratio) / B
        z = (act - mu) / std
        d_mu = d_logp[:, None] * z / std
        d_logstd = (d_logp[:, None] * (z ** 2 - 1)).sum(0) - ent_coef  # entropy = sum(log_std) + c
        a_grads = self.actor.backward(a_acts, d_mu)

        v, c_acts = self.critic.forward(obs)
        v = v[:, 0]
        v_loss = 0.5 * ((v - ret) ** 2).mean()
        c_grads = self.critic.backward(c_acts, (vf_coef * (v - ret) / B)[:, None])

        stats = {"pi_loss": float(pi_loss), "v_loss": float(v_loss),
                 "clip_frac": float((np.abs(ratio - 1) > clip).mean()),
                 "approx_kl": float(((ratio - 1) - np.log(ratio)).mean())}
        return a_grads + c_grads + [d_logstd], stats

    def update(self, batch, epochs=6, minibatch=1024, clip=0.2, max_grad=0.5, rng=None):
        rng = rng or np.random.default_rng()
        obs, act, old_logp, adv, ret = (batch[k] for k in ("obs", "act", "logp", "adv", "ret"))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(obs)
        stats = {}
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, minibatch):
                mb = idx[s:s + minibatch]
                grads, stats = self.losses_and_grads(obs[mb], act[mb], old_logp[mb], adv[mb], ret[mb], clip)
                norm = np.sqrt(sum((g ** 2).sum() for g in grads))
                if norm > max_grad:
                    grads = [g * (max_grad / norm) for g in grads]
                self.opt.step(self.all_params(), grads)
            if stats.get("approx_kl", 0) > 0.03:
                break
        np.clip(self.log_std, -2.5, 0.5, out=self.log_std)
        return stats

    # -------------------------------------------------------- saving
    def state(self):
        d = {f"p{i}": p for i, p in enumerate(self.all_params())}
        d.update({f"m{i}": m for i, m in enumerate(self.opt.m)})
        d.update({f"v{i}": v for i, v in enumerate(self.opt.v)})
        d["adam_t"] = np.array(self.opt.t)
        return d

    def load_state(self, d):
        for i, p in enumerate(self.all_params()):
            p[...] = d[f"p{i}"]
        for i in range(len(self.opt.m)):
            self.opt.m[i][...] = d[f"m{i}"]
            self.opt.v[i][...] = d[f"v{i}"]
        self.opt.t = int(d["adam_t"])

    def export_policy(self, path, meta=None):
        """Save just the actor in the format NumpyPolicy reads."""
        arrays = {}
        for i in range(len(self.actor.params) // 2):
            arrays[f"w{i}"] = self.actor.params[2 * i].astype(np.float32)
            arrays[f"b{i}"] = self.actor.params[2 * i + 1].astype(np.float32)
        arrays["n_layers"] = np.array(len(self.actor.params) // 2)
        arrays["meta"] = np.array(json.dumps(meta or {}))
        np.savez_compressed(path, **arrays)

    def actor_weights(self):
        return [p.astype(np.float32) for p in self.actor.params]


def gae(rewards, values, dones, last_values, gamma=GAMMA, lam=0.95):
    """rewards/values/dones shaped (T, N). dones[t] means the episode ended after step t."""
    T = len(rewards)
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1])
    for t in reversed(range(T)):
        nxt = last_values if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * nxt * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values
