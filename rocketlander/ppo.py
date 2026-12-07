"""PPO (Proximal Policy Optimization) written with plain numpy.

Two small neural networks:
  actor:  48 sensor numbers -> 2 actions (throttle, engine angle), plus a learned noise level
  critic: 48 sensor numbers -> 1 number (how good this situation looks)

Gradients are worked out by hand (backprop) so no PyTorch is needed.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .backend import array_module, save_npz, to_host

GAMMA = 0.995
# CAPS (Conditioning for Action Policy Smoothness): small penalties that teach smooth control
CAPS_TIME = 0.05      # controls shouldn't jump between one moment and the next
CAPS_SPACE = 0.05     # nearly identical situations should get nearly identical controls
CAPS_NOISE = 0.05     # how far "nearly identical" is, in sensor units
# Prediction helper: a linear head on the actor's last hidden layer guesses how every sensor changes by the next
# step (from that layer plus the action taken). Its error trains the actor's hidden layers on the physics every
# step, not just from late, noisy rewards. 0 = off; an experiment, set with ROCKET_PRED_COEF for now.
PRED_COEF = float(os.environ.get("ROCKET_PRED_COEF", "0"))


class MLP:
    """Fully connected network with tanh hidden layers and a linear output."""

    def __init__(self, sizes, rng, out_scale=0.01, xp=np):
        self.xp = xp
        self.params = []
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i]) if i < len(sizes) - 2 else out_scale
            self.params.append(xp.asarray(rng.normal(0, scale, (sizes[i], sizes[i + 1])).astype(np.float32)))
            self.params.append(xp.zeros(sizes[i + 1], dtype=np.float32))

    def forward(self, x):
        acts = [x]
        n = len(self.params) // 2
        for i in range(n):
            x = x @ self.params[2 * i] + self.params[2 * i + 1]
            if i < n - 1:
                x = self.xp.tanh(x)
            acts.append(x)
        return x, acts

    def backward(self, acts, grad_out, input_grad=False, hidden_grad=None):
        """Gradients for every weight; with input_grad, also (grads, gradient for the input).
        hidden_grad is an extra gradient arriving at the last hidden layer's output (the prediction head's)."""
        grads = [None] * len(self.params)
        n = len(self.params) // 2
        g = grad_out
        for i in reversed(range(n)):
            grads[2 * i] = acts[i].T @ g
            grads[2 * i + 1] = g.sum(axis=0)
            if i > 0:
                g = g @ self.params[2 * i].T
                if i == n - 1 and hidden_grad is not None:
                    g = g + hidden_grad
                g = g * (1 - acts[i] ** 2)
        if input_grad:
            return grads, g @ self.params[0].T
        return grads


class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.xp = array_module(params[0])
        self.m = [self.xp.zeros_like(p) for p in params]
        self.v = [self.xp.zeros_like(p) for p in params]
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
            p -= self.lr * mh / (self.xp.sqrt(vh) + self.eps)


DEFAULT_HIDDEN = (128, 128)
GROW_SCALE = 0.2      # a new layer starts as tanh(0.2 x) / 0.2, which is within 1.3% of passing x straight through


def grow_mlp(params, old_hidden, new_hidden, rng):
    """Make a bigger network that computes (nearly) the same thing. Wider layers get new neurons whose
    outgoing weights are zero, so nothing changes; extra layers go in just before the output and start
    out passing signals straight through. Needs at least as many layers, each at least as wide."""
    p = [np.array(x) for x in params]
    for i, (old, new) in enumerate(zip(old_hidden, new_hidden)):
        if new > old:
            w, b, w_out = p[2 * i], p[2 * i + 1], p[2 * i + 2]
            extra = rng.normal(0, np.sqrt(2.0 / w.shape[0]), (w.shape[0], new - old)).astype(np.float32)
            p[2 * i] = np.hstack([w, extra])
            p[2 * i + 1] = np.concatenate([b, np.zeros(new - old, np.float32)])
            p[2 * i + 2] = np.vstack([w_out, np.zeros((new - old, w_out.shape[1]), np.float32)])
    for new in new_hidden[len(old_hidden):]:
        prev = p[-2].shape[0]
        w = np.zeros((prev, new), np.float32)
        w[:, :prev] = GROW_SCALE * np.eye(prev, dtype=np.float32)
        w[:, prev:] = rng.normal(0, np.sqrt(2.0 / prev), (prev, new - prev))
        w_out = np.vstack([p[-2] / GROW_SCALE, np.zeros((new - prev, p[-2].shape[1]), np.float32)])
        p[-2:-1] = [w, np.zeros(new, np.float32), w_out]
    return p


def can_grow(old_hidden, new_hidden):
    return (len(new_hidden) >= len(old_hidden) and all(n >= o for o, n in zip(old_hidden, new_hidden))
            and all(new_hidden[i] >= new_hidden[i - 1] for i in range(len(old_hidden), len(new_hidden))))


class Agent:
    def __init__(self, obs_dim, act_dim, hidden=DEFAULT_HIDDEN, seed=0, lr=3e-4, xp=np):
        rng = np.random.default_rng(seed)
        self.xp = xp
        self.hidden = tuple(hidden)
        self.actor = MLP([obs_dim, *hidden, act_dim], rng, out_scale=0.01, xp=xp)
        self.critic = MLP([obs_dim, *hidden, 1], rng, out_scale=1.0, xp=xp)
        self.log_std = xp.full(act_dim, -0.5, dtype=np.float32)
        self.pred_coef = PRED_COEF
        self.pred = []            # prediction head [weights, bias], only when it's switched on
        if self.pred_coef > 0:
            self.pred = [xp.zeros((hidden[-1] + act_dim, obs_dim), dtype=np.float32),
                         xp.zeros(obs_dim, dtype=np.float32)]
        self.lr = lr
        self.opt = Adam(self.all_params(), lr)
        self.caps_scale = 0.0     # smoothness weight; the trainer turns it up once the rocket can land

    def all_params(self):
        return self.actor.params + self.critic.params + [self.log_std] + self.pred   # head last: old saves line up

    # -------------------------------------------------------- acting
    def act(self, obs, rng):
        mu, _ = self.actor.forward(obs)
        std = self.xp.exp(self.log_std)
        a = mu + std * self.randn(mu.shape, rng)
        return a, self.log_prob(a, mu), self.value(obs)

    def randn(self, shape, rng):
        """Standard normal noise made where the network lives (CPU or GPU)."""
        if self.xp is np:
            return rng.standard_normal(shape, dtype=np.float32)
        return self.xp.random.standard_normal(shape, dtype=np.float32)

    def log_prob(self, a, mu):
        std = self.xp.exp(self.log_std)
        z = (a - mu) / std
        return -0.5 * (z ** 2).sum(-1) - self.log_std.sum() - 0.5 * len(self.log_std) * float(np.log(2 * np.pi))

    def value(self, obs):
        v, _ = self.critic.forward(obs)
        return v[..., 0]

    # -------------------------------------------------------- learning
    def losses_and_grads(self, obs, act, old_logp, adv, ret, clip=0.2, vf_coef=0.5, ent_coef=0.0,
                         obs_next=None, has_next=None, noise=None, caps_scale=1.0, pred_target=None, pred_mask=None):
        B = len(obs)
        xp = self.xp
        mu, a_acts = self.actor.forward(obs)
        std = xp.exp(self.log_std)
        logp = self.log_prob(act, mu)
        ratio = xp.exp(logp - old_logp)
        s1 = ratio * adv
        s2 = xp.clip(ratio, 1 - clip, 1 + clip) * adv
        pi_loss = -xp.minimum(s1, s2).mean()
        # gradient of the clipped objective w.r.t. logp: only where the unclipped term is the minimum
        use = (s1 <= s2).astype(np.float32)
        d_logp = -(use * adv * ratio) / B
        z = (act - mu) / std
        d_mu = d_logp[:, None] * z / std
        d_logstd = (d_logp[:, None] * (z ** 2 - 1)).sum(0) - ent_coef  # entropy = sum(log_std) + c
        pred_loss, p_grads, h_grad = 0.0, [], None
        if self.pred and pred_target is not None:
            # guess each sensor's (scaled) change from the last hidden layer + the action taken
            x = xp.concatenate([a_acts[-2], act.astype(a_acts[-2].dtype)], axis=1)
            err = (x @ self.pred[0] + self.pred[1] - pred_target) * pred_mask[:, None]
            k = self.pred_coef / (B * pred_target.shape[1])
            pred_loss = k * (err ** 2).sum()
            d_pred = 2 * k * err
            p_grads = [x.T @ d_pred, d_pred.sum(0)]
            h_grad = d_pred @ self.pred[0][:a_acts[-2].shape[1]].T
        a_grads = self.actor.backward(a_acts, d_mu, hidden_grad=h_grad)
        caps_t = caps_s = 0.0
        if obs_next is not None and caps_scale > 0:
            ct, cs = CAPS_TIME * caps_scale, CAPS_SPACE * caps_scale
            # temporal: mean controls now vs next step (only where the episode carries on)
            mu_n, n_acts = self.actor.forward(obs_next)
            diff = (mu - mu_n) * has_next[:, None]
            caps_t = ct * (diff ** 2).sum(1).mean()
            g = 2 * ct * diff / B
            # spatial: mean controls for a slightly nudged copy of the same situation
            mu_s, s_acts = self.actor.forward(obs + noise)
            diff_s = mu_s - mu
            caps_s = cs * (diff_s ** 2).sum(1).mean()
            g_s = 2 * cs * diff_s / B
            for extra in (self.actor.backward(a_acts, g - g_s), self.actor.backward(n_acts, -g),
                          self.actor.backward(s_acts, g_s)):
                a_grads = [x + y for x, y in zip(a_grads, extra)]

        v, c_acts = self.critic.forward(obs)
        v = v[:, 0]
        v_loss = 0.5 * ((v - ret) ** 2).mean()
        c_grads = self.critic.backward(c_acts, (vf_coef * (v - ret) / B)[:, None])

        stats = {"pi_loss": float(pi_loss), "v_loss": float(v_loss), "caps_time": float(caps_t),
                 "caps_space": float(caps_s), "pred_loss": float(pred_loss),
                 "clip_frac": float((xp.abs(ratio - 1) > clip).mean()),
                 "approx_kl": float(((ratio - 1) - xp.log(ratio)).mean())}
        return a_grads + c_grads + [d_logstd] + p_grads, stats

    def update(self, batch, epochs=6, minibatch=1024, clip=0.2, max_grad=0.5, rng=None, target_kl=None):
        """target_kl turns on a self-adjusting learning rate: up when the brain barely changed, down when it
        changed a lot. That keeps learning steady whatever the batch size (many CPU processes or a GPU)."""
        rng = rng or np.random.default_rng()
        xp = self.xp
        obs, act, old_logp, adv, ret = (batch[k] for k in ("obs", "act", "logp", "adv", "ret"))
        obs_next, has_next = batch.get("obs_next"), batch.get("has_next")
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(obs)
        target = mask = None
        if self.pred and obs_next is not None:
            mask = has_next
            delta = obs_next - obs
            spread = xp.sqrt((delta ** 2 * mask[:, None]).sum(0) / max(float(mask.sum()), 1.0)) + 1e-3
            target = delta / spread       # each sensor counts the same, whatever its range
        stats = {}
        for _ in range(epochs):
            idx = xp.asarray(rng.permutation(n))
            kls = []
            for s in range(0, n, minibatch):
                mb = idx[s:s + minibatch]
                caps = {}
                if obs_next is not None and self.caps_scale > 0:
                    caps = dict(caps_scale=self.caps_scale, obs_next=obs_next[mb], has_next=has_next[mb],
                                noise=CAPS_NOISE * self.randn(obs[mb].shape, rng))
                if target is not None:
                    caps.update(pred_target=target[mb], pred_mask=mask[mb])
                grads, stats = self.losses_and_grads(obs[mb], act[mb], old_logp[mb], adv[mb], ret[mb], clip, **caps)
                norm = float(xp.sqrt(sum((g ** 2).sum() for g in grads)))
                if norm > max_grad:
                    grads = [g * (max_grad / norm) for g in grads]
                self.opt.step(self.all_params(), grads)
                kls.append(stats["approx_kl"])
                if target_kl:
                    kl = stats["approx_kl"]
                    if kl > 2 * target_kl:
                        self.opt.lr = max(self.opt.lr / 1.5, 1e-5)
                    elif kl < target_kl / 2:
                        self.opt.lr = min(self.opt.lr * 1.5, 3e-3)
            if np.mean(kls) > (4 * target_kl if target_kl else 0.03):   # moved far enough; stop before overshooting
                break
        xp.clip(self.log_std, -2.5, 0.5, out=self.log_std)
        return stats

    # -------------------------------------------------------- saving
    def state(self):
        d = {f"p{i}": to_host(p) for i, p in enumerate(self.all_params())}
        d.update({f"m{i}": to_host(m) for i, m in enumerate(self.opt.m)})
        d.update({f"v{i}": to_host(v) for i, v in enumerate(self.opt.v)})
        d["adam_t"] = np.array(self.opt.t)
        return d

    def load_state(self, d):
        xp = self.xp
        for i, p in enumerate(self.all_params()):
            if f"p{i}" in d:              # a save from before the prediction head: the head starts fresh
                p[...] = xp.asarray(d[f"p{i}"])
        for i in range(len(self.opt.m)):
            if f"m{i}" not in d:
                continue
            self.opt.m[i][...] = xp.asarray(d[f"m{i}"])
            self.opt.v[i][...] = xp.asarray(d[f"v{i}"])
        self.opt.t = int(d["adam_t"])

    def export_policy(self, path, meta=None):
        """Save just the actor in the format NumpyPolicy reads."""
        arrays = {}
        for i in range(len(self.actor.params) // 2):
            arrays[f"w{i}"] = to_host(self.actor.params[2 * i]).astype(np.float32)
            arrays[f"b{i}"] = to_host(self.actor.params[2 * i + 1]).astype(np.float32)
        arrays["n_layers"] = np.array(len(self.actor.params) // 2)
        arrays["meta"] = np.array(json.dumps(meta or {}))
        save_npz(path, arrays)

    def actor_weights(self):
        return [to_host(p).astype(np.float32) for p in self.actor.params]


def gae(rewards, values, dones, last_values, gamma=GAMMA, lam=0.95):
    """rewards/values/dones shaped (T, N). dones[t] means the episode ended after step t."""
    xp = array_module(rewards)
    T = len(rewards)
    adv = xp.zeros_like(rewards)
    last = xp.zeros(rewards.shape[1], dtype=rewards.dtype)
    for t in reversed(range(T)):
        nxt = last_values if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * nxt * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values
