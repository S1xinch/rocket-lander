"""SAC (Soft Actor-Critic) for the rocket's brain, in plain numpy (or CuPy on an NVIDIA GPU).

PPO learns from each flight once and throws it away. SAC keeps the last few hundred thousand
steps in a replay memory and keeps learning from them, so it needs far fewer flights to learn the
same thing. Two critics guess how good an action is in a situation (the lower guess is trusted, so
they don't fool themselves), and the brain is pushed towards actions they rate highly while
keeping some randomness, whose amount tunes itself.

It trains the same actor network PPO and ES do. Its own noise level, critics and temperature are
kept in sac.npz next to the brain.

Handing over a brain another method trained: fresh critics only know the few flights in memory, and
following their guesses wrecked a brain that landed 86% of the time down to 0% within a couple of rounds
(it came back about 150 rounds later). So until the critics have caught up they learn alone, and then the
brain is held close to how it flew when SAC took over (the TD3+BC pull), a hold that fades out over HANDOVER
learning steps. Critics saved after another method trained the brain are out of date, so they do the same.

shortcut: actions are clipped to [-1, 1] rather than squashed with tanh, so the actor keeps PPO's
format and saved brains fly the same in the app. A small penalty keeps its outputs inside the range.
"""
from __future__ import annotations

import copy

import numpy as np

from .batch import NONE, RESULT_NAMES, TIMEOUT
from .backend import save_npz, to_host
from .ppo import MLP, Adam
from .sim import ACT_DIM, OBS_DIM

GAMMA = 0.995       # same horizon as PPO: at 0.99 hovering until time runs out looked better than trying to land
TAU = 0.005           # how fast the slow copies of the critics follow the real ones
LR = 3e-4
LR_ALPHA = 1e-3       # the temperature has to travel a long way, so it gets a faster rate
BOUND = 1.0           # penalty for actor outputs outside [-1, 1], where clipping hides them from the critics
WARMUP = 10_000       # steps in memory before learning starts
CRITIC_WARMUP = 5_000 # fresh critics learn alone this many steps first, so they can't wreck a brain that already flies
HANDOVER = 20_000     # learning steps over which the hold on the handed-over brain fades out
HOLD = 2.5            # TD3+BC's balance between the critics' advice and flying as before
TARGET_ENTROPY = -float(ACT_DIM)


class SAC:
    def __init__(self, agent, rng, memory, batch, updates, seed=0):
        xp = self.xp = agent.xp
        self.agent, self.rng = agent, rng
        self.actor = agent.actor
        self.batch, self.updates = batch, updates
        init = np.random.default_rng(seed + 7)
        sizes = [OBS_DIM + ACT_DIM, *agent.hidden, 1]
        self.q = [MLP(sizes, init, out_scale=1.0, xp=xp) for _ in range(2)]
        self.q_slow = [MLP(sizes, init, out_scale=1.0, xp=xp) for _ in range(2)]
        for q, s in zip(self.q, self.q_slow):
            for a, b in zip(s.params, q.params):
                a[...] = b
        self.log_std = xp.full(ACT_DIM, -1.0, dtype=np.float32)
        self.log_alpha = xp.full(1, np.log(0.05), dtype=np.float32)   # rewards per step are small next to landing
        self.opt_actor = Adam(self.actor.params + [self.log_std], LR)
        self.opt_q = Adam(self.q[0].params + self.q[1].params, LR)
        self.opt_alpha = Adam([self.log_alpha], LR_ALPHA)
        f = lambda *shape: xp.zeros((memory,) + shape, dtype=np.float32)
        self.mem = {"obs": f(OBS_DIM), "act": f(ACT_DIM), "rew": f(), "next": f(OBS_DIM), "done": f()}
        self.size = self.ptr = 0
        self.obs = None
        self.take_over()

    def take_over(self):
        """Critics that don't know this brain yet: they learn alone, then the brain is held close to how it flies now."""
        self.actor_wait = CRITIC_WARMUP
        self.anchor, self.hold = copy.copy(self.actor), HANDOVER
        self.anchor.params = [p.copy() for p in self.actor.params]

    # ---------------------------------------------------------------- saving
    def state(self, steps=0):
        d = {f"q{k}_{i}": to_host(p) for k, q in enumerate(self.q + self.q_slow) for i, p in enumerate(q.params)}
        d["log_std"], d["log_alpha"] = to_host(self.log_std), to_host(self.log_alpha)
        d["steps"] = np.array(steps)
        return d

    def save(self, path, steps=0):
        """steps: the brain's training steps so far, so loading can tell if another method trained it since."""
        save_npz(path, self.state(steps))

    def load(self, path, steps=0):
        """Pick up the critics from last time. Returns "" if it worked, else why not (and keeps fresh ones).
        If the brain has trained since (another method), the critics are kept but treated as new."""
        xp = self.xp
        try:
            with np.load(path) as d:
                nets = self.q + self.q_slow
                pairs = [(p, d[f"q{k}_{i}"]) for k, q in enumerate(nets) for i, p in enumerate(q.params)]
                bad = [(p.shape, v.shape) for p, v in pairs if p.shape != v.shape]
                if bad:
                    return f"they were {bad[0][1]} where this brain needs {bad[0][0]}"
                for p, v in pairs:
                    p[...] = xp.asarray(v)
                self.log_std[...] = xp.asarray(d["log_std"])
                self.log_alpha[...] = xp.asarray(d["log_alpha"])
                current = "steps" in d and int(d["steps"]) == steps
            if current:
                self.actor_wait, self.anchor, self.hold = 0, None, 0
            return ""
        except Exception as e:      # a damaged file just means fresh critics
            return f"{type(e).__name__}: {e}"

    # ---------------------------------------------------------------- flying
    def randn(self, shape):
        if self.xp is np:
            return self.rng.standard_normal(shape, dtype=np.float32)
        return self.xp.random.standard_normal(shape, dtype=np.float32)

    def remember(self, obs, act, rew, nxt, done):
        xp, n, cap = self.xp, len(obs), len(self.mem["rew"])
        i = xp.asarray((self.ptr + np.arange(n)) % cap)
        for k, v in (("obs", obs), ("act", act), ("rew", rew), ("next", nxt), ("done", done)):
            self.mem[k][i] = v.astype(np.float32)
        self.ptr = (self.ptr + n) % cap
        self.size = min(self.size + n, cap)

    def fly(self, envs, n_steps):
        xp, sim = self.xp, envs.sim
        episodes = []
        if self.obs is None:
            self.obs = sim.observe()
        obs = self.obs
        std = xp.exp(self.log_std)
        for _ in range(n_steps):
            mu, _ = self.actor.forward(obs)
            act = xp.clip(mu + std * self.randn(mu.shape), -1, 1)
            rew, res = sim.step(act)
            nxt = sim.observe()
            # crashing and landing are endings; running out of time isn't, so it still counts what comes next
            done = ((res != NONE) & (res != TIMEOUT)).astype(np.float32)
            self.remember(obs, act, rew, nxt, done)
            ended = to_host(xp.nonzero(res)[0])
            if len(ended):
                res_h = to_host(res)
                episodes += [(envs.levels[i], RESULT_NAMES[int(res_h[i])]) for i in ended]
                envs.reset_many(ended)
                nxt = sim.observe()
            obs = nxt
        self.obs = obs
        return n_steps * sim.n, episodes

    # ---------------------------------------------------------------- learning
    def q_both(self, nets, obs, act):
        x = self.xp.concatenate([obs, act], axis=1)
        return [q.forward(x) for q in nets]

    def learn(self):
        xp, B = self.xp, self.batch
        i = xp.asarray(self.rng.integers(0, self.size, B))
        obs, act, rew, nxt, done = (self.mem[k][i] for k in ("obs", "act", "rew", "next", "done"))
        alpha = float(xp.exp(self.log_alpha)[0])
        std = xp.exp(self.log_std)
        entropy = float(self.log_std.sum()) + 0.5 * ACT_DIM * float(np.log(2 * np.pi * np.e))

        # critics: aim at reward + what comes next (lower slow-critic guess, plus the randomness bonus)
        mu_n, _ = self.actor.forward(nxt)
        a_n = xp.clip(mu_n + std * self.randn(mu_n.shape), -1, 1)
        (q1n, _), (q2n, _) = self.q_both(self.q_slow, nxt, a_n)
        target = rew + GAMMA * (1 - done) * (xp.minimum(q1n, q2n)[:, 0] + alpha * entropy)
        grads, q_loss = [], 0.0
        for (q, acts), net in zip(self.q_both(self.q, obs, act), self.q):
            err = q[:, 0] - target
            q_loss += float((err ** 2).mean())
            grads += net.backward(acts, (err / B)[:, None])
        self.opt_q.step(self.q[0].params + self.q[1].params, grads)
        self.soft_update()
        if self.actor_wait > 0:
            self.actor_wait -= 1
            return {"q_loss": q_loss / 2, "alpha": alpha, "entropy": entropy, "critics_warming_up": self.actor_wait}

        # actor: towards actions the critics rate highly, staying inside the limits
        mu, a_acts = self.actor.forward(obs)
        noise = self.randn(mu.shape)
        a = mu + std * noise
        inside = (xp.abs(a) < 1).astype(np.float32)
        x = xp.concatenate([obs, xp.clip(a, -1, 1)], axis=1)
        (q1, acts1), (q2, acts2) = self.q[0].forward(x), self.q[1].forward(x)
        first = (q1 <= q2).astype(np.float32)
        ones = xp.ones_like(q1) / B
        _, g1 = self.q[0].backward(acts1, ones * first, input_grad=True)
        _, g2 = self.q[1].backward(acts2, ones * (1 - first), input_grad=True)
        d_a = -(g1 + g2)[:, OBS_DIM:] * inside
        out = xp.maximum(xp.abs(mu) - 1, 0)
        d_mu = d_a + 2 * BOUND * out * xp.sign(mu) / B
        if self.hold > 0:
            mu0, _ = self.anchor.forward(obs)
            pull = float(xp.abs(xp.minimum(q1, q2)).mean()) / HOLD * self.hold / HANDOVER
            d_mu = d_mu + 2 * pull * (mu - mu0) / B
            self.hold -= 1
            if self.hold == 0:
                self.anchor = None
        d_log_std = (d_a * noise * std).sum(0) - alpha
        self.opt_actor.step(self.actor.params + [self.log_std], self.actor.backward(a_acts, d_mu) + [d_log_std])
        xp.clip(self.log_std, -5.0, 0.5, out=self.log_std)

        # temperature: more randomness if it's below the target, less if above
        self.opt_alpha.step([self.log_alpha], [xp.full(1, alpha * (entropy - TARGET_ENTROPY), dtype=np.float32)])
        return {"q_loss": q_loss / 2, "q": float(xp.minimum(q1, q2).mean()), "alpha": alpha, "entropy": entropy}

    def soft_update(self):
        for q, s in zip(self.q, self.q_slow):
            for p_s, p in zip(s.params, q.params):
                p_s *= 1 - TAU
                p_s += TAU * p

    def train(self, envs, n_steps):
        """Fly every rocket n_steps, then learn. Returns (steps flown, [(level, result)], stats)."""
        steps, episodes = self.fly(envs, n_steps)
        stats = {}
        if self.size >= WARMUP:
            for _ in range(self.updates):
                stats = self.learn()
        return steps, episodes, stats
