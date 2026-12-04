"""Evolution strategies (the OpenAI 2017 kind) for the rocket's brain.

Every rocket in the batch flies one whole attempt with its own slightly nudged copy of the brain.
Rockets come in pairs on the same layout, nudged in opposite directions, and the brain moves
towards the nudges that scored better. No critic and no backprop: just flying, which is what the
batched simulator is good at, so more rockets means a better estimate each round.

The nudged copies fly worse than the brain itself, most of all where flying has to be precise
(threading between obstacles), so the landing rates and level unlocks come from a few rockets that
fly the brain un-nudged. Counting the nudged ones held Obstacles at about 50% however good the brain got.

It trains the same actor network PPO does (the critic is left alone), so you can switch between
them on one brain.
"""
from __future__ import annotations

import copy

from .batch import NONE, RESULT_NAMES
from .backend import to_host
from .ppo import Adam
from . import sim as _sim

SIGMA = 0.02          # how far each copy is nudged
CLEAN = 8             # 1 rocket in this many flies the brain itself, un-nudged, to measure the landing rate
LR = 0.01
WEIGHT_DECAY = 0.005  # keeps weights from creeping up, which nudges of a fixed size would otherwise allow


class ES:
    def __init__(self, agent, rng):
        self.agent = agent
        self.xp = agent.xp
        self.rng = rng
        self.opt = Adam(agent.actor.params, lr=LR)

    def randn(self, shape):
        xp = self.xp
        if xp.__name__ == "numpy":
            return self.rng.standard_normal(shape, dtype=xp.float32)
        return xp.random.standard_normal(shape, dtype=xp.float32)

    def train(self, envs):
        """One generation. Returns (steps flown, [(level, result)] of the un-nudged rockets, stats)."""
        xp, sim = self.xp, envs.sim
        clean = sim.n // CLEAN
        half = (sim.n - clean) // 2
        n = 2 * half + clean
        params = self.agent.actor.params
        eps = [self.randn((half,) + p.shape) for p in params]
        nudged = [p + SIGMA * xp.concatenate([e, -e, xp.zeros((clean,) + p.shape, dtype=p.dtype)])
                  for p, e in zip(params, eps)]

        picks = [envs.choose() for _ in range(half)]          # rocket k and k + half share a layout
        extra = [envs.choose() for _ in range(clean)]
        lvs = [lv for lv, _, _ in picks] + [copy.deepcopy(lv) for lv, _, _ in picks] + [lv for lv, _, _ in extra]
        routes = [r for _, r, _ in picks] * 2 + [r for _, r, _ in extra]
        levels = [lvl for _, _, lvl in picks] * 2 + [lvl for _, _, lvl in extra]
        start = [copy.deepcopy(lv) for lv in lvs]
        idx = list(range(n))
        sim.set_levels(idx, lvs, routes)

        ret = xp.zeros(sim.n, dtype=xp.float32)
        alive = xp.zeros(sim.n, dtype=bool)
        alive[:n] = True
        outcome = xp.zeros(sim.n, dtype=int)
        steps = 0
        for _ in range(_sim.flight_steps() + 1):
            x = sim.observe()[:n]
            last = len(nudged) // 2 - 1
            for i in range(last + 1):
                x = xp.matmul(x[:, None, :], nudged[2 * i])[:, 0, :] + nudged[2 * i + 1]
                if i < last:
                    x = xp.tanh(x)
            acts = xp.zeros((sim.n, x.shape[1]), dtype=xp.float32)
            acts[:n] = x
            rew, res = sim.step(acts)
            steps += int(alive.sum())
            ret += xp.where(alive, rew, 0.0).astype(xp.float32)
            ended = alive & (res != NONE)
            outcome = xp.where(ended, res, outcome)
            alive &= ~ended
            done = to_host(xp.nonzero(res != NONE)[0])
            if len(done):     # finished rockets must be given a level again; they just sit out the rest
                sim.set_levels(list(done), [copy.deepcopy(start[i]) for i in done], [routes[i] for i in done])
            if not bool(alive.any()):
                break

        # rank the scores instead of using them raw, so one lucky landing doesn't swamp the rest
        r = ret[:2 * half]
        ranks = xp.argsort(xp.argsort(r)).astype(xp.float32) / max(2 * half - 1, 1) - 0.5
        diff = ranks[:half] - ranks[half:2 * half]
        grads = [-(xp.tensordot(diff, e, axes=1)) / (2 * half * SIGMA) + WEIGHT_DECAY * p
                 for e, p in zip(eps, params)]
        self.opt.step(params, grads)
        out = to_host(outcome[:n])
        episodes = [(levels[i], RESULT_NAMES[int(out[i])]) for i in range(2 * half, n)]
        return steps, episodes, {"mean_return": float(r.mean()), "best_return": float(r.max()),
                                 "brain_return": float(ret[2 * half:n].mean())}
