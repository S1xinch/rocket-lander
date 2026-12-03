"""Training loop: worker processes fly rockets, the learner updates the networks.

Used by the app's Train screen (runs in a background process) and by train.py.
Everything is saved in a "brain" folder so training can stop and carry on later.
"""
from __future__ import annotations

import collections
import copy
import glob
import json
import multiprocessing as mp
import os
import time

import numpy as np

from .levels import LEVEL_NAMES, make_level, respawn
from .ppo import GAMMA, Agent, gae
from .batch import RESULT_NAMES, TIMEOUT, BatchSim
from .sim import OBS_DIM, RouteMap

TOP_LEVEL = max(LEVEL_NAMES)
PASS_RATE = {1: 0.7, 2: 0.7, 3: 0.7, 4: 0.7, 5: 0.6, 6: 0.6, 7: 0.6, 8: 0.6}
PASS_WINDOW = 150
ROLLOUT_STEPS = 128       # steps each rocket flies between learning rounds
LOCAL_ENVS = 64           # rockets when training in a single process
POOL_SIZE = 64            # ready-made layouts kept per level, each with its route map built
POOL_REFRESH = 0.1        # chance a new rocket gets a brand-new layout instead of a pooled one
CKPT_EVERY = 100_000


# ---------------------------------------------------------------- rollouts
class EnvSet:
    """A batch of rockets in random levels, all stepped at once (see batch.py)."""

    def __init__(self, n, seed):
        self.rng = np.random.default_rng(seed)
        self.max_level = 1
        self.sim = BatchSim(n)
        self.levels = [0] * n
        self.pool = collections.defaultdict(list)    # level -> [(layout, route map)]
        for i in range(n):
            self.reset_one(i)

    def pick(self):
        if self.rng.random() < 0.5:
            return self.max_level
        return int(self.rng.integers(1, self.max_level + 1))

    def reset_one(self, i):
        """New episode for rocket i. Layouts come from a pool so their route maps (the slow part) get reused;
        each reuse gets a fresh start position, and the pool slowly refreshes so variety keeps growing."""
        n = self.pick()
        pool = self.pool[n]
        if len(pool) < POOL_SIZE or self.rng.random() < POOL_REFRESH:
            entry = (make_level(n, self.rng), RouteMap())
            if len(pool) < POOL_SIZE:
                pool.append(entry)
            else:
                pool[int(self.rng.integers(len(pool)))] = entry
        else:
            entry = pool[int(self.rng.integers(len(pool)))]
        layout, route = entry
        lv = respawn(copy.deepcopy(layout), n, self.rng)
        self.sim.set_level(i, lv, route)
        self.levels[i] = n

    def rollout(self, agent, n_steps):
        E = self.sim.n
        obs_buf = np.zeros((n_steps, E, OBS_DIM), dtype=np.float32)
        act_buf = np.zeros((n_steps, E, 2), dtype=np.float32)
        logp_buf = np.zeros((n_steps, E), dtype=np.float32)
        val_buf = np.zeros((n_steps, E), dtype=np.float32)
        rew_buf = np.zeros((n_steps, E), dtype=np.float32)
        done_buf = np.zeros((n_steps, E), dtype=np.float32)
        episodes = []
        obs = self.sim.observe()
        for t in range(n_steps):
            a, logp, v = agent.act(obs, self.rng)
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, a, logp, v
            rew, res = self.sim.step(a)
            obs = self.sim.observe()
            ended = np.nonzero(res)[0]
            if len(ended):
                timeout = res == TIMEOUT          # out of time isn't the end of the world: count what would come next
                if timeout.any():
                    rew[timeout] += GAMMA * agent.value(obs[timeout])
                for i in ended:
                    episodes.append((self.levels[i], RESULT_NAMES[res[i]]))
                    self.reset_one(i)
                done_buf[t, ended] = 1.0
                obs = self.sim.observe()
            rew_buf[t] = rew
        last_v = agent.value(obs)
        adv, ret = gae(rew_buf, val_buf, done_buf, last_v)
        flat = lambda x: x.reshape(n_steps * E, *x.shape[2:])
        return {"obs": flat(obs_buf), "act": flat(act_buf), "logp": flat(logp_buf),
                "adv": flat(adv), "ret": flat(ret)}, episodes


def _worker(conn, n_envs, seed):
    envs = EnvSet(n_envs, seed)
    agent = Agent(OBS_DIM, 2, seed=seed)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        params, max_level, n_steps = msg
        for p, q in zip(agent.all_params(), params):
            p[...] = q
        envs.max_level = max_level
        conn.send(envs.rollout(agent, n_steps))


# ---------------------------------------------------------------- learner
class Trainer:
    def __init__(self, brain_dir, n_workers=None, envs_per_worker=32, seed=None, log=print):
        self.brain = brain_dir
        os.makedirs(os.path.join(brain_dir, "checkpoints"), exist_ok=True)
        self.log = log
        if n_workers is None:
            n_workers = max(1, min((os.cpu_count() or 2) - 1, 32))
        self.n_workers = n_workers
        self.envs_per_worker = envs_per_worker
        self.seed = seed if seed is not None else int(time.time()) % 100000
        self.agent = Agent(OBS_DIM, 2, seed=self.seed)
        self.progress = {"timesteps": 0, "episodes": 0, "landings": 0, "level": 1,
                         "updates": 0, "hist": {}, "next_ckpt": 0}
        self.lock = None
        check_brain(brain_dir)
        self.load()
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=PASS_WINDOW))
        for k, v in self.progress["hist"].items():
            self.hist[int(k)].extend(v)
        self.workers = []
        self.pending = False
        self.local_envs = None
        self.sps = 0.0

    # ---- persistence
    def load(self):
        st = os.path.join(self.brain, "state.npz")
        pj = os.path.join(self.brain, "progress.json")
        if os.path.exists(st) and os.path.exists(pj):
            with np.load(st) as d:
                self.agent.load_state(d)
            with open(pj) as f:
                self.progress.update(json.load(f))

    def save(self):
        self.progress["hist"] = {str(k): [bool(x) for x in v] for k, v in self.hist.items()}
        tmp = os.path.join(self.brain, "state_tmp.npz")
        np.savez(tmp, **self.agent.state())
        os.replace(tmp, os.path.join(self.brain, "state.npz"))
        with open(os.path.join(self.brain, "progress.json"), "w") as f:
            json.dump(self.progress, f)
        self.agent.export_policy(os.path.join(self.brain, "policy.npz"), self.meta())

    def meta(self):
        p = self.progress
        return {"obs_dim": OBS_DIM, "timesteps": p["timesteps"], "episodes": p["episodes"], "landings": p["landings"],
                "level": p["level"], "updates": p["updates"], "rates": self.rates()}

    def rates(self):
        return {str(k): round(float(np.mean(v)), 3) for k, v in sorted(self.hist.items()) if len(v)}

    # ---- workers
    def start_workers(self):
        self.lock = take_lock(self.brain)
        if self.lock is None:
            raise RuntimeError("This brain is already being trained by another window or train.py.")
        if self.n_workers <= 1:
            self.local_envs = EnvSet(LOCAL_ENVS, self.seed)
            return
        ctx = mp.get_context("spawn")
        for i in range(self.n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, self.envs_per_worker, self.seed * 100 + i), daemon=True)
            p.start()
            self.workers.append((p, a))

    def stop_workers(self):
        if self.pending:      # collect the batch still in flight so workers aren't stuck sending it
            for _, conn in self.workers:
                try:
                    if conn.poll(10):
                        conn.recv()
                except (EOFError, OSError):
                    pass
            self.pending = False
        for p, conn in self.workers:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p, _ in self.workers:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
        self.workers = []

    def collect(self):
        level = self.progress["level"]
        if not self.workers:
            self.local_envs.max_level = level
            batch, eps = self.local_envs.rollout(self.agent, ROLLOUT_STEPS)
            return batch, eps
        # workers fly the next batch while the learner studies this one (one update behind, which PPO handles)
        if not self.pending:
            self.request(level)
        parts, eps = [], []
        for _, conn in self.workers:
            b, e = conn.recv()
            parts.append(b)
            eps += e
        batch = {k: np.concatenate([b[k] for b in parts]) for k in parts[0]}
        self.request(level)
        return batch, eps

    def request(self, level):
        params = [p.copy() for p in self.agent.all_params()]
        for _, conn in self.workers:
            conn.send((params, level, ROLLOUT_STEPS))
        self.pending = True

    # ---- one round: fly, learn, maybe level up
    def iterate(self):
        t0 = time.time()
        batch, episodes = self.collect()
        p = self.progress
        for level, result in episodes:
            ok = result == "landed"
            self.hist[level].append(ok)
            p["episodes"] += 1
            p["landings"] += ok
        # learning rate eases from 3e-4 to 1e-4 over the first 30M steps, then stays put
        self.agent.opt.lr = 3e-4 - 2e-4 * min(1.0, p["timesteps"] / 30e6)
        stats = self.agent.update(batch)
        n = len(batch["obs"])
        p["timesteps"] += n
        p["updates"] += 1
        self.sps = n / max(time.time() - t0, 1e-6)
        h = self.hist[p["level"]]
        leveled = False
        if p["level"] < TOP_LEVEL and len(h) >= PASS_WINDOW and np.mean(h) >= PASS_RATE[p["level"]]:
            p["level"] += 1
            leveled = True
            self.log(f"Level up: {p['level']} {LEVEL_NAMES[p['level']]} at {p['timesteps']:,} steps")
        if p["timesteps"] >= p["next_ckpt"]:
            p["next_ckpt"] = p["timesteps"] + CKPT_EVERY
            self.agent.export_policy(os.path.join(self.brain, "checkpoints",
                                                  f"ckpt_{p['timesteps']:010d}.npz"), self.meta())
        if p["updates"] % 5 == 0 or leveled:
            self.save()
        return stats

def take_lock(brain_dir):
    """OS file lock so two trainers can't overwrite the same brain. Freed automatically if the process dies."""
    f = open(os.path.join(brain_dir, "training.lock"), "a+")
    try:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def check_brain(brain_dir):
    """If an update changed the sensors, move the old brain aside instead of crashing on it."""
    path = os.path.join(brain_dir, "policy.npz")
    try:
        with np.load(path) as d:
            ok = d["w0"].shape[0] == OBS_DIM
    except FileNotFoundError:
        return True
    except Exception:
        ok = False
    if not ok:
        old = f"{brain_dir}-old-{int(time.time())}"
        os.replace(brain_dir, old)
        os.makedirs(os.path.join(brain_dir, "checkpoints"), exist_ok=True)
    return ok


def reset_brain(brain_dir):
    for name in ("state.npz", "progress.json", "policy.npz"):
        try:
            os.remove(os.path.join(brain_dir, name))
        except OSError:
            pass
    for f in glob.glob(os.path.join(brain_dir, "checkpoints", "*.npz")):
        try:
            os.remove(f)
        except OSError:
            pass


# ---------------------------------------------------------------- app background process
def stop_background(proc, cmd_q, out_q, timeout=20):
    """Ask the trainer to stop and keep reading its messages until it has, so it can flush them and exit."""
    cmd_q.put("stop")
    msgs, deadline = [], time.time() + timeout
    while proc.is_alive() and time.time() < deadline:
        try:
            msgs.append(out_q.get(timeout=0.5))
        except Exception:
            pass
        if msgs and msgs[-1].get("type") == "stopped":
            break
    proc.join(timeout=5)
    if proc.is_alive():
        proc.terminate()
    return msgs


def background(brain_dir, cmd_q, out_q, n_workers):
    """Runs in its own process while the app shows live progress."""
    msgs = []
    tr = Trainer(brain_dir, n_workers=n_workers, log=msgs.append)
    try:
        tr.start_workers()
    except RuntimeError as e:
        out_q.put({"type": "error", "msg": str(e)})
        return
    out_q.put({"type": "started", "workers": max(tr.n_workers, 1), "meta": tr.meta()})
    try:
        while True:
            try:
                cmd = cmd_q.get_nowait()
            except Exception:
                cmd = None
            if cmd == "stop":
                break
            tr.iterate()
            out_q.put({"type": "update", "meta": tr.meta(), "sps": tr.sps,
                       "weights": tr.agent.actor_weights(), "log": msgs[:]})
            msgs.clear()
    finally:
        tr.save()
        tr.stop_workers()
        out_q.put({"type": "stopped", "meta": tr.meta()})
