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
import sys
import time

import numpy as np

from .levels import LEVEL_NAMES, make_level, respawn, set_engine_failures, set_random_spawn, set_surprises
from .ppo import DEFAULT_HIDDEN, GAMMA, Agent, can_grow, gae, grow_mlp
from . import mlxlearn
from .backend import get_xp, gpu_status, gpu_works, save_json, save_npz, to_host
from .batch import LANDED, RESULT_NAMES, TIMEOUT, BatchSim
from .es import CLEAN, ES
from .sac import SAC
from . import levels, sim
from .sim import ACT_DIM, NEW_INPUTS, OBS_DIM, Level, RouteMap

TOP_LEVEL = max(LEVEL_NAMES)
PASS_RATE = {1: 0.7, 2: 0.7, 3: 0.7, 4: 0.7, 5: 0.6, 6: 0.6, 7: 0.6, 8: 0.6, 9: 0.6, 10: 0.6, 11: 0.6, 12: 0.5, 13: 0.5, 14: 0.5}
PASS_WINDOW = 150
ROLLOUT_STEPS = 128       # steps each rocket flies between learning rounds
LOCAL_ENVS = 64           # rockets when training in a single process
BATCH_TARGET = 8192       # steps per learning round, whatever the number of processes (bigger rounds learn slower)
GPU_ENVS = 512            # NVIDIA GPU mode: many rockets at once (more made PPO learn less per step, see README)...
GPU_ROLLOUT_STEPS = 32    # ...in bursts long enough to see landings coming; a learning round stays ~16k steps
GPU_UPDATE = dict(epochs=5, minibatch=2048, target_kl=0.01)   # self-adjusting learning rate
METHODS = {"ppo": "PPO", "es": "Evolution", "sac": "SAC"}
# ES: rockets per generation (in mirrored pairs). SAC: rockets, steps each between learning, learning
# steps per round, samples per learning step and replay memory size.
ES_ENVS = {"cpu": 256, "gpu": 4096}
ES_FLOATS = 150_000_000   # ES keeps a nudged brain copy per rocket; fewer rockets for big brains so it fits in memory
# One learning step per 4 steps flown, each reusing remembered steps 64-128 times. Fewer learning steps per step
# flown taught it to hover (CPU test), and 2,048 rockets with 256 big steps per round barely landed in 3M steps.
SAC_SETUP = {"cpu": dict(envs=16, steps=32, updates=128, batch=256, memory=300_000),
             "gpu": dict(envs=128, steps=16, updates=512, batch=512, memory=1_000_000)}
POOL_SIZE = 64            # ready-made layouts kept per level, each with its route map built
POOL_REFRESH = 0.1        # chance a new rocket gets a brand-new layout instead of a pooled one
CKPT_EVERY = 100_000
EXAM_ROCKETS = 128        # the guard's test flight: this many rockets, one flight each, on the same layouts every time
WORSE = 0.25              # an exam score this far below the last good brain's means the brain got damaged
SLIP = 0.1                # within this of the last good score, the brain becomes the new last good one
GIVE_UP = 3               # after this many put-backs in a row the last good score was likely a fluke: keep the new brain
MLX_TRIAL_CPU_ROUND = 2   # on a Mac, learning round 2 runs on the CPU and round 3 on the GPU, to compare speeds
FOCUS_SHARE = 0.8         # drilling one level: the rest of the flights keep the other levels from being forgotten
WEAK_FLOOR = 0.05         # a mastered level still gets a little practice
focus_level = 0           # Training Replay's "Train on this level"; 0 = normal training
sandbox = None            # the Sandbox tab's scenario to drill (a Level), flown as level 0


# ---------------------------------------------------------------- rollouts
class EnvSet:
    """A batch of rockets in random levels, all stepped at once (see batch.py)."""

    def __init__(self, n, seed, xp=np):
        self.rng = np.random.default_rng(seed)
        self.max_level = 1
        self.xp = xp
        self.sim = BatchSim(n, xp)
        self.levels = [0] * n
        self.rates = {}                              # level -> recent landing rate, set by the trainer
        self.pool = collections.defaultdict(list)    # level -> [(layout, route map)]
        self.reset_many(range(n))

    def pick(self):
        if focus_level and self.rng.random() < FOCUS_SHARE:
            return focus_level
        if sandbox and self.rng.random() < FOCUS_SHARE:
            return 0
        # half the flights practise the newest level; the rest go to unlocked levels, more to the ones it fails most
        if self.max_level < TOP_LEVEL and self.rng.random() < 0.5:
            return self.max_level
        w = np.array([1.0 - self.rates.get(n, 0.0) + WEAK_FLOOR for n in range(1, self.max_level + 1)])
        return int(self.rng.choice(self.max_level, p=w / w.sum())) + 1

    def reset_many(self, idxs):
        """New episodes. Layouts come from a pool so their route maps (the slow part) get reused;
        each reuse gets a fresh start position, and the pool slowly refreshes so variety keeps growing."""
        lvs, routes = [], []
        for i in idxs:
            lv, route, n = self.choose()
            lvs.append(lv)
            routes.append(route)
            self.levels[i] = n
        self.sim.set_levels(list(idxs), lvs, routes)

    def choose(self):
        n = self.pick()
        pool = self.pool[n]
        if n == 0:                 # the Sandbox scenario: one layout, flown from the start spot it was given
            if not pool:
                pool.append((sandbox, RouteMap()))
            lv = copy.deepcopy(pool[0][0])
            spot = lv.spawn, lv.spawn_v, lv.spawn_angle
            respawn(lv, n, self.rng)   # engine failures and, if Settings ask, random start spots
            if not levels.RANDOM_SPAWN:
                lv.spawn, lv.spawn_v, lv.spawn_angle = spot
            return lv, pool[0][1], 0
        if len(pool) < POOL_SIZE or self.rng.random() < POOL_REFRESH:
            entry = (make_level(n, self.rng), RouteMap())
            if len(pool) < POOL_SIZE:
                pool.append(entry)
            else:
                pool[int(self.rng.integers(len(pool)))] = entry
        else:
            entry = pool[int(self.rng.integers(len(pool)))]
        layout, route = entry
        return respawn(copy.deepcopy(layout), n, self.rng), route, n

    def rollout(self, agent, n_steps):
        E, xp = self.sim.n, self.xp
        z = lambda *shape: xp.zeros((n_steps, E) + shape, dtype=np.float32)
        obs_buf, next_buf, act_buf = z(OBS_DIM), z(OBS_DIM), z(ACT_DIM)
        logp_buf, val_buf, rew_buf, done_buf = z(), z(), z(), z()
        episodes = []
        obs = self.sim.observe()
        for t in range(n_steps):
            a, logp, v = agent.act(obs, self.rng)
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, a, logp, v
            rew, res = self.sim.step(a)
            obs = self.sim.observe()
            res_h = to_host(res)
            ended = np.nonzero(res_h)[0]
            if len(ended):
                timeout = res == TIMEOUT          # out of time isn't the end of the world: count what would come next
                if (res_h == TIMEOUT).any():
                    rew[timeout] += GAMMA * agent.value(obs[timeout])
                for i in ended:
                    episodes.append((self.levels[i], RESULT_NAMES[int(res_h[i])]))
                self.reset_many(ended)
                done_buf[t, xp.asarray(ended)] = 1.0
                obs = self.sim.observe()
            rew_buf[t] = rew
            next_buf[t] = obs          # for the smoothness penalty; ignored where an episode ended
        last_v = agent.value(obs)
        adv, ret = gae(rew_buf, val_buf, done_buf, last_v)
        flat = lambda x: x.reshape(n_steps * E, *x.shape[2:])
        return {"obs": flat(obs_buf), "act": flat(act_buf), "logp": flat(logp_buf),
                "adv": flat(adv), "ret": flat(ret), "obs_next": flat(next_buf),
                "has_next": flat(1.0 - done_buf)}, episodes


def apply_options(options):
    """Settings that change the flights themselves; every training process applies them for itself."""
    options = options or {}
    sim.set_map_size(options.get("map_size", 1.0))
    if options.get("max_steps"):
        sim.set_max_steps(options["max_steps"])
    set_random_spawn(options.get("random_spawn", False))
    set_engine_failures(options.get("engine_failures", False))
    set_surprises(options.get("surprises", False))
    global focus_level, sandbox
    focus_level = int(options.get("focus_level", 0))
    sandbox = Level(**options["sandbox"]) if options.get("sandbox") else None


def _worker(conn, n_envs, seed, hidden=DEFAULT_HIDDEN, options=None):
    apply_options(options)
    envs = EnvSet(n_envs, seed)
    agent = Agent(OBS_DIM, ACT_DIM, hidden, seed=seed)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        params, max_level, rates, n_steps = msg
        for p, q in zip(agent.all_params(), params):
            p[...] = q
        envs.max_level, envs.rates = max_level, rates
        conn.send(envs.rollout(agent, n_steps))


# ---------------------------------------------------------------- learner
class Trainer:
    def __init__(self, brain_dir, n_workers=None, envs_per_worker=None, seed=None, log=print, device="cpu",
                 mlx=True, method="ppo", options=None):
        self.brain = brain_dir
        self.options = options
        apply_options(options)
        os.makedirs(os.path.join(brain_dir, "checkpoints"), exist_ok=True)
        self.log = log
        if device == "gpu" and not gpu_status()[0]:
            log(f"GPU not available ({gpu_status()[1]}) - using the CPU instead.")
            device = "cpu"
        if device == "gpu":
            ok, why = gpu_works()
            if not ok:
                log(f"GPU found but couldn't run GPU code ({why}) - using the CPU instead.")
                device = "cpu"
        self.device = device
        self.xp = get_xp(device)
        self.method = method if method in METHODS else "ppo"
        if device == "gpu" or self.method != "ppo":
            n_workers = 1          # one process drives the GPU; ES and SAC fly one big batch in one process
        if n_workers is None:
            n_workers = max(1, min((os.cpu_count() or 2) - 1, 32))
        self.n_workers = n_workers
        # split one fixed-size learning round across the processes instead of growing it with them
        self.envs_per_worker = envs_per_worker or max(2, -(-BATCH_TARGET // (n_workers * ROLLOUT_STEPS)))
        self.seed = seed if seed is not None else int(time.time()) % 100000
        check_brain(brain_dir)
        self.agent = Agent(OBS_DIM, ACT_DIM, brain_shape(brain_dir), seed=self.seed, xp=self.xp)
        self.update_kw = dict(GPU_UPDATE) if device == "gpu" else {}
        self.progress = {"timesteps": 0, "episodes": 0, "landings": 0, "level": 1,
                         "updates": 0, "hist": {}, "next_ckpt": 0}
        self.lock = None
        self.load()
        self.es = self.sac = None
        rng = np.random.default_rng(self.seed)
        if self.method == "es":
            self.es = ES(self.agent, rng)
        elif self.method == "sac":
            setup = SAC_SETUP[device]
            self.sac = SAC(self.agent, rng, setup["memory"], setup["batch"], setup["updates"], seed=self.seed)
            why = self.sac.load(self.sac_path(), self.progress["timesteps"]) if os.path.exists(self.sac_path()) else ""
            if why:
                log(f"SAC's saved critics couldn't be used ({why}), so they start fresh. The brain itself is kept.")
            if self.sac.hold and self.progress["timesteps"]:
                log("SAC is taking over this brain: its critics learn first, then it keeps the brain close to how it"
                    " flies now while it takes over.")
        self.learner = None       # on an Apple Silicon Mac the learning maths runs on its GPU with MLX
        if device == "cpu" and mlx and self.method == "ppo":
            ok, why = mlxlearn.available()
            if ok:
                self.learner = mlxlearn.MlxLearner(self.agent)
            elif sys.platform == "darwin":
                log(f"Apple GPU not usable for learning ({why}) - learning on the CPU.")
        self.learn_times = []     # first rounds: try MLX and the CPU, then keep whichever learns faster
        # thousands of rockets finish 150 flights a level in a blink, so the rate would only show the latest
        # handful and jump about; let the window cover at least one round of every rocket
        self.window = max(PASS_WINDOW, self.rockets() // (CLEAN if self.method == "es" else 1))
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=self.window))
        for k, v in self.progress["hist"].items():
            if k != "0":           # an old Sandbox scenario's results say nothing about the next one
                self.hist[int(k)].extend(v)
        self.workers = []
        self.local_envs = None
        self.sps = 0.0
        self.good = None          # (weights, exam score, level) of the last brain that passed the guard's exam
        self.put_backs = 0        # put-backs in a row since the last good brain was set

    # ---- persistence
    def load(self):
        st = os.path.join(self.brain, "state.npz")
        pj = os.path.join(self.brain, "progress.json")
        if os.path.exists(st) and os.path.exists(pj):
            with np.load(st) as d:
                self.agent.load_state(d)
            with open(pj) as f:
                self.progress.update(json.load(f))

    def sac_path(self):
        return os.path.join(self.brain, "sac.npz")

    def save(self):
        if self.sac:
            self.sac.save(self.sac_path(), self.progress["timesteps"])
        self.progress["hist"] = {str(k): [bool(x) for x in v] for k, v in self.hist.items()}
        save_npz(os.path.join(self.brain, "state.npz"), self.agent.state())
        save_json(os.path.join(self.brain, "progress.json"), self.progress)
        save_shape(self.brain, self.agent.hidden)
        self.agent.export_policy(os.path.join(self.brain, "policy.npz"), self.meta(), critic=self.method == "ppo")

    def meta(self):
        p = self.progress
        return {"obs_dim": OBS_DIM, "hidden": list(self.agent.hidden), "timesteps": p["timesteps"], "episodes": p["episodes"], "landings": p["landings"],
                "level": p["level"], "updates": p["updates"], "rates": self.rates()}

    def rates(self):
        return {str(k): round(float(np.mean(v)), 3) for k, v in sorted(self.hist.items()) if len(v)}

    def steer(self, envs):
        """Tell a batch of rockets which levels are unlocked and how well each is going."""
        envs.max_level = self.progress["level"]
        envs.rates = {int(k): v for k, v in self.rates().items()}

    def rockets(self):
        """How many rockets fly at once."""
        if self.method == "es":
            size = sum(p.size for p in self.agent.actor.params)
            n = min(ES_ENVS[self.device], max(64, ES_FLOATS // size))
            return n - n % 2
        if self.method == "sac":
            return SAC_SETUP[self.device]["envs"]
        if self.device == "gpu":
            return GPU_ENVS
        return LOCAL_ENVS if self.n_workers <= 1 else self.n_workers * self.envs_per_worker

    # ---- workers
    def start_workers(self):
        self.lock = take_lock(self.brain)
        if self.lock is None:
            raise RuntimeError("This brain is already being trained by another window or train.py.")
        if self.method != "ppo" or self.device == "gpu" or self.n_workers <= 1:
            self.local_envs = EnvSet(self.rockets(), self.seed, self.xp)
            return
        ctx = mp.get_context("spawn")
        for i in range(self.n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, self.envs_per_worker, self.seed * 100 + i, self.agent.hidden,
                                                    self.options),
                            daemon=True)
            p.start()
            self.workers.append((p, a))

    def stop_workers(self):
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
        if not self.workers:
            self.steer(self.local_envs)
            steps = GPU_ROLLOUT_STEPS if self.device == "gpu" else ROLLOUT_STEPS
            batch, eps = self.local_envs.rollout(self.agent, steps)
            return batch, eps
        params = [p.copy() for p in self.agent.all_params()]
        for _, conn in self.workers:
            conn.send((params, self.progress["level"], {int(k): v for k, v in self.rates().items()}, ROLLOUT_STEPS))
        parts, eps = [], []
        for _, conn in self.workers:
            b, e = conn.recv()
            parts.append(b)
            eps += e
        batch = {k: np.concatenate([b[k] for b in parts]) for k in parts[0]}
        return batch, eps

    # ---- one round: fly, learn, maybe level up
    def iterate(self):
        if self.good is None:      # remember the brain as it came in, before this method touches it
            self.guard()
        t0 = time.time()
        p = self.progress
        if self.method == "ppo":
            batch, episodes = self.collect()
            stats = self.learn_ppo(batch)
            n = len(batch["obs"])
        else:
            self.steer(self.local_envs)
            if self.es:
                n, episodes, stats = self.es.train(self.local_envs)
            else:
                n, episodes, stats = self.sac.train(self.local_envs, SAC_SETUP[self.device]["steps"])
        for level, result in episodes:
            ok = result == "landed"
            self.hist[level].append(ok)
            p["episodes"] += 1
            p["landings"] += ok
        p["timesteps"] += n
        p["updates"] += 1
        self.sps = n / max(time.time() - t0, 1e-6)
        h = self.hist[p["level"]]
        leveled = False
        if p["level"] < TOP_LEVEL and len(h) >= self.window and np.mean(h) >= PASS_RATE[p["level"]]:
            p["level"] += 1
            leveled = True
            self.log(f"Level up: {p['level']} {LEVEL_NAMES[p['level']]} at {p['timesteps']:,} steps")
        if p["timesteps"] >= p["next_ckpt"]:
            p["next_ckpt"] = p["timesteps"] + CKPT_EVERY
            self.agent.export_policy(os.path.join(self.brain, "checkpoints",
                                                  f"ckpt_{p['timesteps']:010d}.npz"), self.meta())
        if p["updates"] % 5 == 0 or leveled:
            self.guard()
            self.save()
        return stats

    # ---- the guard: no learning method gets to wreck a brain that flies
    def exam(self):
        """Landing rate of the brain itself (no exploring noise) on fixed layouts of the unlocked levels."""
        envs = EnvSet(EXAM_ROCKETS, 12345, self.xp)
        envs.max_level = self.progress["level"]
        envs.reset_many(range(EXAM_ROCKETS))
        sim, alive, landed = envs.sim, np.ones(EXAM_ROCKETS, bool), 0
        while alive.any():
            mu, _ = self.agent.actor.forward(sim.observe())
            _, res = sim.step(self.xp.clip(mu, -1, 1))
            res = to_host(res)
            ended = alive & (res != 0)
            landed += int((res[ended] == LANDED).sum())
            alive &= ~ended
            done = np.nonzero(res)[0]
            if len(done):          # finished rockets fly on out of the count, since the batch steps them all
                envs.reset_many(done)
        return landed / EXAM_ROCKETS

    def guard_params(self):
        return self.agent.all_params() + ([self.sac.log_std] if self.sac else [])

    def guard(self):
        """Put back the last good brain if this one flies much worse on the exam; else maybe make it the last good one.
        Switching to a method whose fresh parts (SAC's critics) don't know the brain yet could wreck it."""
        score, level, good = self.exam(), self.progress["level"], self.good
        if good and level == good[2] and score < good[1] - WORSE and self.put_backs >= GIVE_UP:
            # a lucky test flight can make one brain look far better than anything PPO makes after it,
            # which would freeze training on it; after a few put-backs in a row, trust the new brain instead
            self.log(f"The last good brain's {good[1]:.0%} looks like a lucky test flight (put back {self.put_backs}"
                     f" times in a row), so training carries on from the new brain ({score:.0%}).")
            self.good, self.put_backs = ([p.copy() for p in self.guard_params()], score, level), 0
        elif good and level == good[2] and score < good[1] - WORSE:
            self.put_backs += 1
            for p, q in zip(self.guard_params(), good[0]):
                p[...] = q
            if self.sac:
                self.sac.take_over()
            self.log(f"{METHODS[self.method]} was making the brain worse ({score:.0%} landed on the test flight, down"
                     f" from {good[1]:.0%}), so the last good brain was put back.")
        elif not good or level != good[2] or score >= good[1] - SLIP:
            self.good, self.put_backs = ([p.copy() for p in self.guard_params()], score, level), 0

    def learn_ppo(self, batch):
        p = self.progress
        # learning rate eases from 3e-4 to 1e-4 over the first 30M steps, then stays put
        if not self.update_kw.get("target_kl"):
            self.agent.opt.lr = 3e-4 - 2e-4 * min(1.0, p["timesteps"] / 30e6)
        # smooth-control training starts once landing is learned (level 2), easing in over 2M steps
        if p["level"] >= 2:
            p.setdefault("caps_from", p["timesteps"])
            self.agent.caps_scale = min(1.0, (p["timesteps"] - p["caps_from"]) / 2e6)
        else:
            self.agent.caps_scale = 0.0
        t_learn = time.time()
        trial = len(self.learn_times)
        use_mlx = self.learner is not None and trial != MLX_TRIAL_CPU_ROUND
        stats = None
        if use_mlx:
            try:
                stats = self.learner.update(batch, **self.update_kw)
            except Exception as e:      # the weights only change once a round succeeds, so carry on without it
                self.log(f"Apple GPU learning failed ({type(e).__name__}: {e}) - learning on the CPU instead.")
                self.learner = None
        if stats is None:
            stats = self.agent.update(batch, **self.update_kw)
        if self.learner is not None and trial <= MLX_TRIAL_CPU_ROUND + 1:
            self.learn_times.append(time.time() - t_learn)
            if trial == MLX_TRIAL_CPU_ROUND + 1:
                cpu, gpu = self.learn_times[MLX_TRIAL_CPU_ROUND], self.learn_times[-1]
                if cpu <= gpu:
                    self.learner = None
                    self.log(f"The CPU learns faster than the Apple GPU here ({cpu:.2f} s vs {gpu:.2f} s a round),"
                             " so learning stays on the CPU.")
                else:
                    self.log(f"Learning on the Apple GPU: {gpu:.2f} s a round instead of {cpu:.2f} s on the CPU.")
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
            ok = OBS_DIM - NEW_INPUTS <= d["w0"].shape[0] <= OBS_DIM
    except FileNotFoundError:
        return True
    except Exception:
        ok = False
    if not ok:
        old = f"{brain_dir}-old-{int(time.time())}"
        os.replace(brain_dir, old)
        os.makedirs(os.path.join(brain_dir, "checkpoints"), exist_ok=True)
    else:
        add_inputs(brain_dir)
        add_side_thrusters(brain_dir)
    return ok


def add_inputs(brain_dir):
    """Brains from before 0.8.8 or 0.9 lack some of the last NEW_INPUTS inputs. Give them zero weights so they fly exactly
    as before and learn to use them from there (the brain, its learning state and its checkpoints)."""
    path = os.path.join(brain_dir, "policy.npz")
    with np.load(path) as d:
        pol = dict(d)
    if pol["w0"].shape[0] == OBS_DIM:
        return False
    pad_rows = lambda a: np.concatenate([a, np.zeros((OBS_DIM - a.shape[0],) + a.shape[1:], a.dtype)])
    pol["w0"] = pad_rows(pol["w0"])
    state = os.path.join(brain_dir, "state.npz")
    if os.path.exists(state):
        with np.load(state) as d:
            st = dict(d)
        critic = 2 * int(pol["n_layers"])          # first critic weight comes right after the actor's
        for key in ("p", "m", "v"):
            for i in (0, critic):
                st[f"{key}{i}"] = pad_rows(st[f"{key}{i}"])
        np.savez(state, **st)
    for ck in glob.glob(os.path.join(brain_dir, "checkpoints", "*.npz")):
        with np.load(ck) as d:
            c = dict(d)
        if c["w0"].shape[0] < OBS_DIM:
            c["w0"] = pad_rows(c["w0"])
            np.savez_compressed(ck, **c)
    np.savez_compressed(path, **pol)
    return True


def add_side_thrusters(brain_dir):
    """Brains from before the side thrusters have 2 outputs. Give them a third that starts switched off
    (zero weights), so they fly exactly as before and learn to use it from there."""
    path = os.path.join(brain_dir, "policy.npz")
    with np.load(path) as d:
        pol = dict(d)
    last = int(pol["n_layers"]) - 1
    if pol[f"w{last}"].shape[1] >= ACT_DIM:
        return False
    pad_cols = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (ACT_DIM - a.shape[-1],), a.dtype)], axis=-1)
    pol[f"w{last}"], pol[f"b{last}"] = pad_cols(pol[f"w{last}"]), pad_cols(pol[f"b{last}"])
    state = os.path.join(brain_dir, "state.npz")
    if os.path.exists(state):
        with np.load(state) as d:
            st = dict(d)
        n_actor = 2 * (last + 1)
        log_std = 4 * (last + 1)          # actor, critic, then log_std (see Agent.all_params)
        for key in ("p", "m", "v"):
            st[f"{key}{n_actor - 2}"] = pad_cols(st[f"{key}{n_actor - 2}"])
            st[f"{key}{n_actor - 1}"] = pad_cols(st[f"{key}{n_actor - 1}"])
            st[f"{key}{log_std}"] = pad_cols(st[f"{key}{log_std}"])
        st[f"p{log_std}"][ACT_DIM - 1:] = -0.5          # same starting noise PPO gives a new output
        np.savez(state, **st)
    np.savez_compressed(path, **pol)
    return True


def brain_shape(brain_dir):
    """Hidden layer sizes of this brain (chosen in the Brain tab)."""
    try:
        with open(os.path.join(brain_dir, "shape.json")) as f:
            hidden = tuple(int(n) for n in json.load(f)["hidden"])
        if 1 <= len(hidden) <= 4 and all(8 <= n <= 1024 for n in hidden):
            return hidden
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return DEFAULT_HIDDEN


def save_shape(brain_dir, hidden):
    with open(os.path.join(brain_dir, "shape.json"), "w") as f:
        json.dump({"hidden": list(hidden)}, f)


def resize_brain(brain_dir, hidden):
    """Change the brain's hidden layers. Growing keeps what it has learned (see ppo.grow_mlp);
    shrinking starts a fresh brain. Returns "same", "grown" or "reset". Training must be stopped."""
    hidden, old = tuple(hidden), brain_shape(brain_dir)
    if hidden == old:
        return "same"
    state = os.path.join(brain_dir, "state.npz")
    if not (os.path.exists(state) and can_grow(old, hidden)):
        reset_brain(brain_dir)
        save_shape(brain_dir, hidden)
        return "reset"
    with np.load(state) as d:
        params = [d[f"p{i}"] for i in range(4 * (len(old) + 1) + 1)]
    n = 2 * (len(old) + 1)
    rng = np.random.default_rng()
    agent = Agent(OBS_DIM, ACT_DIM, hidden)
    new = grow_mlp(params[:n], old, hidden, rng) + grow_mlp(params[n:2 * n], old, hidden, rng) + [params[-1]]
    for p, q in zip(agent.all_params(), new):
        p[...] = q
    st = agent.state()          # fresh optimiser memory: the old one doesn't fit the new shapes
    np.savez(state, **st)
    save_shape(brain_dir, hidden)
    tr = Trainer(brain_dir, n_workers=1, log=lambda *_: None)
    tr.save()                   # re-export policy.npz so Watch and the Brain tab use the new shape
    return "grown"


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


def background(brain_dir, cmd_q, out_q, n_workers, device="cpu", method="ppo", options=None):
    """Runs in its own process while the app shows live progress."""
    msgs = []
    tr = Trainer(brain_dir, n_workers=n_workers, log=msgs.append, device=device, method=method, options=options)
    try:
        tr.start_workers()
    except RuntimeError as e:
        out_q.put({"type": "error", "msg": str(e)})
        return
    out_q.put({"type": "started", "workers": max(tr.n_workers, 1), "device": tr.device, "mlx": bool(tr.learner),
               "method": tr.method,
               "meta": tr.meta(),
               "log": msgs[:]})
    msgs.clear()
    error = None
    try:
        while True:
            try:
                cmd = cmd_q.get_nowait()
            except Exception:
                cmd = None
            if cmd == "stop":
                break
            tr.iterate()
            out_q.put({"type": "update", "meta": tr.meta(), "sps": tr.sps, "mlx": bool(tr.learner),
                       "weights": tr.agent.actor_weights(), "log": msgs[:],
                       "critic": tr.agent.critic_weights() if tr.method == "ppo" else None})
            msgs.clear()
    except Exception as e:      # tell the app why, not just that it stopped; the traceback still goes to error.log
        error = f"Stopped by an error: {type(e).__name__}: {e}. Details are in the error log (Settings)."
        raise
    finally:
        if error is None:
            tr.guard()
        tr.save()
        tr.stop_workers()
        out_q.put({"type": "stopped", "meta": tr.meta()})
        if error:
            out_q.put({"type": "error", "msg": error})
