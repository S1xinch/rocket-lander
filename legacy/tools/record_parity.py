"""Record what the Python simulator does, so the Rust port can prove it does the same.

    python tools/record_parity.py [out_dir] [--flights N]

Run from anywhere: python legacy/tools/record_parity.py. Writes into rust/fixtures/ (not committed; CI regenerates it):
  flights.json + steps.bin   every step of a few hundred flights (state, sensors, action, reward)
  summary.json               how thousands more flights end (closed-loop, actions from parity_action)
  routes.json + routes.bin   route-map distance and arrow grids
  level_stats.json           what the level generators produce on average, per level and setup
  learn.npz                  PPO maths on fixed weights and batches: forward, gradients, Adam, GAE
  brains/                    brain folders written by Python: a trained one, and an old one before and after upgrading
Actions come from parity_action, a formula the Rust tests compute the same way, so only levels need storing.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rocketlander import levels, sim  # noqa: E402
from rocketlander.levels import LEVEL_NAMES, make_level, respawn  # noqa: E402
from rocketlander.sim import Level, Rocket, RouteMap  # noqa: E402

M64 = (1 << 64) - 1
RESULTS = {None: 0, "landed": 1, "crashed": 2, "timeout": 3}
STATE = ("x", "y", "vx", "vy", "a", "w", "throttle", "gimbal", "rcs", "fuel_used", "phi", "route_d", "steps",
         "cp_left")
LEVEL_STATE = ("pad_x", "pad_vx", "pad_top", "pad_dy", "gravity", "wind")
# map size, flight limit, surprises, engine failures, random spawn
SETUPS = [(1.0, 500, False, False, False), (1.5, 500, False, False, True), (2.0, 300, True, True, False),
          (3.0, 500, True, False, False), (1.0, 750, False, True, True)]


def splitmix(z):
    z = (z + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def noise(flight, step, k):
    """Uniform in [-1, 1), the same in Python and Rust."""
    return (splitmix(flight * 1000003 + step * 7 + k) >> 11) * 2.0 ** -53 * 2.0 - 1.0


def clip(v, lo, hi):
    return min(max(v, lo), hi)


def parity_action(r, flight):
    """A rough lander: flight % 4 picks random (0), steady (1), noisy (2) or hover-until-timeout (3)."""
    mode, s = flight % 4, r.steps
    if mode == 0:
        return [noise(flight, s, 0), noise(flight, s, 1), noise(flight, s, 2)]
    lv = r.level
    dx = lv.pad_x - r.x
    dy = r.y - (lv.pad_top + lv.pad_dy + sim.LAND_HEIGHT)
    ax = (clip(dx * 0.5, -3.0, 3.0) - r.vx) * 1.0
    turn = clip(-0.1 * ax, -0.4, 0.4) - r.a
    vy_goal = 0.0 if mode == 3 and dy < 3.0 else -clip(0.5 * dy, 0.8, 6.0)
    thr = clip(((vy_goal - r.vy) * 1.5 + lv.gravity) / sim.MAX_THRUST / max(math.cos(r.a), 0.2), 0.0, 1.0)
    act = [thr * 2.0 - 1.0, clip(-3.0 * turn + 1.5 * r.w, -1.0, 1.0), clip(-2.0 * turn + r.w, -1.0, 1.0)]
    if mode == 2:
        act = [a + 0.6 * noise(flight, s, k) for k, a in enumerate(act)]
    return act


def setup(cfg):
    m, steps, surprises, failures, spawn = cfg
    sim.set_map_size(m)
    sim.set_max_steps(steps)
    levels.set_surprises(surprises)
    levels.set_engine_failures(failures)
    levels.set_random_spawn(spawn)


def level_dict(lv):
    return dataclasses.asdict(lv)


def edge_levels():
    """Hand-made flights from tests/test_batch.py that random levels rarely hit."""
    return [Level(pad_x=15.0, spawn=(5.0, 20.0)),
            Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5)),
            Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, pad_vx=0.4, spawn=(10.0, 3.3), spawn_v=(0.4, -0.5)),
            Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5), checkpoint=(10.0, 4.5)),
            Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5), checkpoint=(10.0, 25.0)),
            # exact halves: Python's round() sends the pad's 10.25 slot to 10.0, not 10.5
            Level(pad_x=10.25, pad_vx=0.6, obstacles=[(3.0, 12.0, 8.0, 13.0)], spawn=(9.0, 20.0)),
            Level(pad_x=10.25, pad_vx=0.6, spawn=(9.0, 20.0)),
            # two blocks exactly as far from the start: the nearest-block sensors must keep numpy's order
            Level(obstacles=[(12.0, 15.0, 14.0, 16.0), (6.0, 15.0, 8.0, 16.0)], spawn=(10.0, 20.0))]


def layouts(cfg_i, per_level):
    """Random levels for one setup, some respawned on the same layout (as training does)."""
    rng = np.random.default_rng(1000 + cfg_i)
    out = []
    for n in LEVEL_NAMES:
        for k in range(per_level):
            lv = make_level(n, rng)
            if k % 3 == 2:
                lv = respawn(copy.deepcopy(lv), n, rng)
            out.append(lv)
    return out


def flight_rows(lv, flight):
    r = Rocket(copy.deepcopy(lv))
    rows = []
    while not r.done:
        before = [float(getattr(r, k)) for k in STATE] + [float(getattr(r.level, k)) for k in LEVEL_STATE]
        obs = r.observe().astype(np.float64).tolist()
        act = parity_action(r, flight)
        reward = r.step(act)
        rows.append(before + obs + act + [reward, float(r.done), float(RESULTS[r.result])])
    final = [float(getattr(r, k)) for k in STATE] + [float(getattr(r.level, k)) for k in LEVEL_STATE]
    return rows, final


def record_flights(out):
    index, blob, flight = [], bytearray(), 0
    for ci, cfg in enumerate(SETUPS):
        setup(cfg)
        lvs = layouts(ci, 3) + (edge_levels() if ci == 0 else [])
        for lv in lvs:
            rows, final = flight_rows(lv, flight)
            index.append({"flight": flight, "setup": ci, "level": level_dict(lv), "steps": len(rows),
                          "offset": len(blob) // 8, "final": final})
            for row in rows:
                blob += struct.pack(f"<{len(row)}d", *row)
            flight += 1
    with open(os.path.join(out, "steps.bin"), "wb") as f:
        f.write(blob)
    return index


def record_summary(n_flights):
    out, flight = [], 100_000
    per = max(1, n_flights // (len(SETUPS) * len(LEVEL_NAMES)))
    for ci, cfg in enumerate(SETUPS):
        setup(cfg)
        for lv in layouts(ci + 50, per):
            r = Rocket(copy.deepcopy(lv))
            total = 0.0
            while not r.done:
                total += r.step(parity_action(r, flight))
            out.append({"flight": flight, "setup": ci, "level": level_dict(lv), "result": RESULTS[r.result],
                        "steps": r.steps, "reward": total, "x": r.x, "y": r.y})
            flight += 1
    return out


def record_routes(out):
    index, blob = [], bytearray()
    for ci, cfg in enumerate(SETUPS):
        setup(cfg)
        for lv in layouts(ci + 200, 1) + layouts(ci + 300, 1):
            for goal in ([None, lv.checkpoint] if lv.checkpoint else [None]):
                route = RouteMap()
                solids = np.vstack([np.array(lv.obstacles, dtype=float).reshape(-1, 4), [lv.pad_rect()]])
                route.build(lv, solids, goal)
                index.append({"setup": ci, "level": level_dict(lv), "goal": goal, "ny": route.ny, "nx": route.nx,
                              "offset": len(blob) // 4})
                blob += route.dist.astype("<f4").tobytes() + route.dir.astype("<f4").tobytes()
    with open(os.path.join(out, "routes.bin"), "wb") as f:
        f.write(blob)
    return index


STAT_FIELDS = ("pad_x", "pad_top", "pad_w", "pad_vx", "wind", "wind_amp", "gust", "gravity", "fuel", "bob_amp",
               "spawn_x", "spawn_y", "spawn_vx", "spawn_vy", "spawn_angle", "spawn_w", "n_blocks", "fail_for",
               "fail_at", "thrust", "leak", "switch_at", "switch_kind", "has_checkpoint")


def stat_values(lv):
    d = level_dict(lv)
    d.update(spawn_x=lv.spawn[0], spawn_y=lv.spawn[1], spawn_vx=lv.spawn_v[0], spawn_vy=lv.spawn_v[1],
             n_blocks=len(lv.obstacles), has_checkpoint=float(lv.checkpoint is not None))
    return [float(abs(d[k]) if k in ("pad_vx", "wind", "spawn_w") else d[k]) for k in STAT_FIELDS]


def record_level_stats(n):
    out = []
    for ci, cfg in enumerate(SETUPS):
        setup(cfg)
        rng = np.random.default_rng(5000 + ci)
        for lv_n in LEVEL_NAMES:
            v = np.array([stat_values(make_level(lv_n, rng)) for _ in range(n)])
            out.append({"setup": ci, "level": lv_n, "n": n, "mean": v.mean(0).tolist(), "std": v.std(0).tolist()})
    return {"fields": STAT_FIELDS, "rows": out}


def record_learning(out):
    """PPO maths with fixed inputs. numpy's random numbers can't be reproduced in Rust, so everything random
    (starting weights, minibatch order, noise) is saved as an input."""
    from rocketlander.ppo import Adam, Agent, gae
    rng = np.random.default_rng(7)
    agent = Agent(sim.OBS_DIM, sim.ACT_DIM, (32, 24), seed=3)
    agent.log_std[:] = [-0.4, -0.7, -0.5]
    B = 300
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
    d = {f"p{i}": p.copy() for i, p in enumerate(agent.all_params())}
    obs, obs_next, noise = f32(B, sim.OBS_DIM), f32(B, sim.OBS_DIM), 0.05 * f32(B, sim.OBS_DIM)
    act, adv, ret = f32(B, sim.ACT_DIM), f32(B), 3 * f32(B)
    has_next = (rng.random(B) > 0.1).astype(np.float32)
    mu, _ = agent.actor.forward(obs)
    old_logp = agent.log_prob(act, mu) + 0.3 * f32(B)        # some ratios outside the clip range
    d.update(obs=obs, obs_next=obs_next, noise=noise, act=act, adv=adv, ret=ret, has_next=has_next, old_logp=old_logp,
             mu=mu, value=agent.value(obs), logp=agent.log_prob(act, mu))
    grads, stats = agent.losses_and_grads(obs, act, old_logp, adv, ret, obs_next=obs_next, has_next=has_next,
                                          noise=noise, caps_scale=0.7)
    d.update({f"g{i}": g for i, g in enumerate(grads)})
    d["stats"] = np.array([stats[k] for k in ("pi_loss", "v_loss", "caps_time", "caps_space", "clip_frac", "approx_kl")])
    plain, _ = agent.losses_and_grads(obs, act, old_logp, adv, ret)
    d.update({f"plain{i}": g for i, g in enumerate(plain)})
    # two optimiser steps as Agent.update takes them: clip the whole gradient to norm 0.5, then Adam
    opt = Adam(agent.all_params(), 3e-4)
    for step in (1, 2):
        g = [x * (step * 0.7) for x in grads]
        norm = float(np.sqrt(sum((x ** 2).sum() for x in g)))
        if norm > 0.5:
            g = [x * (0.5 / norm) for x in g]
        opt.step(agent.all_params(), g)
        d.update({f"after{step}_{i}": p.copy() for i, p in enumerate(agent.all_params())})
    d["adv_norm"] = (adv - adv.mean()) / (adv.std() + 1e-8)
    T, N = 50, 7
    rew, val = f32(T, N), f32(T, N)
    dones = (rng.random((T, N)) < 0.1).astype(np.float32)
    last = f32(N)
    a, r = gae(rew, val, dones, last)
    d.update(gae_rew=rew, gae_val=val, gae_done=dones, gae_last=last, gae_adv=a, gae_ret=r)
    np.savez(os.path.join(out, "learn.npz"), **d)


def record_es_sac(out):
    """One ES update and one SAC learning step with fixed inputs (es_sac.npz)."""
    from rocketlander import es as es_mod
    from rocketlander.ppo import Agent
    from rocketlander.sac import SAC
    rng = np.random.default_rng(11)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
    d = {}
    # ES: the ranking and gradient lines of ES.train, applied to saved nudges and scores
    agent = Agent(sim.OBS_DIM, sim.ACT_DIM, (32, 24), seed=4)
    params, half, SIGMA, WD = agent.actor.params, 10, es_mod.SIGMA, es_mod.WEIGHT_DECAY
    eps = [f32(half, *p.shape) for p in params]
    r = (10 * f32(2 * half)).astype(np.float32)
    ranks = np.argsort(np.argsort(r)).astype(np.float32) / max(2 * half - 1, 1) - 0.5
    diff = ranks[:half] - ranks[half:2 * half]
    grads = [-(np.tensordot(diff, e, axes=1)) / (2 * half * SIGMA) + WD * p for e, p in zip(eps, params)]
    d.update({f"es_p{i}": p.copy() for i, p in enumerate(params)})
    d.update({f"es_eps{i}": e for i, e in enumerate(eps)})
    d.update({f"es_g{i}": g for i, g in enumerate(grads)})
    d["es_ret"] = r
    # SAC: SAC.learn itself, with its random draws replaced by saved ones
    agent = Agent(sim.OBS_DIM, sim.ACT_DIM, (32, 24), seed=5)
    sac = SAC(agent, np.random.default_rng(0), 64, 20, 1, seed=2)
    n = 50
    obs, act, nxt = f32(n, sim.OBS_DIM), np.clip(f32(n, sim.ACT_DIM), -1, 1), f32(n, sim.OBS_DIM)
    rew, done = f32(n), (rng.random(n) < 0.2).astype(np.float32)
    sac.remember(obs, act, rew, nxt, done)
    for q in sac.q_slow:                      # slow critics a little apart from the real ones
        for p in q.params:
            p += 0.05 * f32(*p.shape)
    for p in sac.anchor.params:               # the brain has moved since the hand-over
        p += 0.05 * f32(*p.shape)
    sac.actor.params[-1] += 1.5               # some outputs outside [-1, 1]
    sac.log_std[:] = [-0.8, -1.2, -0.3]
    sac.actor_wait, sac.hold = 0, 1234
    idx, noise_next, noise = rng.integers(0, n, 20), f32(20, sim.ACT_DIM), f32(20, sim.ACT_DIM)
    draws = iter([noise_next, noise])
    sac.rng = type("R", (), {"integers": lambda self, *a: idx})()
    sac.randn = lambda shape: next(draws)
    save = lambda tag: d.update(
        {f"sac_{tag}_actor{i}": p.copy() for i, p in enumerate(sac.actor.params)} |
        {f"sac_{tag}_q{k}_{i}": p.copy() for k, q in enumerate(sac.q + sac.q_slow) for i, p in enumerate(q.params)} |
        {f"sac_{tag}_log_std": sac.log_std.copy(), f"sac_{tag}_log_alpha": sac.log_alpha.copy()})
    save("before")
    d.update({f"sac_anchor{i}": p.copy() for i, p in enumerate(sac.anchor.params)})
    d.update(sac_obs=obs, sac_act=act, sac_nxt=nxt, sac_rew=rew, sac_done=done, sac_idx=idx.astype(np.int64),
             sac_noise_next=noise_next, sac_noise=noise)
    stats = sac.learn()
    save("after")
    d["sac_stats"] = np.array([stats["q_loss"], stats["q"], stats["alpha"], stats["entropy"]])
    np.savez(os.path.join(out, "es_sac.npz"), **d)


def record_brains(out):
    """A brain trained for two rounds by Python, and an old-format brain before and after Python upgrades it."""
    import shutil
    from rocketlander import trainer
    from rocketlander.ppo import Agent
    root = os.path.join(out, "brains")
    shutil.rmtree(root, ignore_errors=True)
    setup(SETUPS[0])
    tr = trainer.Trainer(os.path.join(root, "trained"), n_workers=1, seed=5, log=lambda *_: None, mlx=False)
    tr.start_workers()
    for _ in range(2):
        tr.iterate()
    tr.save()
    tr.lock.close()
    # a brain from before 0.8.8 (52 inputs) and the side thrusters (2 outputs), saved compressed as old versions did
    old = os.path.join(root, "old")
    os.makedirs(os.path.join(old, "checkpoints"))
    agent = Agent(sim.OBS_DIM - trainer.NEW_INPUTS, sim.ACT_DIM - 1, (16, 16), seed=9)
    agent.opt.t = 7
    for m in agent.opt.m + agent.opt.v:
        m[...] = np.random.default_rng(1).random(m.shape)
    np.savez(os.path.join(old, "state.npz"), **agent.state())
    agent.export_policy(os.path.join(old, "policy.npz"), {"timesteps": 1234})
    with np.load(os.path.join(old, "policy.npz")) as f:
        pol = dict(f)
    np.savez_compressed(os.path.join(old, "policy.npz"), **pol)
    np.savez_compressed(os.path.join(old, "checkpoints", "ckpt_0000100000.npz"), **pol)
    trainer.save_shape(old, (16, 16))
    shutil.copytree(old, os.path.join(root, "old_upgraded"))
    assert trainer.check_brain(os.path.join(root, "old_upgraded"))


CREATURE_CASES = [("Walker", "run", "earth", False), ("Crawler", "climb", "mars", False),
                  ("Worm", "obstacles", "earth", True), ("Hopper", "jump", "moon", False),
                  ("Bird", "fly", "earth", False), ("Bird", "swim", "heavy", True)]


def record_creatures(out):
    """Every tick of three creatures per case (state, brain inputs and muscle targets), so Rust can be checked
    one tick at a time from Python's state; plus a Python-saved evolution for Rust to carry on."""
    from rocketlander import creatures as cr
    d = {}
    for c, (name, task_key, world, shape) in enumerate(CREATURE_CASES):
        body, task = cr.PRESETS[name](), cr.TASKS[task_key]
        sizes = cr.layer_sizes(body, (12,))
        rng = np.random.default_rng(100 + c)
        g = cr.random_genomes(3, sizes, rng)
        if shape:
            g = np.concatenate([g, rng.normal(0, 1, (3, cr.n_shape(body, True))).astype(np.float32)], axis=1)
        w, layers = cr.make_world(body, task, g, sizes, gravity=cr.WORLDS[world][1])
        keys = ("p", "v", "act", "contact", "best_low", "best_rise", "sum_low", "air_dx")
        rec = {k: [] for k in keys + ("obs", "targets", "dead")}
        for _ in range(int(round(task.seconds / cr.TICK))):
            for k in keys:
                rec[k].append(np.array(getattr(w, k), np.float64))
            rec["dead"].append(w.dead.astype(np.float64))
            rec["obs"].append(w.observe())
            t = w.think(layers)
            rec["targets"].append(t)
            w.tick(t)
        for k in keys:
            rec[k].append(np.array(getattr(w, k), np.float64))
        rec["dead"].append(w.dead.astype(np.float64))
        for k, v in rec.items():
            d[f"c{c}_{k}"] = np.array(v)
        d[f"c{c}_genomes"] = g
        d[f"c{c}_rest0"] = np.array(w.rest0)
        d[f"c{c}_fitness"] = w.fitness()
    np.savez(os.path.join(out, "creatures.npz"), **d)
    # a short evolution saved by Python, with an evolving body
    folder = os.path.join(out, "creatures")
    os.makedirs(folder, exist_ok=True)
    e = cr.Evolution(cr.PRESETS["Hopper"](), cr.TASKS["jump"], pop=24, seed=4, world="moon", shape=True)
    e.step()
    e.step()
    e.save(os.path.join(folder, "evolution_jump_moon_body.npz"))
    e.body.save(os.path.join(folder, "body.json"))


def main():
    args = sys.argv[1:]
    n_flights = 3000
    if "--flights" in args:
        i = args.index("--flights")
        n_flights = int(args[i + 1])
        del args[i:i + 2]
    out = args[0] if args else os.path.join(os.path.dirname(__file__), "..", "..", "rust", "fixtures")
    os.makedirs(out, exist_ok=True)
    meta = {"state": STATE, "level_state": LEVEL_STATE, "setups": SETUPS, "obs_dim": sim.OBS_DIM}
    save = lambda name, data: json.dump(data, open(os.path.join(out, name), "w"))
    save("flights.json", {"meta": meta, "flights": record_flights(out)})
    save("routes.json", record_routes(out))
    save("summary.json", record_summary(n_flights))
    save("level_stats.json", record_level_stats(4000))
    record_learning(out)
    record_es_sac(out)
    record_brains(out)
    record_creatures(out)
    setup(SETUPS[0])
    print("fixtures written to", os.path.abspath(out))


if __name__ == "__main__":
    main()
