"""Checks the GPU simulator against the CPU one on your own card: same levels and controls must give
the same sensors, rewards and endings. Run with:  python train.py --gpu-check
"""
from __future__ import annotations

import copy

import numpy as np

from .backend import get_xp, gpu_status, to_host
from .batch import RESULT_NAMES, BatchSim
from .levels import LEVEL_NAMES, make_level
from .sim import G, MAX_THRUST, Level, Rocket


def run(log=lambda m: print(m, flush=True)):
    log("Looking for an NVIDIA GPU...")
    ok, msg = gpu_status()
    log(msg)
    if not ok:
        return False
    xp = get_xp("gpu")
    log("Setting up 34 rockets on the GPU (the first run compiles GPU code, which can take a minute or two)...")
    rng = np.random.default_rng(0)
    levels = [make_level(n, rng) for n in LEVEL_NAMES for _ in range(4)]
    n_random = len(levels)
    levels += [Level(pad_x=15.0, spawn=(5.0, 20.0)),
               Level(pad_x=10.0, pad_top=2.0, pad_w=4.0, spawn=(10.0, 3.3), spawn_v=(0.0, -0.5))]
    singles = [Rocket(copy.deepcopy(lv)) for lv in levels]
    sim = BatchSim(len(levels), xp)
    for i, lv in enumerate(levels):
        sim.set_level(i, copy.deepcopy(lv))
    done = np.zeros(len(levels), dtype=bool)
    worst_obs = worst_rew = 0.0
    mismatched_endings = 0
    endings = set()
    for step in range(600):
        if step % 100 == 0:
            log(f"  step {step} of up to 600...")
        gpu_obs = to_host(sim.observe())
        cpu_obs = np.stack([r.observe() for r in singles])
        worst_obs = max(worst_obs, float(np.abs(gpu_obs - cpu_obs)[~done].max(initial=0)))
        acts = rng.uniform(-1, 1, (len(levels), 3))
        acts[:, 0] = np.clip(acts[:, 0] + 0.6, -1, 1)
        acts[n_random] = [2 * G / MAX_THRUST - 1, 0.0, 0.0]
        acts[n_random + 1] = [-1.0, 0.0, 0.0]
        rew, res = sim.step(xp.asarray(acts))
        rew, res = to_host(rew), to_host(res)
        for i, r in enumerate(singles):
            if done[i]:
                continue
            ref = r.step(acts[i])
            worst_rew = max(worst_rew, abs(ref - float(rew[i])))
            if RESULT_NAMES.get(int(res[i])) != r.result:
                mismatched_endings += 1
            if r.done:
                done[i] = True
                endings.add(r.result)
                sim.set_level(i, copy.deepcopy(levels[i]))
        if done.all():
            break
    log(f"Biggest sensor difference: {worst_obs:.2e}   biggest reward difference: {worst_rew:.2e}")
    log(f"Endings seen: {sorted(endings)}   mismatched endings: {mismatched_endings}")
    passed = worst_obs < 1e-4 and worst_rew < 1e-4 and mismatched_endings == 0 and "landed" in endings
    log("GPU simulator matches the CPU one." if passed else "GPU simulator DOES NOT match the CPU one - please send me this output.")
    return check_creatures(xp, log) and passed


def check_creatures(xp, log):
    """Same creatures, same brains, every task: the GPU scores must match the CPU ones."""
    from .creatures import PRESETS, TASKS, evaluate, layer_sizes, random_genomes
    log("Checking creatures on the GPU...")
    worst = 0.0
    for name in ("Walker", "Crawler"):
        body = PRESETS[name]()
        sizes = layer_sizes(body)
        g = random_genomes(8, sizes, np.random.default_rng(5))
        for key, task in TASKS.items():
            worst = max(worst, float(np.abs(evaluate(body, task, g, sizes, xp) - evaluate(body, task, g, sizes)).max()))
    ok = worst < 1e-3
    log(f"Biggest creature score difference: {worst:.2e}. " + ("Creatures match." if ok else "Creatures DO NOT match."))
    return ok
