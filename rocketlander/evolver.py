"""Runs creature evolution in its own process, so the app stays smooth while generations run."""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

from . import settings
from .creatures import HIDDEN, PRESETS, TASKS, WORLDS, Body, Evolution


def folder():
    d = os.path.join(settings.app_dir(), "creatures")
    os.makedirs(d, exist_ok=True)
    return d


def body_path(d):
    return os.path.join(d, "body.json")


def evo_path(d, task_key, world="earth", shape=False):
    """One file per task, world and body setting. Earth with a fixed body keeps the pre-v0.8 name."""
    extra = ("" if world == "earth" else f"_{world}") + ("_body" if shape else "")
    return os.path.join(d, f"evolution_{task_key}{extra}.npz")


def load_body(d):
    try:
        return Body.load(body_path(d))
    except (OSError, ValueError, KeyError):
        return PRESETS["Walker"]()


def load_evolution(d, body, task_key, pop, fresh_ok=True, hidden=HIDDEN, world="earth", shape=False):
    try:
        return Evolution.load(evo_path(d, task_key, world, shape), body, TASKS[task_key], pop, hidden, world, shape)
    except (OSError, ValueError, KeyError):
        if not fresh_ok:
            return None
        return Evolution(body, TASKS[task_key], pop, hidden, world=world, shape=shape)


def has_progress(d):
    return bool(glob.glob(os.path.join(d, "evolution_*.npz")))


def wipe(d, task_key=None, world="earth", shape=False):
    """Delete one task's progress (in one world and body setting), or every task's if task_key is None."""
    files = [evo_path(d, task_key, world, shape)] if task_key else glob.glob(os.path.join(d, "evolution_*.npz"))
    for f in files:
        if os.path.exists(f):
            os.remove(f)


def snapshot(evo):
    """What the app needs to show progress and replay the latest generation."""
    return {"gen": evo.gen, "history": list(evo.history), "top": evo.top, "top_fit": evo.top_fit,
            "best_ever": float(evo.best_fit), "best_genome": evo.best_genome, "pop": evo.pop}


# ---------------------------------------------------------------- gallery
def gallery_dir(d):
    return os.path.join(d, "gallery")


def save_to_gallery(d, body, task_key, world, hidden, genome, fitness, gen):
    """Keep one evolved creature: its body, brain and body genes, and where it evolved."""
    g = gallery_dir(d)
    os.makedirs(g, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(g, f"{stamp}.json")
    i = 1
    while os.path.exists(path):
        path = os.path.join(g, f"{stamp}-{i}.json")
        i += 1
    entry = {"name": body.name, "body": body.to_dict(), "task": task_key, "world": world, "hidden": list(hidden),
             "genome": [float(x) for x in genome], "fitness": float(fitness), "gen": int(gen),
             "saved": time.strftime("%Y-%m-%d %H:%M")}
    with open(path + ".tmp", "w") as f:
        json.dump(entry, f)
    os.replace(path + ".tmp", path)
    return path


def gallery(d):
    """Saved creatures, newest first. Files that can't be read are skipped."""
    out = []
    for path in sorted(glob.glob(os.path.join(gallery_dir(d), "*.json")), reverse=True):
        try:
            with open(path) as f:
                e = json.load(f)
            e["body"] = Body.from_dict(e["body"])
            if e["task"] not in TASKS or e["world"] not in WORLDS:
                continue
            e["genome"] = np.asarray(e["genome"], np.float32)
            e["hidden"], e["path"] = tuple(e["hidden"]), path
            out.append(e)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def _pick_xp(device):
    if device != "gpu":
        return np, "cpu", ""
    try:
        from .backend import get_xp, gpu_works
        ok, why = gpu_works()
        if not ok:
            return np, "cpu", f"GPU couldn't run GPU code ({why}), evolving on the CPU."
        return get_xp("gpu"), "gpu", ""
    except Exception as e:
        return np, "cpu", f"GPU not usable ({type(e).__name__}), evolving on the CPU."


def background(d, task_key, pop, device, cmd_q, out_q, hidden=HIDDEN, world="earth", shape=False):
    body = load_body(d)
    evo = load_evolution(d, body, task_key, pop, hidden=hidden, world=world, shape=shape)
    xp, device, note = _pick_xp(device)
    out_q.put({"type": "started", "device": device, "note": note, **snapshot(evo)})
    path, last_save = evo_path(d, task_key, world, shape), time.time()
    try:
        while True:
            try:
                cmd = cmd_q.get_nowait()
            except Exception:
                cmd = None
            if cmd == "stop":
                break
            t0 = time.time()
            try:
                info = evo.step(xp)
            except Exception as e:
                if xp is np:
                    raise
                xp = np
                out_q.put({"type": "note", "note": f"GPU failed ({type(e).__name__}), evolving on the CPU instead."})
                continue
            out_q.put({"type": "gen", "secs": time.time() - t0, **info, **snapshot(evo)})
            if time.time() - last_save > 10:
                evo.save(path)
                last_save = time.time()
    finally:
        evo.save(path)
        out_q.put({"type": "stopped", **snapshot(evo)})


def evolve_check(seconds):
    """Headless check that evolution starts, finishes generations and saves (used by CI)."""
    import multiprocessing as mp
    import queue
    import sys
    import tempfile

    from .trainer import stop_background
    d = tempfile.mkdtemp(prefix="rl_creatures_")
    PRESETS["Walker"]().save(body_path(d))
    ctx = mp.get_context("spawn")
    cmd, out = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=background, args=(d, "run", 40, "cpu", cmd, out))
    p.start()
    gens, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        try:
            msg = out.get(timeout=1)
            gens = msg.get("gen", gens)
        except queue.Empty:
            if not p.is_alive():
                break
    stop_background(p, cmd, out)
    ok = gens > 0 and os.path.exists(evo_path(d, "run"))
    print(f"evolve check: {gens} generations, saved={ok}")
    if not ok:
        sys.exit(1)
