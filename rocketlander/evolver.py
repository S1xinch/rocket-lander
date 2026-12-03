"""Runs creature evolution in its own process, so the app stays smooth while generations run."""
from __future__ import annotations

import glob
import os
import time

import numpy as np

from . import settings
from .creatures import HIDDEN, PRESETS, TASKS, Body, Evolution


def folder():
    d = os.path.join(settings.app_dir(), "creatures")
    os.makedirs(d, exist_ok=True)
    return d


def body_path(d):
    return os.path.join(d, "body.json")


def evo_path(d, task_key):
    return os.path.join(d, f"evolution_{task_key}.npz")


def load_body(d):
    try:
        return Body.load(body_path(d))
    except (OSError, ValueError, KeyError):
        return PRESETS["Walker"]()


def load_evolution(d, body, task_key, pop, fresh_ok=True, hidden=HIDDEN):
    try:
        return Evolution.load(evo_path(d, task_key), body, TASKS[task_key], pop, hidden)
    except (OSError, ValueError, KeyError):
        if not fresh_ok:
            return None
        return Evolution(body, TASKS[task_key], pop, hidden)


def has_progress(d):
    return bool(glob.glob(os.path.join(d, "evolution_*.npz")))


def wipe(d, task_key=None):
    pattern = f"evolution_{task_key}.npz" if task_key else "evolution_*.npz"
    for f in glob.glob(os.path.join(d, pattern)):
        os.remove(f)


def snapshot(evo):
    """What the app needs to show progress and replay the latest generation."""
    return {"gen": evo.gen, "history": list(evo.history), "top": evo.top, "top_fit": evo.top_fit,
            "best_ever": float(evo.best_fit), "pop": evo.pop}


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


def background(d, task_key, pop, device, cmd_q, out_q, hidden=HIDDEN):
    body = load_body(d)
    evo = load_evolution(d, body, task_key, pop, hidden=hidden)
    xp, device, note = _pick_xp(device)
    out_q.put({"type": "started", "device": device, "note": note, **snapshot(evo)})
    path, last_save = evo_path(d, task_key), time.time()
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
