"""Compare how fast the Python and Rust trainers learn: fresh brain, fixed seed, 3 workers, CPU PPO.

    python tools/learning_curve.py --impl py --seed 1 --steps 6000000 --out curves/py-1.json
    python tools/learning_curve.py --impl rust --seed 1 --steps 6000000 --out curves/rust-1.json
    python tools/learning_curve.py --summary curves/*.json

Writes the step count at each level up and the final landing rates. Step counts, not speed, are compared.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEVEL_UP = re.compile(r"Level up: (\d+) .* at ([\d,]+) steps")


def run(impl, seed, steps):
    brain = tempfile.mkdtemp(prefix=f"curve-{impl}-{seed}-")
    ups = {}
    try:
        if impl == "py":
            sys.path.insert(0, ROOT)
            from rocketlander.trainer import Trainer

            def log(msg):
                m = LEVEL_UP.search(msg)
                if m:
                    ups[m[1]] = int(m[2].replace(",", ""))
                    print(msg, flush=True)
            tr = Trainer(brain, n_workers=3, seed=seed, mlx=False, log=log)
            tr.start_workers()
            try:
                while tr.progress["timesteps"] < steps:
                    tr.iterate()
                tr.save()
            finally:
                tr.stop_workers()
        else:
            exe = os.path.join(ROOT, "rust", "rl-core", "target", "release", "rl-train")
            out = subprocess.run([exe, "--brain", brain, "--workers", "3", "--seed", str(seed), "--steps", str(steps)],
                                 capture_output=True, text=True, check=True).stdout
            for m in LEVEL_UP.finditer(out):
                ups[m[1]] = int(m[2].replace(",", ""))
        with open(os.path.join(brain, "progress.json")) as f:
            p = json.load(f)
        rates = {k: sum(v) / len(v) for k, v in p["hist"].items() if v}
        return {"impl": impl, "seed": seed, "steps": p["timesteps"], "level": p["level"], "level_ups": ups, "rates": rates}
    finally:
        shutil.rmtree(brain, ignore_errors=True)


def summary(paths):
    runs = [json.load(open(p)) for p in paths]
    print(f"{'level':>5} " + " ".join(f"{impl + ' median steps':>18}" for impl in ("py", "rust")) + "  reached (py/rust)")
    for level in ("2", "3", "5", "6", "10", "14"):
        cells, reached = [], []
        for impl in ("py", "rust"):
            got = [r["level_ups"][level] for r in runs if r["impl"] == impl and level in r["level_ups"]]
            n = sum(r["impl"] == impl for r in runs)
            cells.append(f"{statistics.median(got):>18,.0f}" if got else f"{'-':>18}")
            reached.append(f"{len(got)}/{n}")
        print(f"{level:>5} " + " ".join(cells) + "  " + " ".join(reached))
    for impl in ("py", "rust"):
        lv = [r["level"] for r in runs if r["impl"] == impl]
        print(f"{impl}: final levels {lv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["py", "rust"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=6_000_000)
    ap.add_argument("--out")
    ap.add_argument("--summary", nargs="+")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
    else:
        res = run(a.impl, a.seed, a.steps)
        print(json.dumps(res))
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump(res, f)
