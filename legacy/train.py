"""Train from the command line instead of the app's Train screen.

    python train.py                     # uses the same brain folder as the app
    python train.py --brain mybrain     # or a separate folder
    python train.py --workers 6         # number of CPU processes flying rockets
    python train.py --reset             # start again from an untrained rocket
    python train.py --method sac        # learning method: ppo (default), es (evolution strategies) or sac
    python train.py --map-size 2        # bigger world with more blocks: 1, 1.5, 2 or 3 times 20 x 30 m

Stop any time with Ctrl+C; progress is saved and picks up where it left off.
"""
import argparse
import multiprocessing as mp
import os
import time

from rocketlander import settings
from rocketlander.levels import LEVEL_NAMES
from rocketlander.trainer import Trainer, reset_brain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default=settings.brain_dir())
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--steps", type=int, default=0, help="stop after this many total steps (0 = forever)")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu", help="gpu = NVIDIA GPU via CuPy")
    ap.add_argument("--method", choices=["ppo", "es", "sac"], default="ppo")
    ap.add_argument("--map-size", type=float, choices=[1.0, 1.5, 2.0, 3.0], default=1.0)
    ap.add_argument("--gpu-check", action="store_true", help="check the GPU simulator matches the CPU one, then exit")
    args = ap.parse_args()
    if args.gpu_check:
        from rocketlander import gpucheck
        raise SystemExit(0 if gpucheck.run() else 1)
    if args.reset:
        reset_brain(args.brain)
    tr = Trainer(args.brain, n_workers=args.workers, device=args.device, method=args.method,
                 options={"map_size": args.map_size})
    try:
        tr.start_workers()
    except RuntimeError as e:
        raise SystemExit(str(e))
    where = "NVIDIA GPU" if tr.device == "gpu" else f"{tr.n_workers} CPU processes"
    print(f"Brain: {os.path.abspath(args.brain)}  training on: {where}  method: {tr.method}")
    t0 = time.time()
    try:
        while not args.steps or tr.progress["timesteps"] < args.steps:
            tr.iterate()
            m = tr.meta()
            if m["updates"] % 5 == 0:
                print(f"{m['timesteps']:>10,} steps  {m['episodes']:>7,} attempts  {m['landings']:>7,} landed  "
                      f"level {m['level']} {LEVEL_NAMES[m['level']]:<16} rates {m['rates']}  "
                      f"{tr.sps:,.0f} steps/s  {time.time() - t0:,.0f}s", flush=True)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        tr.save()
        tr.stop_workers()
        print("Saved.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
