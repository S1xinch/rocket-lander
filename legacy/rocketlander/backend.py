"""CPU (numpy) or NVIDIA GPU (CuPy) for the batched simulator and the learning maths.

CuPy copies numpy's API, so the same code runs on either. It's optional: install it with
    pip install "cupy-cuda12x[ctk]"
and pick "NVIDIA GPU" in Settings (or train.py --device gpu).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

_dll_dirs = []


def _setup_bundled_cuda():
    """In the packaged GPU edition NVIDIA's libraries and headers sit inside the app folder.
    Tell Windows where the DLLs are, and tell CuPy where the headers are: it needs them to compile
    GPU code the first time training runs, and otherwise goes looking by launching "python",
    which inside the packaged app just opens a second copy of the app."""
    base = getattr(sys, "_MEIPASS", None)
    if not base or _dll_dirs or os.name != "nt":
        return
    runtime = os.path.join(base, "nvidia", "cuda_runtime")
    if os.path.isfile(os.path.join(runtime, "include", "cuda_runtime.h")):
        os.environ.setdefault("CUDA_PATH", runtime)
    import site
    orig = getattr(site, "getsitepackages", lambda: [])
    site.getsitepackages = lambda: [base] + [p for p in orig() if p != base]
    dirs = {os.path.dirname(f) for f in glob.glob(os.path.join(base, "nvidia", "**", "*.dll"), recursive=True)}
    for d in sorted(dirs):
        try:
            os.add_dll_directory(d)
            _dll_dirs.append(d)
        except OSError:
            pass
    os.environ["PATH"] = os.pathsep.join(_dll_dirs + [os.environ.get("PATH", "")])


def gpu_status():
    """(available, message) for the Settings screen."""
    _setup_bundled_cuda()
    try:
        import cupy
    except ImportError:
        return False, "CuPy isn't installed in this build."
    try:
        n = cupy.cuda.runtime.getDeviceCount()
        if n < 1:
            return False, "No NVIDIA GPU found."
        name = cupy.cuda.runtime.getDeviceProperties(0)["name"]
        name = name.decode() if isinstance(name, bytes) else name
        return True, f"Found {name}."
    except Exception as e:  # driver missing, CUDA mismatch...
        return False, f"NVIDIA GPU not usable: {e}"


def diagnostics():
    """Text report for --gpu-info (used by the build to check the GPU edition was packaged right)."""
    _setup_bundled_cuda()
    lines = [f"frozen: {getattr(sys, 'frozen', False)}", f"bundled NVIDIA library folders: {len(_dll_dirs)}"]
    try:
        import cupy
        lines.append(f"import cupy ok {cupy.__version__}")
    except Exception as e:
        lines.append(f"import cupy FAILED: {type(e).__name__}: {e}")
    lines.append(f"gpu: {gpu_status()}")
    lines.append(f"CUDA_PATH: {os.environ.get('CUDA_PATH')}")
    try:
        from cuda.pathfinder import find_nvidia_header_directory
        hdr = find_nvidia_header_directory("cudart")
        inside = bool(hdr) and os.path.abspath(hdr).startswith(os.path.abspath(getattr(sys, "_MEIPASS", "?")))
        lines.append(f"cudart headers: {hdr} (bundled: {inside})")
    except Exception as e:
        lines.append(f"cudart headers lookup FAILED: {type(e).__name__}: {e}")
    import subprocess
    import time
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-m", "cuda.pathfinder._dynamic_libs.dynamic_lib_subprocess",
                            "canary", "cudart"], capture_output=True, text=True, timeout=60)
        lines.append(f"-m probe finished: code {r.returncode} in {time.time() - t0:.1f} s")
    except Exception as e:
        lines.append(f"-m probe FAILED: {type(e).__name__}")
    return "\n".join(lines)


def gpu_works():
    """(True, "") if CuPy can compile and run a tiny GPU program here, else (False, why)."""
    try:
        _setup_bundled_cuda()
        import cupy
        x = cupy.arange(8, dtype=cupy.float32)
        return float((x * 2.0 + 1.0).sum()) == 64.0, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"


def get_xp(device):
    if device == "gpu":
        _setup_bundled_cuda()
        import cupy
        return cupy
    return np


def array_module(a):
    """numpy or cupy, whichever this array belongs to."""
    mod = type(a).__module__
    if mod.startswith("cupy"):
        import cupy
        return cupy
    return np


def to_host(a):
    """A numpy copy of an array that may live on the GPU."""
    return a.get() if type(a).__module__.startswith("cupy") else np.asarray(a)


def save_npz(path, arrays):
    """Uncompressed (brain weights barely compress, and compressing was most of the save time), written next
    to the file and swapped in, so a crash mid-save never leaves half a file."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    _swap_in(tmp, path)


def save_json(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    _swap_in(path + ".tmp", path)


def _swap_in(tmp, path):
    for tries in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:      # Windows: a virus scanner or the app reading the file holds it for a moment
            if tries == 19:
                raise
            time.sleep(0.05)
