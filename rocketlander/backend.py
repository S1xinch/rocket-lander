"""CPU (numpy) or NVIDIA GPU (CuPy) for the batched simulator and the learning maths.

CuPy copies numpy's API, so the same code runs on either. It's optional: install it with
    pip install "cupy-cuda12x[ctk]"
and pick "NVIDIA GPU" in Settings (or train.py --device gpu).
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

_dll_dirs = []


def _setup_bundled_cuda():
    """In the packaged GPU edition the NVIDIA libraries sit inside the app folder: tell Windows where."""
    base = getattr(sys, "_MEIPASS", None)
    if not base or _dll_dirs or os.name != "nt":
        return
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
    return "\n".join(lines)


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
