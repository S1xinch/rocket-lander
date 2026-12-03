"""CPU (numpy) or NVIDIA GPU (CuPy) for the batched simulator and the learning maths.

CuPy copies numpy's API, so the same code runs on either. It's optional: install it with
    pip install "cupy-cuda12x[ctk]"
and pick "NVIDIA GPU" in Settings (or train.py --device gpu).
"""
from __future__ import annotations

import numpy as np


def gpu_status():
    """(available, message) for the Settings screen."""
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


def get_xp(device):
    if device == "gpu":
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
