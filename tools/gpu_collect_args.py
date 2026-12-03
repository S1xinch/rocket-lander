"""Prints the PyInstaller options that bundle CuPy and the NVIDIA libraries it needs (used by the GPU build)."""
import pkgutil

import nvidia

args = ["--collect-all", "cupy", "--collect-all", "cupy_backends", "--collect-all", "fastrlock",
        "--collect-all", "cuda.pathfinder"]
for mod in pkgutil.iter_modules(nvidia.__path__):
    args += ["--collect-all", f"nvidia.{mod.name}"]
print(" ".join(args))
