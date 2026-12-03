"""Prints the PyInstaller options that bundle CuPy and the NVIDIA libraries it needs (used by the GPU build).
Every folder under site-packages/nvidia that holds DLLs is copied in as-is, keeping its path."""
import os
import sys

import nvidia

args = ["--collect-all", "cupy", "--collect-all", "cupy_backends", "--collect-all", "fastrlock",
        "--collect-all", "cuda.pathfinder", "--hidden-import", "graphlib"]
for root in nvidia.__path__:
    for here, _dirs, files in os.walk(root):
        dlls = [f for f in files if f.lower().endswith(".dll")]
        if dlls:
            rel = os.path.join("nvidia", os.path.relpath(here, root))
            print(f"bundling {rel}: {', '.join(dlls)}", file=sys.stderr)
            args += ["--add-binary", f"{here}{os.pathsep}{rel}"]
print(" ".join(args))
