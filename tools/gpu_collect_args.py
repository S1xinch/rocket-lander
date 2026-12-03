"""Prints the PyInstaller options that bundle CuPy and the NVIDIA files it needs (used by the GPU build).
The whole site-packages/nvidia folder goes in as-is: the DLLs, and the headers CuPy needs to
compile GPU code the first time it runs."""
import os
import sys

import nvidia

args = ["--collect-all", "cupy", "--collect-all", "cupy_backends", "--collect-all", "fastrlock",
        "--collect-all", "cuda.pathfinder", "--hidden-import", "graphlib", "--hidden-import", "runpy"]
for root in nvidia.__path__:
    dlls = headers = 0
    for here, _dirs, files in os.walk(root):
        dlls += sum(f.lower().endswith(".dll") for f in files)
        headers += sum(f.endswith(".h") for f in files)
    print(f"bundling {root}: {dlls} DLLs, {headers} headers", file=sys.stderr)
    if dlls and not os.path.isfile(os.path.join(root, "cuda_runtime", "include", "cuda_runtime.h")):
        sys.exit("cuda_runtime headers missing from the NVIDIA install")
    if dlls:
        args += ["--add-data", f"{root}{os.pathsep}nvidia"]
print(" ".join(args))
