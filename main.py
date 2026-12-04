import multiprocessing
import os
import sys
import warnings

# keep error.log for real errors: pygame's hello and CuPy's CUDA_PATH guess (the app sets its own) aren't
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings("ignore", message="CUDA path could not be detected")


def _frozen_python_module():
    """Inside the packaged app, sys.executable is the app itself. Libraries that run
    "python -m something" as a helper (CuPy's library finder does) would just open a second
    copy of the app, so run the module they asked for instead."""
    if getattr(sys, "frozen", False) and len(sys.argv) > 2 and sys.argv[1] == "-m":
        import runpy
        from rocketlander.backend import _setup_bundled_cuda
        _setup_bundled_cuda()
        mod = sys.argv[2]
        sys.argv = [mod] + sys.argv[3:]
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
        sys.exit(0)


def _log_errors_to_file():
    """A windowed app has nowhere to print errors, and Python then crashes trying to report them.
    Send them to error.log next to the settings instead."""
    if sys.stderr is not None and sys.stdout is not None:
        return
    try:
        from rocketlander import settings
        log = open(os.path.join(settings.app_dir(), "error.log"), "a", buffering=1)
    except OSError:
        log = open(os.devnull, "w")
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


if __name__ == "__main__":
    _frozen_python_module()
    _log_errors_to_file()
    multiprocessing.freeze_support()
    from rocketlander.backend import _setup_bundled_cuda
    _setup_bundled_cuda()
    from rocketlander.app import main

    main()
