"""Run the GPU training path on a strict stand-in for CuPy.

There's no NVIDIA GPU here, so this fakes CuPy with numpy arrays that refuse to be mixed with plain
numpy arrays, which is the mistake that crashes on a real GPU (CuPy won't silently copy host data).
"""
import types

import numpy as np
import pytest

import rocketlander.backend as backend


class GPUArray(np.ndarray):
    __module__ = "cupy._fake"

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        for x in inputs + tuple(kwargs.get("out", ())):
            if type(x) is np.ndarray and x.ndim > 0:
                raise TypeError(f"plain numpy array mixed into GPU maths ({ufunc.__name__})")
        inputs = tuple(x.view(np.ndarray) if isinstance(x, GPUArray) else x for x in inputs)
        if "out" in kwargs:
            kwargs["out"] = tuple(x.view(np.ndarray) if isinstance(x, GPUArray) else x for x in kwargs["out"])
        out = getattr(ufunc, method)(*inputs, **kwargs)
        return wrap(out)

    def __setitem__(self, key, value):
        if type(value) is np.ndarray and value.ndim > 0:
            raise TypeError("plain numpy array written into a GPU array")
        super().__setitem__(key, value)

    def get(self):
        return np.array(self.view(np.ndarray))


def wrap(x):
    if isinstance(x, tuple):
        return tuple(wrap(v) for v in x)
    if isinstance(x, np.ndarray) and not isinstance(x, GPUArray):
        return x.view(GPUArray)
    return x


def make_fake_cupy():
    xp = types.ModuleType("cupy")
    plain = {"float32", "float64", "inf", "pi", "int64", "bool_"}

    def fn(name):
        f = getattr(np, name)
        if name in plain:
            return f

        def call(*a, **k):
            for v in list(a) + list(k.values()):
                vs = v if isinstance(v, (list, tuple)) else [v]
                for x in vs:
                    if type(x) is np.ndarray and x.ndim > 0 and name not in ("asarray", "array"):
                        raise TypeError(f"plain numpy array passed to xp.{name}")
            return wrap(f(*a, **k))
        return call

    xp.__getattr__ = fn
    rnd = types.ModuleType("cupy.random")
    rng = np.random.default_rng(0)
    rnd.standard_normal = lambda shape, dtype=np.float32: wrap(rng.standard_normal(shape).astype(dtype))
    xp.random = rnd
    return xp


@pytest.fixture
def fake_gpu(monkeypatch):
    xp = make_fake_cupy()
    monkeypatch.setattr(backend, "array_module", lambda a: xp if isinstance(a, GPUArray) else np)
    monkeypatch.setattr(backend, "get_xp", lambda d: xp if d == "gpu" else np)
    monkeypatch.setattr(backend, "gpu_status", lambda: (True, "Fake GPU for tests."))
    import rocketlander.ppo as ppo
    import rocketlander.trainer as trainer
    monkeypatch.setattr(ppo, "array_module", backend.array_module)
    monkeypatch.setattr(trainer, "get_xp", backend.get_xp)
    monkeypatch.setattr(trainer, "gpu_status", backend.gpu_status)
    monkeypatch.setattr(trainer, "gpu_works", lambda: (True, ""))
    monkeypatch.setattr(backend, "gpu_works", lambda: (True, ""))
    monkeypatch.setattr(trainer, "GPU_ENVS", 24)
    return xp


def test_gpu_training_round_never_mixes_cpu_arrays(fake_gpu, tmp_path):
    from rocketlander.trainer import Trainer
    tr = Trainer(str(tmp_path), seed=3, device="gpu", log=lambda m: None)
    assert tr.device == "gpu"
    tr.start_workers()
    tr.progress["level"] = 8            # every level type, including moving pads and blocks
    tr.local_envs.max_level = 8
    for _ in range(3):
        tr.iterate()
    tr.progress["level"] = 2            # smoothness training on at full strength
    tr.progress["caps_from"] = tr.progress["timesteps"] - 3e6
    tr.iterate()
    assert tr.agent.caps_scale == 1.0
    assert isinstance(tr.local_envs.sim.x, GPUArray) and isinstance(tr.agent.actor.params[0], GPUArray)
    tr.save()
    assert (tmp_path / "policy.npz").exists()
    assert tr.progress["timesteps"] > 0


def test_fake_gpu_is_strict(fake_gpu):
    a = fake_gpu.zeros(3)
    with pytest.raises(TypeError):
        a + np.ones(3)
    with pytest.raises(TypeError):
        fake_gpu.minimum(a, np.ones(3))
    with pytest.raises(TypeError):
        a[:] = np.ones(3)
    assert (a + 1.0).sum() == 3.0


def test_gpu_check_passes_on_fake_gpu(fake_gpu, monkeypatch):
    import rocketlander.gpucheck as gc
    monkeypatch.setattr(gc, "get_xp", backend.get_xp)
    monkeypatch.setattr(gc, "gpu_status", backend.gpu_status)
    assert gc.run(log=lambda m: None)


@pytest.mark.parametrize("task", ["run", "jump", "climb", "obstacles", "fly", "swim"])
def test_creatures_on_fake_gpu_match_cpu(fake_gpu, task):
    from rocketlander.creatures import PRESETS, TASKS, evaluate, layer_sizes, random_genomes
    body = PRESETS["Crawler"]()
    sizes = layer_sizes(body)
    g = random_genomes(5, sizes, np.random.default_rng(4))
    cpu = evaluate(body, TASKS[task], g, sizes, np)
    gpu = evaluate(body, TASKS[task], g, sizes, fake_gpu)
    assert type(gpu) is np.ndarray
    assert np.allclose(cpu, gpu)


def test_bird_with_evolving_body_on_fake_gpu_matches_cpu(fake_gpu):
    from rocketlander.creatures import PRESETS, TASKS, evaluate, layer_sizes, random_genomes
    body = PRESETS["Bird"]()
    sizes = layer_sizes(body)
    rng = np.random.default_rng(6)
    g = np.concatenate([random_genomes(4, sizes, rng), rng.normal(0, 1, (4, 2 * len(body.joints)))], axis=1)
    cpu = evaluate(body, TASKS["fly"], g, sizes, np, gravity=1.62)
    assert np.allclose(cpu, evaluate(body, TASKS["fly"], g, sizes, fake_gpu, gravity=1.62))


def test_evolver_uses_fake_gpu(fake_gpu):
    from rocketlander.evolver import _pick_xp
    xp, device, note = _pick_xp("gpu")
    assert xp is fake_gpu and device == "gpu" and note == ""


@pytest.mark.parametrize("method", ["es", "sac"])
def test_es_and_sac_on_fake_gpu_never_mix_cpu_arrays(fake_gpu, tmp_path, monkeypatch, method):
    import rocketlander.sac as sac
    import rocketlander.trainer as trainer
    monkeypatch.setattr(trainer, "ES_ENVS", {"cpu": 16, "gpu": 16})
    monkeypatch.setattr(trainer, "SAC_SETUP", {d: dict(envs=16, steps=8, updates=2, batch=32, memory=500)
                                              for d in ("cpu", "gpu")})
    monkeypatch.setattr(sac, "WARMUP", 100)
    tr = trainer.Trainer(str(tmp_path), seed=3, device="gpu", method=method, log=lambda m: None)
    tr.start_workers()
    tr.progress["level"] = 8
    for _ in range(3 if method == "es" else 12):
        tr.iterate()
    assert isinstance(tr.agent.actor.params[0], GPUArray)
    tr.save()
    assert (tmp_path / "policy.npz").exists() and tr.progress["episodes"] > 0
