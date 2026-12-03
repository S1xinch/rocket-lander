import numpy as np
import pytest

from rocketlander import evolver
from rocketlander.creatures import (PRESETS, TASKS, Body, Evolution, World, evaluate, layer_sizes,
                                    random_genomes, G)


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_are_valid_and_settle_without_gaining_energy(name):
    body = PRESETS[name]()
    assert body.problems() is None
    w = World(body, TASKS["run"], 1)
    w.p[..., 1] += 2.0                      # drop it from 2 m
    energy = lambda: float(0.5 * (w.v ** 2).sum() + G * w.p[..., 1].sum())
    e0, peak = energy(), 0.0
    for _ in range(300):
        w.tick(np.zeros((1, w.M)))
        peak = max(peak, energy())
    assert peak <= e0 + 1e-6
    assert np.isfinite(w.p).all() and not w.dead.any()
    assert w.p[..., 1].min() > -0.05         # nothing sinks through the ground


def test_body_problems():
    assert "two joints" in Body([[0, 0]], [], []).problems()
    assert "muscle" in Body([[0, 0], [1, 0]], [[0, 1]], []).problems()
    assert "too short" in Body([[0, 0], [0.1, 0]], [], [[0, 1]]).problems()
    assert "connected" in Body([[0, 0], [1, 0], [3, 0], [4, 0]], [[0, 1]], [[2, 3]]).problems()


def test_evaluation_is_deterministic_and_evolution_improves():
    body, task = PRESETS["Hopper"](), TASKS["run"]
    sizes = layer_sizes(body)
    g = random_genomes(8, sizes, np.random.default_rng(0))
    assert np.array_equal(evaluate(body, task, g, sizes), evaluate(body, task, g, sizes))
    e = Evolution(body, task, pop=40, seed=0)
    first = e.step()["best"]
    for _ in range(5):
        e.step()
    bests = [b for b, _ in e.history]
    assert bests == sorted(bests)            # elites are kept, so the best never gets worse
    assert e.best_fit > first + 0.5


@pytest.mark.parametrize("task", list(TASKS))
def test_every_task_scores(task):
    body = PRESETS["Crawler"]()
    sizes = layer_sizes(body)
    f = evaluate(body, TASKS[task], random_genomes(4, sizes, np.random.default_rng(1)), sizes)
    assert f.shape == (4,) and np.isfinite(f).all()


def test_save_load_resize_and_wrong_body(tmp_path):
    body, task = PRESETS["Worm"](), TASKS["jump"]
    e = Evolution(body, task, pop=20, seed=2)
    e.step()
    path = str(tmp_path / "evo.npz")
    e.save(path)
    back = Evolution.load(path, body, task, pop=30)
    assert back.gen == 1 and back.pop == 30 and back.best_fit == e.best_fit
    assert np.array_equal(back.top, e.top)
    with pytest.raises(ValueError):
        Evolution.load(path, PRESETS["Walker"](), task, pop=20)


def test_evolver_files(tmp_path):
    d = str(tmp_path)
    body = PRESETS["Hopper"]()
    body.save(evolver.body_path(d))
    assert evolver.load_body(d).to_dict() == body.to_dict()
    assert evolver.load_evolution(d, body, "run", 10, fresh_ok=False) is None
    e = evolver.load_evolution(d, body, "run", 10)
    e.save(evolver.evo_path(d, "run"))
    assert evolver.has_progress(d)
    snap = evolver.snapshot(evolver.load_evolution(d, body, "run", 10, fresh_ok=False))
    assert snap["gen"] == 0 and snap["pop"] == 10
    evolver.wipe(d)
    assert not evolver.has_progress(d)
