import numpy as np
import pytest

from rocketlander import evolver
from rocketlander.creatures import (PRESETS, SHAPE_RANGE, TASKS, WORLDS, Body, Evolution, World, evaluate,
                                    layer_sizes, make_world, n_genes, offsets, random_genomes, G)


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


def _drop_world(body, task, gravity=G):
    from dataclasses import replace
    return World(body, replace(task, start_y=task.start_y or 5.0), 1, gravity=gravity)


def test_air_pushes_on_wings_moving_sideways_only():
    wing = Body([[0, 0], [1, 0]], [], [], "Plank", [[0, 1]])
    bone = Body([[0, 0], [1, 0]], [[0, 1]], [], "Plank")
    speeds = {}
    for name, body in (("wing", wing), ("bone", bone)):
        w = _drop_world(body, TASKS["run"], gravity=0.0)
        w.v[..., 0], w.v[..., 1] = 3.0, -5.0          # flat plate moving edgewise and falling
        w.tick(np.zeros((1, 0)))
        speeds[name] = (float(w.v[0, :, 0].mean()), float(w.v[0, :, 1].mean()))
    assert speeds["bone"][1] < -4.9                    # a plain bone falls through the air
    assert -4.7 < speeds["wing"][1] < 0                # a wing is held up, but never pushed back upwards
    assert abs(speeds["wing"][0] - speeds["bone"][0]) < 1e-6   # edgewise it slices through


def test_gravity_worlds_and_water():
    body = PRESETS["Crawler"]()
    falls = {}
    for g in (1.62, 9.81):
        w = _drop_world(body, TASKS["run"], gravity=g)
        y0 = float(w.com()[0, 1])
        for _ in range(30):
            w.tick(np.zeros((1, w.M)))
        falls[g] = y0 - float(w.com()[0, 1])
    assert abs(falls[1.62] - 0.5 * 1.62 * 0.25) < 0.02 and abs(falls[9.81] - 0.5 * 9.81 * 0.25) < 0.05
    w = World(body, TASKS["swim"], 1)
    y0 = float(w.com()[0, 1])
    for _ in range(60):
        w.tick(np.zeros((1, w.M)))
    assert 0 < y0 - float(w.com()[0, 1]) < 0.5 * (1 - 0.95) * G       # buoyancy: sinks slowly


def test_evolving_body_changes_shape_and_saves(tmp_path):
    body, task = PRESETS["Walker"](), TASKS["run"]
    e = Evolution(body, task, pop=20, seed=3, world="mars", shape=True)
    assert e.genomes.shape[1] == n_genes(e.sizes) + 2 * len(body.joints)
    for _ in range(2):
        e.step()
    off = offsets(e.genomes, e.sizes, body)
    assert off.shape == (20, len(body.joints), 2) and np.abs(off).max() <= SHAPE_RANGE
    w, _ = make_world(body, task, e.genomes, e.sizes)
    assert float(w.rest0.std(0).max()) > 0.01             # bone lengths differ between creatures
    path = str(tmp_path / "evo.npz")
    e.save(path)
    assert Evolution.load(path, body, task, 20, world="mars", shape=True).gen == 2
    for world, shape in (("earth", True), ("mars", False)):
        with pytest.raises(ValueError):
            Evolution.load(path, body, task, 20, world=world, shape=shape)


def test_gallery_replays_the_same_score(tmp_path):
    d = str(tmp_path)
    body, task = PRESETS["Bird"](), TASKS["fly"]
    e = Evolution(body, task, pop=12, seed=5, world="moon", shape=True)
    e.step()
    evolver.save_to_gallery(d, body, "fly", "moon", e.hidden, e.best_genome, e.best_fit, e.gen)
    with open(tmp_path / "gallery" / "broken.json", "w") as f:
        f.write("{not json")
    (entry,) = evolver.gallery(d)
    assert entry["body"].to_dict() == body.to_dict() and entry["gen"] == 1
    again = evaluate(entry["body"], task, entry["genome"][None], layer_sizes(body, entry["hidden"]),
                     gravity=WORLDS["moon"][1])
    assert abs(float(again[0]) - e.best_fit) < 1e-4


def test_bodies_saved_before_wings_still_match():
    old = {"name": "Walker", "joints": [[0.0, 0.0], [1.0, 0.0]], "bones": [], "muscles": [[0, 1]]}
    assert Body.from_dict(old).to_dict() == old
