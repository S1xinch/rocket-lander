import numpy as np

from rocketlander.brainview import DEGREE, formula, sweep
from rocketlander.creatures import PRESETS, TASKS, World, input_names, layer_sizes, random_genomes, unpack


def test_creature_input_names_match_what_the_brain_sees():
    for name in PRESETS:
        body = PRESETS[name]()
        names = input_names(body)
        assert len(names) == layer_sizes(body)[0] == World(body, TASKS["run"], 1).observe().shape[1]


def test_polynomial_matches_a_one_input_slice():
    body = PRESETS["Walker"]()
    sizes = layer_sizes(body, (16, 16))
    layers = [(w[0], b[0]) for w, b in unpack(random_genomes(1, sizes, np.random.default_rng(0)), sizes)]
    obs = World(body, TASKS["run"], 1).observe()[0]
    for k in range(sizes[0]):
        xs, ys = sweep(layers, obs, k, 0, -1, 1, "tanh")
        assert np.abs(np.polyval(np.polyfit(xs, ys, DEGREE), xs) - ys).max() < 0.05


def test_formula_reads_lowest_power_first():
    assert formula([-0.3, 0.8, 0.12]) == "0.12 + 0.80x − 0.30x²"
    assert formula([0.001, 0.0]) == "0"
    assert formula([0.0, -0.5]) == "−0.50"
