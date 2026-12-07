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


def test_zoom_keeps_the_point_under_the_mouse_still():
    import pygame
    from rocketlander.brainview import BrainView
    v = BrainView()
    v.rect = pygame.Rect(0, 0, 800, 400)
    p = (600.0, 100.0)
    mouse = v.to_screen(p)
    v.zoom_at(mouse, 3.0)
    assert np.allclose(v.to_screen(p), mouse)
    v.zoom_at(mouse, 0.01)                       # can't zoom out past normal, and the view snaps back
    assert v.zoom == 1.0 and np.allclose(v.pan, 0)


def test_live_signal_ignores_connections_from_silent_inputs():
    from rocketlander.brainview import BrainView, seg_dist
    w = np.array([[5.0, 0.0], [0.1, 0.2]])
    v = BrainView()
    (i, j, _, m), = v.strongest_edges([(w, np.zeros(2))], [np.array([0.0, 1.0])], 1)
    assert (i[0], j[0]) == (1, 1) and m[0] == 1.0  # the big weight carries nothing while its input is 0
    v.live = False
    (i, j, _, _), = v.strongest_edges([(w, np.zeros(2))], [np.array([0.0, 1.0])], 1)
    assert (i[0], j[0]) == (0, 0)
    assert np.allclose(seg_dist(np.array([5.0, 3.0]), np.array([[0.0, 0.0]]), np.array([[10.0, 0.0]])), 3.0)


def test_chain_runs_from_inputs_through_the_dot_to_outputs():
    from rocketlander.brainview import CHAIN_WIDTH, BrainView
    rng = np.random.default_rng(1)
    layers = [(rng.normal(size=(10, 20)), np.zeros(20)), (rng.normal(size=(20, 20)), np.zeros(20)),
              (rng.normal(size=(20, 3)), np.zeros(3))]
    v = BrainView()
    acts = v.forward(layers, rng.normal(size=10))
    ch = v.chain(layers, acts, 1, 4)              # dot 4 of hidden layer 1
    assert sorted(ch) == [0, 1, 2]
    assert set(ch[0][1]) == {4} and set(ch[1][0]) == {4}   # everything meets at the clicked dot
    assert set(ch[2][0]) <= set(ch[1][1])          # and carries on from where the last layer ended
    assert all(len(i) <= CHAIN_WIDTH for i, _ in ch.values())
