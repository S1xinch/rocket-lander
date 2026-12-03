import os

import numpy as np

from rocketlander.trainer import Trainer, check_brain, take_lock


def test_brain_saves_and_loads_back(tmp_path):
    tr = Trainer(str(tmp_path), n_workers=1, envs_per_worker=1, seed=3)
    tr.start_workers()
    tr.iterate()
    tr.save()
    tr.lock.close()
    again = Trainer(str(tmp_path), n_workers=1, seed=99)
    for a, b in zip(tr.agent.all_params(), again.agent.all_params()):
        assert np.array_equal(a, b)
    assert again.progress["timesteps"] == tr.progress["timesteps"] > 0
    assert again.agent.opt.t == tr.agent.opt.t


def test_second_trainer_is_locked_out(tmp_path):
    first = take_lock(str(tmp_path))
    assert first is not None
    assert take_lock(str(tmp_path)) is None
    first.close()
    assert take_lock(str(tmp_path)) is not None


def test_incompatible_brain_is_moved_aside(tmp_path):
    brain = tmp_path / "brain"
    os.makedirs(brain / "checkpoints")
    np.savez(brain / "policy.npz", w0=np.zeros((10, 4)))
    assert check_brain(str(brain)) is False
    assert not (brain / "policy.npz").exists()
    assert any(p.name.startswith("brain-old-") for p in tmp_path.iterdir())
