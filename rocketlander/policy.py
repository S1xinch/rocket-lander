"""Runs a trained policy with plain numpy (no PyTorch needed in the .exe)."""
from __future__ import annotations

import json

import numpy as np


class NumpyPolicy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:     # closed at once, so training can swap in a new file
            n = int(data["n_layers"])
            self.weights = [(data[f"w{i}"], data[f"b{i}"]) for i in range(n)]
            self.meta = json.loads(str(data["meta"])) if "meta" in data else {}
            self.critic = [data[f"c_{k}{i}"] for i in range(sum(f.startswith("c_w") for f in data.files))
                           for k in "wb"] or None     # PPO brains carry their critic for the confidence meter

    @classmethod
    def from_weights(cls, flat, meta=None):
        self = cls.__new__(cls)
        self.weights = [(flat[2 * i], flat[2 * i + 1]) for i in range(len(flat) // 2)]
        self.meta = meta or {}
        self.critic = None
        return self

    @classmethod
    def untrained(cls, seed=0, hidden=None):
        from .ppo import DEFAULT_HIDDEN, Agent
        from .sim import ACT_DIM, OBS_DIM
        return cls.from_weights(Agent(OBS_DIM, ACT_DIM, hidden or DEFAULT_HIDDEN, seed=seed).actor_weights(),
                                {"untrained": True})

    def value(self, obs):
        """The critic's guess of the reward still to come from this moment, or None if the brain has no critic."""
        if not self.critic:
            return None
        x = np.asarray(obs, dtype=np.float32)
        n = len(self.critic) // 2
        for i in range(n):
            x = x @ self.critic[2 * i] + self.critic[2 * i + 1]
            if i < n - 1:
                x = np.tanh(x)
        return float(x[0])

    def act(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(self.weights):
            x = x @ w + b
            if i < last:
                x = np.tanh(x)
        return np.clip(x, -1, 1)
