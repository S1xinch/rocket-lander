"""Creatures: build a body from joints, bones and muscles, then evolve a brain that moves it.

Physics: every joint is a 1 kg point. Bones are stiff springs, muscles are softer springs whose
rest length the brain stretches or shortens by up to 35%. A joint touching the ground stops
sinking and gets friction, which is what lets a creature push itself along. Wings are bones with a surface: air pushes back on them when they move
sideways through it, so a flap can lift. In water every link is pushed back like that, and
buoyancy nearly cancels gravity. A whole population
with the same body is stepped at once, as arrays (numpy, or CuPy on an NVIDIA card).

Learning: a genetic algorithm. Each creature's brain is a small neural network whose weights are
its genes. Every generation all creatures try the task, the best are kept, and the rest of the
next generation is bred from good parents with a few random mutations. If the body evolves too,
each creature's genes end with an offset for every joint, so bone lengths change with the brain.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .backend import to_host

G = 9.81
TICK = 1 / 60                # the brain decides 60 times a second
SUBSTEPS = 8                 # physics steps per brain decision
BONE_K, BONE_C = 3000.0, 30.0
MUSCLE_K, MUSCLE_C = 900.0, 12.0
MUSCLE_RANGE = 0.35          # muscles stretch or shorten by up to 35%
MUSCLE_SPEED = 12.0          # how quickly a muscle follows the brain (per second)
FRICTION = 1.0
AIR_DRAG = 0.05
MIN_LEN = 0.25               # shortest bone or muscle, metres
MAX_JOINTS = 24
HIDDEN = (12,)
BRAINS = [(), (8,), (12,), (16,), (24,), (32,), (16, 16), (24, 24), (32, 32)]   # choices in the Evolve panel
CLOCK_HZ = 1.0
WORLDS = {"moon": ("Moon", 1.62), "mars": ("Mars", 3.71), "earth": ("Earth", 9.81), "heavy": ("Heavy", 15.0)}
WING_DRAG = 3.0              # air push on a wing, per metre of wing, per (m/s)^2
WATER_DRAG = 30.0            # water push on any link, the same way
BUOYANCY = 0.95              # under water a joint feels only 5% of gravity
SHAPE_RANGE = 0.4            # an evolving body can move each joint up to this far, metres


# ---------------------------------------------------------------- bodies
@dataclass
class Body:
    joints: list = field(default_factory=list)     # [[x, y], ...] metres
    bones: list = field(default_factory=list)      # [[a, b], ...] joint indices
    muscles: list = field(default_factory=list)
    name: str = "Creature"
    wings: list = field(default_factory=list)      # bones with a surface the air pushes on

    def links(self):
        """Stiff links first (bones, then wings), muscles last: World relies on this order."""
        return [tuple(l) for l in self.bones + self.wings + self.muscles]

    def length(self, a, b):
        (x0, y0), (x1, y1) = self.joints[a], self.joints[b]
        return math.hypot(x1 - x0, y1 - y0)

    def problems(self):
        """Why this body can't be evolved yet, or None if it can."""
        if len(self.joints) < 2:
            return "Add at least two joints."
        if not self.muscles:
            return "Add at least one muscle, so the brain has something to move."
        if any(self.length(a, b) < MIN_LEN for a, b in self.links()):
            return "A bone or muscle is too short. Pull its joints further apart."
        parent = list(range(len(self.joints)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in self.links():
            parent[root(a)] = root(b)
        if len({root(i) for i in range(len(self.joints))}) > 1:
            return "Every joint needs to be connected to the rest of the body."
        return None

    def start_positions(self, offsets=None):
        """Joints (plus any evolved offsets, shape (n, J, 2)) moved so each body stands just above
        the ground, starting at x = 0. Returns (n, J, 2), n = 1 without offsets."""
        p = np.array(self.joints, dtype=np.float64).reshape(1, -1, 2)
        if offsets is not None:
            p = p + offsets
        p[..., 0] -= p[..., 0].min(1, keepdims=True)
        p[..., 1] -= p[..., 1].min(1, keepdims=True) - 0.02
        return p

    def to_dict(self):
        d = {"name": self.name, "joints": [list(map(float, j)) for j in self.joints],
             "bones": [list(map(int, l)) for l in self.bones],
             "muscles": [list(map(int, l)) for l in self.muscles]}
        if self.wings:          # left out when empty, so bodies saved before wings still match
            d["wings"] = [list(map(int, l)) for l in self.wings]
        return d

    @classmethod
    def from_dict(cls, d):
        return cls([list(j) for j in d["joints"]], [list(l) for l in d["bones"]],
                   [list(l) for l in d["muscles"]], d.get("name", "Creature"),
                   [list(l) for l in d.get("wings", [])])

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


def _walker():
    # torso, hip, two knees, two feet. Muscles swing the thighs and bend the knees.
    j = [[0.6, 1.6], [0.6, 1.0], [0.35, 0.5], [0.85, 0.5], [0.25, 0.0], [0.95, 0.0]]
    bones = [[0, 1], [1, 2], [1, 3], [2, 4], [3, 5]]
    muscles = [[0, 2], [0, 3], [1, 4], [1, 5]]
    return Body(j, bones, muscles, "Walker")


def _crawler():
    # a rigid box body on four two-part legs
    j = [[0.0, 0.9], [1.6, 0.9], [1.6, 0.6], [0.0, 0.6],           # body
         [-0.1, 0.3], [-0.3, 0.0], [1.7, 0.3], [1.9, 0.0]]          # back knee, foot, front knee, foot
    bones = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2],
             [3, 4], [4, 5], [2, 6], [6, 7]]
    muscles = [[0, 4], [3, 5], [1, 6], [2, 7]]
    return Body(j, bones, muscles, "Crawler")


def _worm():
    # a ladder of five segments; the diagonals are muscles, so it inches along
    top = [[i * 0.6, 0.5] for i in range(5)]
    bot = [[i * 0.6, 0.0] for i in range(5)]
    bones = [[i, i + 1] for i in range(4)] + [[5 + i, 6 + i] for i in range(4)] + [[i, 5 + i] for i in range(5)]
    muscles = [[i, 6 + i] for i in range(4)] + [[i + 1, 5 + i] for i in range(4)]
    return Body(top + bot, bones, muscles, "Worm")


def _hopper():
    # a triangle body on one springy leg
    j = [[0.0, 1.4], [1.0, 1.4], [0.5, 0.9], [0.5, 0.45], [0.2, 0.0], [0.8, 0.0]]
    bones = [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [3, 5], [4, 5]]
    muscles = [[0, 3], [1, 3], [0, 4], [1, 5]]
    return Body(j, bones, muscles, "Hopper")


def _bird():
    # seen from the front: a body with two-part wings. Shoulder muscles flap, tip muscles fold.
    j = [[1.0, 0.6], [1.0, 0.0], [0.4, 0.75], [-0.2, 0.6], [1.6, 0.75], [2.2, 0.6]]
    wings = [[0, 2], [2, 3], [0, 4], [4, 5]]
    muscles = [[1, 2], [1, 4], [0, 3], [0, 5]]
    return Body(j, [[0, 1]], muscles, "Bird", wings)


PRESETS = {"Walker": _walker, "Crawler": _crawler, "Worm": _worm, "Hopper": _hopper, "Bird": _bird}


# ---------------------------------------------------------------- tasks
@dataclass
class Task:
    key: str
    name: str
    seconds: float
    xs: list                  # ground outline: heights ys at positions xs
    ys: list
    score: str                # what the fitness number means
    goal: str
    water: float = 0.0        # height of the water surface; 0 means no water
    start_y: float = 0.0      # creatures start this high above the ground


def _flat():
    return [-60.0, 600.0], [0.0, 0.0]


def _hills():
    xs, ys, x, h = [-60.0, 2.0], [0.0, 0.0], 2.0, 0.0
    for slope, run in [(0.15, 6), (0, 2), (0.25, 6), (0, 2), (0.35, 6), (0, 2), (0.45, 8), (0.55, 400)]:
        x += run
        h += slope * run
        xs.append(x)
        ys.append(h)
    return xs, ys


def _hurdles():
    xs, ys = [-60.0], [0.0]
    for k in range(60):
        x = 4.0 + 4.0 * k
        height = min(0.2 + 0.06 * k, 0.9)
        xs += [x - 0.5, x, x + 0.5]
        ys += [0.0, height, 0.0]
    xs.append(600.0)
    ys.append(0.0)
    return xs, ys


TASKS = {
    "run": Task("run", "Run", 10, *_flat(), "metres", "Get as far right as possible in 10 seconds."),
    "jump": Task("jump", "Jump", 6, *_flat(), "metres up", "Get every joint as high off the ground as possible."),
    "climb": Task("climb", "Climb", 15, *_hills(), "metres climbed", "Climb the hill: slopes get steeper the higher you go."),
    "obstacles": Task("obstacles", "Obstacles", 12, *_hurdles(), "metres", "Run right over bumps that keep getting taller."),
    "fly": Task("fly", "Fly", 10, *_flat(), "metres up on average",
                "Stay as high as you can for all 10 seconds. Moving right while in the air adds a little."),
    "swim": Task("swim", "Swim", 12, *_flat(), "metres", "Swim right through deep water. Every link pushes on the water.",
                 water=8.0, start_y=3.0),
}


# ---------------------------------------------------------------- brains
def layer_sizes(body, hidden=HIDDEN):
    n_in = 5 * len(body.joints) + len(body.muscles) + 5
    return [n_in, *hidden, len(body.muscles)]


def input_names(body):
    """What each brain input means, in the order World.observe() builds them."""
    js = range(1, len(body.joints) + 1)
    return ([f"Joint {i} {d}" for i in js for d in ("across", "height")]          # measured from the middle
            + [f"Joint {i} speed {d}" for i in js for d in ("across", "up")]
            + [f"Joint {i} on ground" for i in js]
            + [f"Muscle {i} stretch" for i in range(1, len(body.muscles) + 1)]
            + ["Clock (sin)", "Clock (cos)", "Height above ground", "Speed across", "Speed up/down"])


def n_genes(sizes):
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def random_genomes(n, sizes, rng):
    parts = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        parts.append(rng.normal(0, 1 / math.sqrt(a), (n, a * b)))
        parts.append(rng.normal(0, 0.3, (n, b)))
    return np.concatenate(parts, axis=1).astype(np.float32)


def n_shape(body, shape):
    """Genes on the end of each genome for an evolving body: an (x, y) offset per joint."""
    return 2 * len(body.joints) if shape else 0


def offsets(genomes, sizes, body):
    """The evolved joint offsets in metres, (n, J, 2), or None if the body doesn't evolve."""
    g = np.asarray(to_host(genomes))[:, n_genes(sizes):]
    return SHAPE_RANGE * np.tanh(g.reshape(len(g), len(body.joints), 2).astype(np.float64)) if g.size else None


def unpack(genomes, sizes):
    """Genes -> [(W (n, a, b), bias (n, b)), ...] as views into the genome array."""
    n, out, i = genomes.shape[0], [], 0
    for a, b in zip(sizes[:-1], sizes[1:]):
        w = genomes[:, i:i + a * b].reshape(n, a, b)
        i += a * b
        out.append((w, genomes[:, i:i + b]))
        i += b
    return out


# ---------------------------------------------------------------- the world
class World:
    """n creatures with the same body, stepped together."""

    def __init__(self, body, task, n, xp=np, gravity=G, shapes=None):
        """shapes: evolved joint offsets (n, J, 2) from offsets(), or None for the body as drawn."""
        self.xp, self.n, self.task, self.gravity = xp, n, task, gravity
        p0 = body.start_positions(shapes)
        p0[..., 1] += task.start_y
        self.J, self.M = len(body.joints), len(body.muscles)
        links = body.links()
        self.S, nb = len(links), len(body.bones) + len(body.wings)
        a_idx, b_idx = [a for a, _ in links], [b for _, b in links]
        self.ia, self.ib = xp.asarray(a_idx), xp.asarray(b_idx)
        inc = np.zeros((self.S, self.J))
        for s, (a, b) in enumerate(links):
            inc[s, a], inc[s, b] = 1.0, -1.0
        self.inc = xp.asarray(inc)
        rest = np.maximum(np.linalg.norm(p0[:, b_idx] - p0[:, a_idx], axis=-1), MIN_LEN / 2)
        self.p0 = xp.asarray(np.broadcast_to(p0, (n, self.J, 2)).copy())
        self.rest0 = xp.asarray(np.broadcast_to(rest, (n, self.S)).copy())
        # sideways push from air (wings only) and water (every link, wings twice as much)
        wing = np.array([0.0] * len(body.bones) + [1.0] * len(body.wings) + [0.0] * self.M)
        self.fluid = bool(wing.any() or task.water)
        self.air_k, self.water_k = xp.asarray(WING_DRAG * wing), xp.asarray(WATER_DRAG * (1 + wing))
        self.share = xp.asarray(np.abs(inc))
        self.k = xp.asarray([BONE_K] * nb + [MUSCLE_K] * self.M)
        self.c = xp.asarray([BONE_C] * nb + [MUSCLE_C] * self.M)
        self.nb = nb
        xs, ys = np.array(task.xs, float), np.array(task.ys, float)
        self.gx, self.gy = xp.asarray(xs), xp.asarray(ys)
        self.gslope = xp.asarray(np.diff(ys) / np.diff(xs))
        self.reset()

    def reset(self):
        xp, n = self.xp, self.n
        self.p = self.p0.copy()
        self.v = xp.zeros_like(self.p)
        self.act = xp.zeros((n, self.M))
        self.contact = xp.zeros((n, self.J))
        self.t = 0.0
        self.steps = 0
        self.dead = xp.zeros(n, dtype=bool)
        self.com0 = self.p.mean(1)
        self.best_low = xp.zeros(n)
        self.best_rise = xp.zeros(n)
        self.sum_low = xp.zeros(n)
        self.air_dx = xp.zeros(n)

    def ground(self, x):
        xp = self.xp
        h = xp.interp(x, self.gx, self.gy)
        seg = xp.clip(xp.searchsorted(self.gx, x) - 1, 0, len(self.task.xs) - 2)
        return h, self.gslope[seg]

    def com(self):
        return self.p.mean(1)

    def observe(self):
        xp = self.xp
        com = self.com()
        rel = (self.p - com[:, None, :])
        vel = self.v * 0.2
        lens = xp.sqrt(((self.p[:, self.ib[self.nb:]] - self.p[:, self.ia[self.nb:]]) ** 2).sum(-1))
        stretch = lens / self.rest0[:, self.nb:] - 1
        gh, _ = self.ground(com[:, 0])
        ph = 2 * math.pi * CLOCK_HZ * self.t
        glob = xp.stack([xp.full(self.n, math.sin(ph)), xp.full(self.n, math.cos(ph)),
                         com[:, 1] - gh, vel.mean(1)[:, 0], vel.mean(1)[:, 1]], axis=1)
        return xp.concatenate([rel.reshape(self.n, -1), vel.reshape(self.n, -1), self.contact,
                               stretch * 3, glob], axis=1)

    def think(self, layers):
        x = self.observe()
        for i, (w, b) in enumerate(layers):
            x = self.xp.einsum("ni,nio->no", x, w) + b
            x = self.xp.tanh(x)
        return x

    def tick(self, targets):
        """Advance one brain decision (1/60 s)."""
        xp = self.xp
        h = TICK / SUBSTEPS
        follow = min(1.0, MUSCLE_SPEED * h)
        for _ in range(SUBSTEPS):
            self.act += (targets - self.act) * follow
            rest = xp.concatenate([self.rest0[:, :self.nb],
                                   self.rest0[:, self.nb:] * (1 + MUSCLE_RANGE * self.act)], axis=1)
            d = self.p[:, self.ib] - self.p[:, self.ia]
            ln = xp.sqrt((d ** 2).sum(-1)) + 1e-9
            u = d / ln[..., None]
            vrel = ((self.v[:, self.ib] - self.v[:, self.ia]) * u).sum(-1)
            f = self.k * (ln - rest) + self.c * vrel
            self.v += h * xp.einsum("nsd,sj->njd", f[..., None] * u, self.inc)
            if self.fluid:
                self._push(u, ln, h)
            if self.task.water:
                wet = self.p[..., 1] < self.task.water
                self.v[..., 1] -= xp.where(wet, (1 - BUOYANCY) * self.gravity, self.gravity) * h
            else:
                self.v[..., 1] -= self.gravity * h
            self.v *= 1 - AIR_DRAG * h
            self.p += h * self.v
            # ground
            gh, s = self.ground(self.p[..., 0])
            touch = self.p[..., 1] < gh
            nl = 1 / xp.sqrt(1 + s * s)
            nx, ny = -s * nl, nl
            vn = self.v[..., 0] * nx + self.v[..., 1] * ny
            push = xp.where(touch & (vn < 0), vn, 0.0)
            self.v[..., 0] -= push * nx
            self.v[..., 1] -= push * ny
            tx, ty = nl, s * nl
            vt = self.v[..., 0] * tx + self.v[..., 1] * ty
            vt_new = xp.sign(vt) * xp.maximum(xp.abs(vt) + FRICTION * push, 0.0)
            dv = xp.where(touch, vt - vt_new, 0.0)
            self.v[..., 0] -= dv * tx
            self.v[..., 1] -= dv * ty
            self.p[..., 1] = xp.where(touch, gh, self.p[..., 1])
        self.contact = (self.p[..., 1] <= self.ground(self.p[..., 0])[0] + 0.01).astype(self.p.dtype)
        self.t += TICK
        self.steps += 1
        self._guard()
        self._track()

    def _push(self, u, ln, h):
        """Air or water pushes back on each link moving sideways (a flat plate: force ~ speed^2),
        half on each end joint. Written so the push can slow a link to a stop but never reverse it."""
        xp = self.xp
        nrm = xp.stack([-u[..., 1], u[..., 0]], axis=-1)
        vm = 0.5 * (self.v[:, self.ia] + self.v[:, self.ib])
        vn = (vm * nrm).sum(-1)
        k = self.air_k
        if self.task.water:
            wet = 0.5 * (self.p[:, self.ia, 1] + self.p[:, self.ib, 1]) < self.task.water
            k = xp.where(wet, self.water_k, self.air_k)
        c = 0.5 * k * ln * h * xp.abs(vn)
        dv = -vn * c / (1 + c)
        self.v += xp.einsum("nsd,sj->njd", dv[..., None] * nrm, self.share)

    def _guard(self):
        xp = self.xp
        bad = ~xp.isfinite(self.p).all(axis=(1, 2)) | (xp.abs(self.p) > 1e4).any(axis=(1, 2))
        if bool(bad.any()):
            self.dead |= bad
            self.p[bad] = self.p0[bad]
            self.v[bad] = 0
            self.act[bad] = 0
            self.v[self.dead] = 0

    def _track(self):
        xp = self.xp
        gh, _ = self.ground(self.p[..., 0])
        low = (self.p[..., 1] - gh).min(1)
        self.best_low = xp.maximum(self.best_low, low)
        self.best_rise = xp.maximum(self.best_rise, self.com()[:, 1] - self.com0[:, 1])
        self.sum_low += low
        self.air_dx += xp.where(low > 0.2, self.v[..., 0].mean(1) * TICK, 0.0)

    def fitness(self):
        xp, key = self.xp, self.task.key
        com = self.com()
        dx = com[:, 0] - self.com0[:, 0]
        if key == "jump":
            f = self.best_low + 0.25 * self.best_rise
        elif key == "climb":
            f = self.ground(com[:, 0])[0] + 0.1 * dx
        elif key == "fly":
            f = self.sum_low / max(self.steps, 1) + 0.1 * self.air_dx
        else:
            f = dx
        return xp.where(self.dead, -1.0, f)


def make_world(body, task, genomes, sizes, xp=np, gravity=G):
    """A World for these genomes (brain genes, then any body genes) and the brain layers to drive it."""
    w = World(body, task, genomes.shape[0], xp, gravity, offsets(genomes, sizes, body))
    return w, unpack(xp.asarray(genomes[:, :n_genes(sizes)], dtype=xp.float64), sizes)


def evaluate(body, task, genomes, sizes, xp=np, gravity=G):
    """Run every genome's creature through the task; returns fitness per creature (numpy)."""
    w, layers = make_world(body, task, genomes, sizes, xp, gravity)
    for _ in range(int(round(task.seconds / TICK))):
        w.tick(w.think(layers))
    return to_host(w.fitness())


# ---------------------------------------------------------------- evolution
class Evolution:
    """One population evolving one body at one task."""

    TOP = 10                    # how many of each generation are kept for watching

    def __init__(self, body, task, pop=200, hidden=HIDDEN, seed=None, world="earth", shape=False):
        self.body, self.task, self.hidden = body, task, tuple(hidden)
        self.world, self.shape = world, bool(shape)
        self.sizes = layer_sizes(body, hidden)
        self.rng = np.random.default_rng(seed)
        brain = random_genomes(pop, self.sizes, self.rng)
        self.genomes = np.concatenate([brain, np.zeros((pop, n_shape(body, shape)), np.float32)], axis=1)
        self.gen = 0
        self.history = []                       # (best, mean) per generation
        self.best_fit, self.best_genome = -np.inf, self.genomes[0].copy()
        self.top = self.genomes[:self.TOP].copy()
        self.top_fit = np.zeros(len(self.top))
        self.mut_rate, self.sigma = 0.1, 0.25

    @property
    def pop(self):
        return self.genomes.shape[0]

    def resize(self, pop):
        if pop < self.pop:
            self.genomes = self.genomes[:pop]
        elif pop > self.pop:
            extra = self.genomes[self.rng.integers(0, self.pop, pop - self.pop)]
            self.genomes = np.concatenate([self.genomes, self._mutate(extra.copy())])

    def _mutate(self, g):
        mask = self.rng.random(g.shape) < self.mut_rate
        g += mask * self.rng.normal(0, self.sigma, g.shape).astype(np.float32)
        return g

    def step(self, xp=np):
        fit = evaluate(self.body, self.task, self.genomes, self.sizes, xp, WORLDS[self.world][1])
        order = np.argsort(-fit)
        best = float(fit[order[0]])
        self.history.append((best, float(np.mean(fit))))
        self.top = self.genomes[order[:self.TOP]].copy()
        self.top_fit = fit[order[:self.TOP]].copy()
        if best > self.best_fit:
            self.best_fit, self.best_genome = best, self.genomes[order[0]].copy()
        self.genomes = self._breed(order)
        self.gen += 1
        return {"gen": self.gen, "best": best, "mean": self.history[-1][1], "best_ever": self.best_fit}

    def _breed(self, order):
        n, g = self.pop, self.genomes
        n_elite = max(1, n // 20)
        pool = order[:max(2, n // 2)]
        kids = n - n_elite
        # tournament of 3 from the better half: the lowest rank wins
        pick = lambda: pool[self.rng.integers(0, len(pool), (kids, 3)).min(1)]
        a, b = g[pick()], g[pick()]
        cross = (self.rng.random((kids, 1)) < 0.5) & (self.rng.random(a.shape) < 0.5)
        child = np.where(cross, b, a)
        return np.concatenate([g[order[:n_elite]], self._mutate(child)]).astype(np.float32)

    # saving
    def state(self):
        return {"genomes": self.genomes, "gen": self.gen, "history": np.array(self.history, float).reshape(-1, 2),
                "best_fit": self.best_fit, "best_genome": self.best_genome, "top": self.top,
                "top_fit": self.top_fit, "sizes": np.array(self.sizes), "task": self.task.key,
                "world": self.world, "shape": self.shape,
                "body": json.dumps(self.body.to_dict())}

    def save(self, path):
        np.savez(path + ".tmp.npz", **self.state())
        import os
        os.replace(path + ".tmp.npz", path)

    @classmethod
    def load(cls, path, body, task, pop, hidden=HIDDEN, world="earth", shape=False):
        d = np.load(path)
        if json.loads(str(d["body"])) != body.to_dict() or str(d["task"]) != task.key:
            raise ValueError("saved evolution is for a different body or task")
        saved_world = str(d["world"]) if "world" in d else "earth"          # saves from before v0.8
        saved_shape = bool(d["shape"]) if "shape" in d else False
        if saved_world != world or saved_shape != bool(shape):
            raise ValueError("saved evolution is for a different world or body setting")
        if [int(s) for s in d["sizes"]] != layer_sizes(body, hidden):
            raise ValueError("saved evolution has a different brain size")
        e = cls(body, task, pop, hidden=hidden, world=world, shape=shape)
        e.genomes, e.gen = d["genomes"].astype(np.float32), int(d["gen"])
        e.history = [tuple(map(float, r)) for r in d["history"]]
        e.best_fit, e.best_genome = float(d["best_fit"]), d["best_genome"].astype(np.float32)
        e.top, e.top_fit = d["top"].astype(np.float32), d["top_fit"]
        e.resize(pop)
        return e
