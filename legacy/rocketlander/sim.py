"""2D rocket landing simulator. Pure numpy so the .exe stays small.

Coordinates: metres, x to the right, y up. The world is W wide and H tall.
Rocket angle 0 means upright, positive means tilted counter-clockwise.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np

W, H = 20.0, 30.0          # world size at map size 1; Settings can make it bigger with set_map_size
MAP = 1.0                  # map size: how many times wider and taller than 20 x 30 m
MAP_SIZES = (1.0, 1.5, 2.0, 3.0)
G = 9.8
MAX_THRUST = 18.0          # m/s^2 at full throttle
MAX_GIMBAL = 0.15          # radians
DT = 1.0 / 30.0
SUBSTEPS = 2
MAX_STEPS = 500            # flight time limit; Settings can change it with set_max_steps
FLIGHT_STEPS = (300, 500, 750, 1000, 1500, 2000)   # the choices Settings offers (10 s to about a minute)
ANG_DAMP = 0.6


def set_max_steps(n):
    """Change the flight time limit for this process (each training process sets its own)."""
    global MAX_STEPS
    MAX_STEPS = int(n)


def set_map_size(m):
    """Make the world m times wider and taller (each process sets its own, before building any levels)."""
    global MAP, W, H, BOUNDS
    MAP = float(m)
    W, H = 20.0 * MAP, 30.0 * MAP
    BOUNDS = _bounds()


def flight_steps():
    """Flight time limit in steps: the Settings limit, stretched to match how far there is to fly."""
    return int(MAX_STEPS * MAP)


MAX_SPIN_ACCEL = 4.0       # rad/s^2 at full throttle and full gimbal
RCS_ACCEL = 1.5            # m/s^2 sideways from the side thrusters at full push
RCS_SPIN = 2.0             # rad/s^2 they add, since they sit up by the nose
RCS_FUEL = 0.25            # fuel they burn at full push, compared to the main engine at full throttle
ACT_DIM = 3                # throttle, engine angle, side thrusters

LEG_TIPS = np.array([[-0.6, -1.15], [0.6, -1.15]])
BODY_PTS = np.array([[0.0, 1.0], [-0.25, 0.5], [0.25, 0.5], [-0.25, -0.9], [0.25, -0.9],
                     [-0.6, -1.15], [0.6, -1.15]])
LAND_HEIGHT = 1.15         # centre of mass height above the pad when standing on it

PAD_THICK = 0.3
N_RAYS = 16
RAY_MAX = 12.0
K_OBS = 4
GRID = 0.5
MARGIN_X, MARGIN_Y = 0.8, 1.2
BLOCK_MARGIN_X, BLOCK_MARGIN_Y = 1.4, 2.0   # blocks get a wider berth than the pad: routes hugging corners clip the legs

SAFE_VX, SAFE_VY, SAFE_ANGLE, SAFE_SPIN = 1.5, 3.0, 0.3, 1.2
SOFT_BONUS = 40.0          # extra landing reward for touching down slowly, level and without drifting
PATH_COST = 0.3           # per metre flown that doesn't bring the rocket closer along its route (arcs, detours)
SMOOTH_COST = 0.03        # per step, for each full swing of throttle, engine angle or side thrusters since the last step
SPIN_COST = 0.05          # per step, per rad/s of spin, so wobbling while hovering keeps costing
PATH_SLACK = 0.9          # route distances are measured on a grid, so straight flight shows about 90% as progress
FUEL_BONUS = 30.0          # extra landing reward for fuel left over, on levels with a fuel limit
CP_RADIUS = 2.0            # how close the rocket's centre must get to a checkpoint to tick it off
CP_BONUS = 50.0            # reward for ticking off the checkpoint
WORLDS = {"Moon": 1.6, "Mars": 3.7, "Earth": G, "Heavy": 15.0}


def wind_at(lv, t, xp=np):
    """Wind (m/s^2) and how fast it's changing at time t. Base wind, a slow swing, and gusts made of two
    faster waves (deterministic, so a replay of the same level blows the same way)."""
    k = 2 * np.pi / lv.wind_period
    a1, a2 = 2.3 * t + 3 * lv.wind_phase, 5.9 * t + 5 * lv.wind_phase
    w = (lv.wind + lv.wind_amp * xp.sin(k * t + lv.wind_phase)
         + lv.gust * (0.6 * xp.sin(a1) + 0.4 * xp.sin(a2)))
    dw = lv.wind_amp * k * xp.cos(k * t + lv.wind_phase) + lv.gust * (1.38 * xp.cos(a1) + 2.36 * xp.cos(a2))
    return w, dw


def bob_at(lv, t, xp=np):
    """Sea barge: how far the pad has bobbed up and its vertical speed at time t."""
    k = 2 * np.pi / lv.bob_period
    return lv.bob_amp * xp.sin(k * t + lv.bob_phase), lv.bob_amp * k * xp.cos(k * t + lv.bob_phase)


def engine_out(lv, t):
    """Engine failure at time t: (main engine out, side thrusters out). Works on one level or a batch."""
    on = (lv.fail_for > 0) & (t >= lv.fail_at) & (t < lv.fail_at + lv.fail_for)
    return on & (lv.fail_part == 1), on & (lv.fail_part == 2)


def softness(vy, vx_rel, angle):
    """0 at the edge of what counts as a landing, 1 for a perfect feather-light touchdown."""
    return (0.6 * (1 - abs(vy) / SAFE_VY) + 0.2 * (1 - abs(vx_rel) / SAFE_VX)
            + 0.2 * (1 - abs(angle) / SAFE_ANGLE))

NEW_INPUTS = 4             # added since 0.8.8 (engine out, side thrusters out, checkpoints left, engine power); older brains get zero weights
OBS_DIM = 8 + 5 + 3 + 4 + N_RAYS + 4 * K_OBS + NEW_INPUTS

def _bounds():
    return np.array([[-5, -5, 0, H + 5], [W, -5, W + 5, H + 5],
                     [-5, -5, W + 5, 0], [-5, H, W + 5, H + 5]], dtype=float)


BOUNDS = _bounds()


@dataclass
class Level:
    """Everything that describes a layout. Obstacles are rects (x0, y0, x1, y1)."""
    pad_x: float = 10.0          # pad centre x
    pad_top: float = 2.0         # pad top surface y
    pad_w: float = 4.0
    pad_vx: float = 0.0          # pad horizontal speed (bounces between pad_range)
    pad_range: tuple = field(default_factory=lambda: (2.0, W - 2.0))
    obstacles: list = field(default_factory=list)
    wind: float = 0.0            # horizontal acceleration m/s^2 (the average, see wind_at)
    wind_amp: float = 0.0        # how far the wind swings either side of that
    wind_period: float = 8.0     # seconds for one full swing
    wind_phase: float = 0.0
    gust: float = 0.0            # strength of gusts on top
    gravity: float = G
    fuel: float = 0.0            # throttle-seconds in the tank; 0 means no limit
    bob_amp: float = 0.0         # sea barge: how far the pad bobs up and down
    bob_period: float = 4.0
    bob_phase: float = 0.0
    pad_dy: float = 0.0          # current bob (set while flying)
    spawn: tuple = (10.0, 26.0)
    spawn_v: tuple = (0.0, 0.0)
    spawn_angle: float = 0.0
    checkpoint: tuple | None = None   # (x, y) to fly through before the pad counts (the Moon mission)
    moon: tuple | None = None         # the Moon's rect (also in obstacles), so the app can draw it round
    time_mult: float = 1.0       # longer flight limit for long trips
    fail_at: float = 0.0         # engine failure: when it starts (seconds),
    fail_for: float = 0.0        # how long it lasts (0 = no failure),
    fail_part: int = 0           # and what fails: 1 main engine, 2 side thrusters
    thrust: float = 1.0          # engine power compared to normal (the weak engine curveball)
    leak: float = 0.0            # fuel leaking out of the tank, throttle-seconds per second
    spawn_w: float = 0.0         # spin at the start (the tumbling start curveball)
    tumble: bool = False         # every start on this layout tumbles (kept through respawns)
    switch_at: float = 0.0       # mid-flight switch: when it happens (seconds, 0 = never),
    switch_kind: int = 0         # what switches: 1 pad moves to (switch_x, switch_y), 2 gravity becomes switch_x,
    switch_x: float = 0.0        # 3 wind becomes switch_x
    switch_y: float = 0.0
    twist: str = ""              # what's extra hard about this flight, for the app to show
    name: str = ""

    def pad_rect(self):
        top = self.pad_top + self.pad_dy
        return (self.pad_x - self.pad_w / 2, top - PAD_THICK, self.pad_x + self.pad_w / 2, top)


@functools.cache
def _lines(ny, nx):
    """Index maps that line up every column, row and both diagonals of an (ny, nx) grid along axis 0 (-1 = off grid)."""
    flat = np.arange(ny * nx).reshape(ny, nx)
    y, c = np.indices((ny, nx + ny - 1))
    diag = lambda x: np.where((x >= 0) & (x < nx), y * nx + x, -1)
    return flat, flat.T, diag(c - (ny - 1) + y), diag(c - y)   # down, right, down-right, down-left


def _sweep(d, idx, c, rev):
    """Relax whole straight lines at once: d[i] = min over k <= i of d[k] + (c[i] - c[k]), c = running edge cost.
    d is the flat grid plus one last inf cell, which the off-grid (-1) entries of idx point at."""
    v = d[idx][::-1] if rev else d[idx]
    v = np.minimum(v, np.minimum.accumulate(v - c, axis=0) + c)
    d[idx] = v[::-1] if rev else v
    d[-1] = np.inf


class RouteMap:
    """Shortest route distance to the pad around obstacles (a cost-weighted distance field)."""

    def __init__(self, x0=0.0, width=None):
        self.x0 = x0
        self.ny, self.nx = int(H / GRID), int((width or W) / GRID)
        ys = (np.arange(self.ny) + 0.5) * GRID
        xs = x0 + (np.arange(self.nx) + 0.5) * GRID
        self.cx, self.cy = np.meshgrid(xs, ys, copy=False)   # read-only views, no grid-sized copies
        self.dist = None
        self.key = None
        self.cache = {}       # a moving pad keeps revisiting the same spots

    def build(self, level: Level, solids: np.ndarray, goal=None):
        """Route to the pad, or to goal (x, y) instead when given (a checkpoint)."""
        key = (round(level.pad_x * 2) / 2, level.pad_top, level.pad_w, solids[:-1].tobytes(), goal)  # last row is the pad
        if key == self.key:
            return
        self.key = key
        if key in self.cache:
            self.dist, self.dir = self.cache[key]
            return
        if level.pad_vx and len(solids) == 1 and goal is None:
            # moving pad, no blocks: the map just slides with the pad, so cut it out of one wide map
            nx = self.nx
            tkey = (level.pad_top, level.pad_w)
            if tkey not in self.cache:
                wide = RouteMap(x0=-W, width=3 * W)
                centred = Level(pad_x=W / 2, pad_top=level.pad_top, pad_w=level.pad_w)
                wide.build(centred, np.array([centred.pad_rect()]))
                self.cache[tkey] = wide
            wide = self.cache[tkey]
            s = int(round((round(level.pad_x * 2) / 2 - W / 2) / GRID))
            self.dist = wide.dist[:, nx - s:2 * nx - s]
            self.dir = wide.dir[:, nx - s:2 * nx - s]
            return
        pad_x = level.pad_x
        if level.pad_vx:   # moving pad: build for its half-metre slot so every rocket in that slot gets the same map
            pad_x = key[0]
            solids = solids.copy()
            solids[-1, [0, 2]] = pad_x - level.pad_w / 2, pad_x + level.pad_w / 2
        cost = np.ones((self.ny, self.nx))
        for k, (x0, y0, x1, y1) in enumerate(solids):
            mx, my = (MARGIN_X, MARGIN_Y) if k == len(solids) - 1 else (BLOCK_MARGIN_X, BLOCK_MARGIN_Y)
            near = ((self.cx > x0 - mx) & (self.cx < x1 + mx) &
                    (self.cy > y0 - my) & (self.cy < y1 + my))
            cost[near] = np.maximum(cost[near], 4.0)
            inside = (self.cx > x0) & (self.cx < x1) & (self.cy > y0) & (self.cy < y1)
            cost[inside] = 1000.0
        d = np.full((self.ny, self.nx), np.inf)
        ty = min(int((level.pad_top + LAND_HEIGHT) / GRID), self.ny - 1)
        x0 = pad_x - level.pad_w / 2 + 0.4
        x1 = pad_x + level.pad_w / 2 - 0.4
        cols = np.where((self.cx[0] >= x0) & (self.cx[0] <= x1))[0]
        if len(cols) == 0:
            cols = [min(max(int((pad_x - self.x0) / GRID), 0), self.nx - 1)]
        if goal is not None:
            d[np.hypot(self.cx - goal[0], self.cy - goal[1]) < CP_RADIUS] = 0.0
        else:
            d[ty, cols] = 0.0
        ny, nx = self.ny, self.nx
        cp = np.pad(cost, 1, constant_values=1000.0)
        shifts = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                  (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        edges = [(1 + dy, 1 + dx, step * GRID * (cost + cp[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]) / 2)
                 for dy, dx, step in shifts]
        dp = np.pad(d, 1, constant_values=np.inf)
        inner = dp[1:-1, 1:-1]
        # each line is relaxed end to end in one go, both ways; a few rounds settle the routes that turn
        flat = np.append(d.ravel(), np.inf)
        w = [np.append(e[2].ravel(), 0.0) for e in edges]
        runs = []
        for idx, f, r in zip(_lines(ny, nx), (0, 2, 4, 5), (1, 3, 7, 6)):
            runs += [(idx, w[f][idx].cumsum(0), False), (idx, w[r][idx][::-1].cumsum(0), True)]
        for _ in range(4 * (nx + ny)):
            before = flat.copy()
            for run in runs:
                _sweep(flat, *run)
            with np.errstate(invalid="ignore"):
                if not (before - flat > 1e-9).any():    # running sums can wobble the last bit, so not exact equality
                    break
        d = flat[:-1].reshape(ny, nx)
        inner[...] = d
        # route arrow: follow the cheapest next cell a few steps ahead and point at it
        cands = np.stack([dp[oy:oy + ny, ox:ox + nx] + wgt for oy, ox, wgt in edges])
        best = np.argmin(cands.round(6), axis=0)   # rounded so equally short ways tie however the sums ran
        offs = np.array([(dy, dx) for dy, dx, _ in shifts])
        iy, ix = np.indices((ny, nx))
        par_y = np.clip(iy + offs[best, 0], 0, ny - 1)
        par_x = np.clip(ix + offs[best, 1], 0, nx - 1)
        at_goal = d <= 0
        par_y[at_goal], par_x[at_goal] = iy[at_goal], ix[at_goal]
        wy, wx = iy, ix
        for _ in range(6):
            wy, wx = par_y[wy, wx], par_x[wy, wx]
        vx = self.cx[wy, wx] - self.cx
        vy = self.cy[wy, wx] - self.cy
        n = np.hypot(vx, vy)
        vx = np.where(n > 0, vx / np.maximum(n, 1e-9), 0.0)
        vy = np.where(n > 0, vy / np.maximum(n, 1e-9), -1.0)
        self.dir = np.stack([vx, vy], axis=-1).astype(np.float32)   # float32 halves the memory of every kept map
        d[~np.isfinite(d)] = d[np.isfinite(d)].max() + 50
        self.dist = d.astype(np.float32)
        if len(self.cache) > 16:
            self.cache.clear()
        self.cache[key] = (self.dist, self.dir)

    def query(self, x, y):
        fx = min(max(x / GRID - 0.5, 0), self.nx - 1.001)
        fy = min(max(y / GRID - 0.5, 0), self.ny - 1.001)
        j, i = int(fx), int(fy)
        tx, ty = fx - j, fy - i
        d = self.dist[i:i + 2, j:j + 2].astype(float)    # float64 maths like the batch sim, not float32
        val = ((1 - tx) * (1 - ty) * d[0, 0] + tx * (1 - ty) * d[0, 1] +
               (1 - tx) * ty * d[1, 0] + tx * ty * d[1, 1])
        di = self.dir[int(round(fy)), int(round(fx))]
        return float(val), float(di[0]), float(di[1])


def ray_distances(ox, oy, rects):
    ang = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    dx, dy = np.cos(ang)[:, None], np.sin(ang)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ix = np.where(np.abs(dx) < 1e-9, 1e9, 1.0 / dx)
        iy = np.where(np.abs(dy) < 1e-9, 1e9, 1.0 / dy)
        tx1, tx2 = (rects[:, 0] - ox) * ix, (rects[:, 2] - ox) * ix
        ty1, ty2 = (rects[:, 1] - oy) * iy, (rects[:, 3] - oy) * iy
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    hit = tmax >= np.maximum(tmin, 0)
    t = np.where(hit, np.maximum(tmin, 0), RAY_MAX)
    return np.minimum(t.min(axis=1), RAY_MAX)


class Rocket:
    """One rocket flying in one level."""

    def __init__(self, level: Level, route: RouteMap | None = None):
        self.level = level
        self.route = route or RouteMap()
        self.reset()

    # ---- setup -------------------------------------------------------
    def reset(self):
        lv = self.level
        self.x, self.y = lv.spawn
        self.vx, self.vy = lv.spawn_v
        self.a, self.w = lv.spawn_angle, lv.spawn_w
        self.throttle, self.gimbal, self.rcs = 0.0, 0.0, 0.0
        self.steps = 0
        self.done = False
        self.result = None     # "landed", "crashed", "timeout"
        self.fuel_used = 0.0
        self.cp_left = int(lv.checkpoint is not None)
        lv.pad_dy = float(bob_at(lv, 0.0)[0])
        self.refresh_level()
        self.phi, self.route_d = self.potential()

    def refresh_level(self):
        """Call after changing the level (moving the pad, adding obstacles)."""
        lv = self.level
        self.obs_rects = np.array(lv.obstacles, dtype=float).reshape(-1, 4)
        self.pad = np.array([lv.pad_rect()])
        self.solids = np.vstack([self.obs_rects, self.pad])
        self.all_rects = np.vstack([BOUNDS, self.solids])
        self.route.build(lv, self.solids, self.goal())

    def goal(self):
        return self.level.checkpoint if self.cp_left else None

    # ---- physics -----------------------------------------------------
    def body_points(self, pts):
        c, s = math.cos(self.a), math.sin(self.a)
        return np.stack([self.x + c * pts[:, 0] - s * pts[:, 1],
                         self.y + s * pts[:, 0] + c * pts[:, 1]], axis=1)

    def step(self, action):
        if self.done:
            return 0.0
        thr = float(np.clip((action[0] + 1) / 2, 0, 1))
        gim = float(np.clip(action[1], -1, 1)) * MAX_GIMBAL
        rcs = float(np.clip(action[2], -1, 1)) if len(action) > 2 else 0.0   # brains from before 0.9 have no side thrusters
        lv = self.level
        main_out, side_out = engine_out(lv, self.steps * DT)
        thr, rcs = (0.0 if main_out else thr), (0.0 if side_out else rcs)
        if lv.fuel:
            left = max(lv.fuel - self.fuel_used, 0.0)
            thr = min(thr, left / DT)
            rcs = rcs if left - thr * DT > 0 else 0.0
        jerk = abs(thr - self.throttle) + abs(gim - self.gimbal) / MAX_GIMBAL + abs(rcs - self.rcs)
        self.throttle, self.gimbal, self.rcs = thr, gim, rcs
        wind = float(wind_at(lv, self.steps * DT)[0])
        h = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            T = thr * MAX_THRUST * lv.thrust
            S = rcs * RCS_ACCEL    # pushes along the rocket's own sideways axis
            ax = -T * math.sin(self.a + gim) + S * math.cos(self.a) + wind
            ay = T * math.cos(self.a + gim) + S * math.sin(self.a) - lv.gravity
            alpha = (-thr * math.sin(gim) / math.sin(MAX_GIMBAL) * MAX_SPIN_ACCEL - rcs * RCS_SPIN
                     - ANG_DAMP * self.w)
            self.vx += ax * h
            self.vy += ay * h
            self.w += alpha * h
            self.x += self.vx * h
            self.y += self.vy * h
            self.a += self.w * h
        self.a = (self.a + math.pi) % (2 * math.pi) - math.pi
        self.fuel_used += (thr + RCS_FUEL * abs(rcs) + lv.leak) * DT
        # moving pad
        if lv.pad_vx:
            lv.pad_x += lv.pad_vx * DT
            lo, hi = lv.pad_range
            if lv.pad_x - lv.pad_w / 2 < lo or lv.pad_x + lv.pad_w / 2 > hi:
                lv.pad_vx = -lv.pad_vx
                lv.pad_x = min(max(lv.pad_x, lo + lv.pad_w / 2), hi - lv.pad_w / 2)
            self.pad[0] = lv.pad_rect()
            self.solids[-1] = self.pad[0]
            self.all_rects[-1] = self.pad[0]
            self.route.build(lv, self.solids, self.goal())
        if lv.bob_amp:
            lv.pad_dy = float(bob_at(lv, (self.steps + 1) * DT)[0])
            self.pad[0] = lv.pad_rect()
            self.solids[-1] = self.pad[0]
            self.all_rects[-1] = self.pad[0]
        self.steps += 1
        switched = bool(lv.switch_at) and (self.steps - 1) * DT < lv.switch_at <= self.steps * DT
        if switched:
            self.switch()
        reward = -0.05 * thr - 0.02 * abs(rcs) - 0.03 - SMOOTH_COST * jerk - SPIN_COST * abs(self.w)
        self._check_contacts()
        if self.done:
            if self.result == "landed":
                reward += 100.0 + 20.0 * (1 - abs(self.x - lv.pad_x) / (lv.pad_w / 2)) + self.soft_bonus
                if lv.fuel:
                    reward += FUEL_BONUS * max(lv.fuel - self.fuel_used, 0.0) / lv.fuel
            else:
                reward -= 80.0
            return reward
        if self.steps >= flight_steps() * lv.time_mult:
            self.done, self.result = True, "timeout"
            return reward - 80.0
        if self.cp_left and math.hypot(self.x - lv.checkpoint[0], self.y - lv.checkpoint[1]) < CP_RADIUS:
            self.cp_left = 0           # now head for the pad; restart the shaping from the new route
            self.route.build(lv, self.solids)
            self.phi, self.route_d = self.potential()
            return reward + CP_BONUS
        if switched:                   # new goal or new physics: restart the shaping from here
            self.phi, self.route_d = self.potential()
            return reward
        phi, d = self.potential()
        moved = math.hypot(self.vx, self.vy) * DT
        reward += phi - self.phi - PATH_COST * min(max(PATH_SLACK * moved - (self.route_d - d), 0.0), moved)
        self.phi, self.route_d = phi, d
        return reward

    def switch(self):
        """The mid-flight switch: the pad jumps somewhere else, or gravity or the wind changes."""
        lv = self.level
        if lv.switch_kind == 1:
            lv.pad_x, lv.pad_top = lv.switch_x, lv.switch_y
            self.refresh_level()
        elif lv.switch_kind == 2:
            lv.gravity = lv.switch_x
        elif lv.switch_kind == 3:
            lv.wind = lv.switch_x

    def potential(self):
        d, _, _ = self.route.query(self.x, self.y)
        near = 0.0 if self.cp_left else math.exp(-d / 4.0)   # only slow down for the pad, not the checkpoint
        vrel = math.hypot(self.vx - self.level.pad_vx, self.vy - self.pad_vy())
        danger = max(0.0, 2.5 - self.clearance())
        return (-1.0 * d - (0.3 + 2.5 * near) * vrel - 4.0 * abs(self.a) - 0.5 * abs(self.w)
                - 3.0 * danger), d

    def pad_vy(self):
        return float(bob_at(self.level, self.steps * DT)[1]) if self.level.bob_amp else 0.0

    def clearance(self):
        """Distance from the rocket's centre to the nearest block or side wall (not the pad or floor)."""
        c = min(self.x, W - self.x, H - self.y)
        if len(self.obs_rects):
            r = self.obs_rects
            qx = np.clip(self.x, r[:, 0], r[:, 2])
            qy = np.clip(self.y, r[:, 1], r[:, 3])
            c = min(c, float(np.hypot(qx - self.x, qy - self.y).min()))
        return c - 0.6

    def _check_contacts(self):
        pts = self.body_points(BODY_PTS)
        r = self.all_rects
        inside = ((pts[:, None, 0] > r[None, :, 0]) & (pts[:, None, 0] < r[None, :, 2]) &
                  (pts[:, None, 1] > r[None, :, 1]) & (pts[:, None, 1] < r[None, :, 3]))
        if not inside.any():
            return
        pad_hit = inside[:, -1]
        other_hit = inside[:, :-1].any()
        if other_hit:
            self.done, self.result = True, "crashed"
            return
        # only the pad was touched: did we land?
        lv = self.level
        legs = self.body_points(LEG_TIPS)
        px0, _, px1, _ = lv.pad_rect()
        legs_on = (legs[:, 0] >= px0).all() and (legs[:, 0] <= px1).all()
        only_legs = not pad_hit[:5].any()
        vy = self.vy - self.pad_vy()
        soft = (abs(self.vx - lv.pad_vx) < SAFE_VX and vy > -SAFE_VY and
                abs(self.a) < SAFE_ANGLE and abs(self.w) < SAFE_SPIN)
        self.done = True
        self.result = "landed" if (legs_on and only_legs and soft and not self.cp_left) else "crashed"
        if self.result == "landed":
            self.soft_bonus = SOFT_BONUS * softness(vy, self.vx - lv.pad_vx, self.a)
            self.y = lv.pad_top + lv.pad_dy + LAND_HEIGHT
            self.vx = self.vy = self.w = 0.0
            self.a = 0.0

    # ---- what the AI sees -------------------------------------------
    def observe(self):
        lv = self.level
        d, gx, gy = self.route.query(self.x, self.y)
        rays = ray_distances(self.x, self.y, self.all_rects) / RAY_MAX
        wind, dwind = wind_at(lv, self.steps * DT)
        fuel = max(lv.fuel - self.fuel_used, 0.0) / lv.fuel if lv.fuel else 1.0
        tx, ty = lv.checkpoint if self.cp_left else (lv.pad_x, lv.pad_top + lv.pad_dy + LAND_HEIGHT)
        o = [self.vx / 10, self.vy / 10, math.sin(self.a), math.cos(self.a), self.w / 3,
             self.x / W * 2 - 1, self.y / H * 2 - 1, wind / 3,
             (tx - self.x) / 10, (ty - self.y) / 10,
             lv.pad_vx / 3, lv.pad_w / 4, (self.vx - lv.pad_vx) / 10,
             gx, gy, min(d, 150) / 30,
             dwind / 3, lv.gravity / 10, fuel, self.pad_vy()]
        o.extend(rays.tolist())
        feats = np.zeros((K_OBS, 4))
        if len(self.obs_rects):
            r = self.obs_rects
            qx = np.clip(self.x, r[:, 0], r[:, 2])
            qy = np.clip(self.y, r[:, 1], r[:, 3])
            dist = np.hypot(qx - self.x, qy - self.y)
            for k, idx in enumerate(np.argsort(dist)[:K_OBS]):
                x0, y0, x1, y1 = r[idx]
                feats[k] = [((x0 + x1) / 2 - self.x) / 10, ((y0 + y1) / 2 - self.y) / 10,
                            (x1 - x0) / 20, (y1 - y0) / 20]
        o.extend(feats.ravel().tolist())
        o.extend([float(f) for f in engine_out(lv, self.steps * DT)] + [self.cp_left, (lv.thrust - 1) * 2])
        return np.clip(np.array(o, dtype=np.float32), -5, 5)
