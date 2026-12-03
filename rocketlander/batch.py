"""Many rockets stepped at once with numpy arrays, for fast training.

Same rules as sim.Rocket (tests/test_batch.py checks they match step for step).
The app keeps using sim.Rocket; training uses this.
"""
from __future__ import annotations

import numpy as np

from .sim import (ANG_DAMP, BODY_PTS, BOUNDS, DT, G, GRID, H, K_OBS, LAND_HEIGHT, LEG_TIPS,
                  MAX_GIMBAL, MAX_SPIN_ACCEL, MAX_STEPS, MAX_THRUST, N_RAYS, OBS_DIM, PAD_THICK,
                  RAY_MAX, SAFE_ANGLE, SAFE_SPIN, SAFE_VX, SAFE_VY, SUBSTEPS, W, Level, RouteMap)

K_MAX = 6                                   # most blocks any level has, plus slack
FAR = np.array([1e6, 1e6, 1e6 + 1, 1e6 + 1])  # filler for unused block slots
RAY_ANG = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
RAY_DX, RAY_DY = np.cos(RAY_ANG), np.sin(RAY_ANG)
with np.errstate(divide="ignore"):
    RAY_IX = np.where(np.abs(RAY_DX) < 1e-9, 1e9, 1.0 / RAY_DX)
    RAY_IY = np.where(np.abs(RAY_DY) < 1e-9, 1e9, 1.0 / RAY_DY)

NONE, LANDED, CRASHED, TIMEOUT = 0, 1, 2, 3
RESULT_NAMES = {LANDED: "landed", CRASHED: "crashed", TIMEOUT: "timeout"}


class BatchSim:
    def __init__(self, n):
        self.n = n
        self.levels: list[Level | None] = [None] * n
        self.routes = [RouteMap() for _ in range(n)]
        z = lambda: np.zeros(n)
        self.x, self.y, self.vx, self.vy, self.a, self.w = z(), z(), z(), z(), z(), z()
        self.thr, self.gim, self.phi = z(), z(), z()
        self.wind, self.pad_x, self.pad_top, self.pad_w, self.pad_vx = z(), z(), z(), z(), z()
        self.pad_lo, self.pad_hi = z(), z()
        self.steps = np.zeros(n, dtype=int)
        self.blocks = np.tile(FAR, (n, K_MAX, 1))
        self.valid = np.zeros((n, K_MAX), dtype=bool)
        ny, nx = self.routes[0].ny, self.routes[0].nx
        self.dist = np.zeros((n, ny, nx))
        self.dir = np.zeros((n, ny, nx, 2))
        self.idx = np.arange(n)

    # ---------------------------------------------------------------- levels
    def pad_rects(self):
        return np.stack([self.pad_x - self.pad_w / 2, self.pad_top - PAD_THICK,
                         self.pad_x + self.pad_w / 2, self.pad_top], axis=1)

    def all_rects(self):
        """(n, 4 + K_MAX + 1, 4): world bounds, blocks, pad last."""
        return np.concatenate([np.broadcast_to(BOUNDS, (self.n, 4, 4)), self.blocks,
                               self.pad_rects()[:, None]], axis=1)

    def _route(self, i):
        lv = self.levels[i]
        r = self.routes[i]
        solids = np.vstack([np.array(lv.obstacles, dtype=float).reshape(-1, 4), [lv.pad_rect()]])
        r.build(lv, solids)
        self.dist[i], self.dir[i] = r.dist, r.dir   # always copy: a route map can be shared between rockets

    def set_level(self, i, lv: Level, route: RouteMap | None = None):
        """Put a fresh rocket in env i on level lv. Pass the layout's route map to reuse it."""
        if len(lv.obstacles) > K_MAX:
            raise ValueError(f"at most {K_MAX} blocks per level")
        self.levels[i] = lv
        self.routes[i] = route if route is not None else RouteMap()
        self.x[i], self.y[i] = lv.spawn
        self.vx[i], self.vy[i] = lv.spawn_v
        self.a[i], self.w[i] = lv.spawn_angle, 0.0
        self.thr[i] = self.gim[i] = 0.0
        self.steps[i] = 0
        self.wind[i], self.pad_x[i], self.pad_top[i] = lv.wind, lv.pad_x, lv.pad_top
        self.pad_w[i], self.pad_vx[i] = lv.pad_w, lv.pad_vx
        self.pad_lo[i], self.pad_hi[i] = lv.pad_range
        self.blocks[i] = FAR
        self.valid[i] = False
        k = len(lv.obstacles)
        if k:
            self.blocks[i, :k] = lv.obstacles
            self.valid[i, :k] = True
        self._route(i)
        self.phi[i] = self.potential()[i]

    # ---------------------------------------------------------------- helpers
    def route_query(self):
        ny, nx = self.dist.shape[1:]
        fx = np.clip(self.x / GRID - 0.5, 0, nx - 1.001)
        fy = np.clip(self.y / GRID - 0.5, 0, ny - 1.001)
        j, i = fx.astype(int), fy.astype(int)
        tx, ty = fx - j, fy - i
        d, k = self.dist, self.idx
        val = ((1 - tx) * (1 - ty) * d[k, i, j] + tx * (1 - ty) * d[k, i, j + 1] +
               (1 - tx) * ty * d[k, i + 1, j] + tx * ty * d[k, i + 1, j + 1])
        di = self.dir[k, np.round(fy).astype(int), np.round(fx).astype(int)]
        return val, di[:, 0], di[:, 1]

    def block_dist(self):
        b = self.blocks
        qx = np.clip(self.x[:, None], b[:, :, 0], b[:, :, 2])
        qy = np.clip(self.y[:, None], b[:, :, 1], b[:, :, 3])
        return np.hypot(qx - self.x[:, None], qy - self.y[:, None])

    def clearance(self):
        c = np.minimum(np.minimum(self.x, W - self.x), H - self.y)
        return np.minimum(c, self.block_dist().min(axis=1)) - 0.6

    def potential(self):
        d, _, _ = self.route_query()
        near = np.exp(-d / 4.0)
        vrel = np.hypot(self.vx - self.pad_vx, self.vy)
        danger = np.maximum(0.0, 2.5 - self.clearance())
        return (-1.0 * d - (0.3 + 2.5 * near) * vrel - 4.0 * np.abs(self.a) - 0.5 * np.abs(self.w)
                - 3.0 * danger)

    def body_points(self, pts):
        c, s = np.cos(self.a)[:, None], np.sin(self.a)[:, None]
        return np.stack([self.x[:, None] + c * pts[:, 0] - s * pts[:, 1],
                         self.y[:, None] + s * pts[:, 0] + c * pts[:, 1]], axis=2)

    def rays(self, rects):
        ox, oy = self.x[:, None, None], self.y[:, None, None]
        r = rects[:, None, :, :]
        ix, iy = RAY_IX[None, :, None], RAY_IY[None, :, None]
        tx1, tx2 = (r[..., 0] - ox) * ix, (r[..., 2] - ox) * ix
        ty1, ty2 = (r[..., 1] - oy) * iy, (r[..., 3] - oy) * iy
        tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        hit = tmax >= np.maximum(tmin, 0)
        t = np.where(hit, np.maximum(tmin, 0), RAY_MAX)
        return np.minimum(t.min(axis=2), RAY_MAX)

    # ---------------------------------------------------------------- step
    def step(self, actions):
        """Advance every rocket one step. Returns (rewards, results); results are NONE/LANDED/CRASHED/TIMEOUT.
        Rockets with a result must be given a new level (set_level) before the next step."""
        thr = np.clip((actions[:, 0] + 1) / 2, 0, 1)
        gim = np.clip(actions[:, 1], -1, 1) * MAX_GIMBAL
        self.thr, self.gim = thr, gim
        h = DT / SUBSTEPS
        spin = -thr * np.sin(gim) / np.sin(MAX_GIMBAL) * MAX_SPIN_ACCEL
        for _ in range(SUBSTEPS):
            T = thr * MAX_THRUST
            ax = -T * np.sin(self.a + gim) + self.wind
            ay = T * np.cos(self.a + gim) - G
            alpha = spin - ANG_DAMP * self.w
            self.vx += ax * h
            self.vy += ay * h
            self.w += alpha * h
            self.x += self.vx * h
            self.y += self.vy * h
            self.a += self.w * h
        self.a = (self.a + np.pi) % (2 * np.pi) - np.pi

        moving = np.nonzero(self.pad_vx)[0]
        if len(moving):
            m = moving
            self.pad_x[m] += self.pad_vx[m] * DT
            half = self.pad_w[m] / 2
            bounce = (self.pad_x[m] - half < self.pad_lo[m]) | (self.pad_x[m] + half > self.pad_hi[m])
            b = m[bounce]
            self.pad_vx[b] = -self.pad_vx[b]
            self.pad_x[b] = np.minimum(np.maximum(self.pad_x[b], self.pad_lo[b] + self.pad_w[b] / 2),
                                       self.pad_hi[b] - self.pad_w[b] / 2)
            for i in m:
                lv = self.levels[i]
                lv.pad_x, lv.pad_vx = float(self.pad_x[i]), float(self.pad_vx[i])
                self._route(i)

        self.steps += 1
        reward = -0.05 * thr - 0.03
        result = np.zeros(self.n, dtype=int)

        # contacts
        rects = self.all_rects()
        pts = self.body_points(BODY_PTS)
        inside = ((pts[:, :, None, 0] > rects[:, None, :, 0]) & (pts[:, :, None, 0] < rects[:, None, :, 2]) &
                  (pts[:, :, None, 1] > rects[:, None, :, 1]) & (pts[:, :, None, 1] < rects[:, None, :, 3]))
        touched = inside.any(axis=(1, 2))
        other = inside[:, :, :-1].any(axis=(1, 2))
        pad_hit = inside[:, :, -1]
        legs_x = self.body_points(LEG_TIPS)[:, :, 0]
        px0, px1 = self.pad_x - self.pad_w / 2, self.pad_x + self.pad_w / 2
        legs_on = (legs_x >= px0[:, None]).all(1) & (legs_x <= px1[:, None]).all(1)
        only_legs = ~pad_hit[:, :5].any(1)
        soft = ((np.abs(self.vx - self.pad_vx) < SAFE_VX) & (self.vy > -SAFE_VY) &
                (np.abs(self.a) < SAFE_ANGLE) & (np.abs(self.w) < SAFE_SPIN))
        landed = touched & ~other & legs_on & only_legs & soft
        crashed = touched & ~landed
        result[crashed] = CRASHED
        result[landed] = LANDED
        if landed.any():
            reward[landed] += 100.0 + 20.0 * (1 - np.abs(self.x[landed] - self.pad_x[landed]) / (self.pad_w[landed] / 2))
            self.y[landed] = self.pad_top[landed] + LAND_HEIGHT
            self.vx[landed] = self.vy[landed] = self.w[landed] = self.a[landed] = 0.0
        reward[crashed] -= 80.0
        timeout = ~touched & (self.steps >= MAX_STEPS)
        result[timeout] = TIMEOUT
        reward[timeout] -= 80.0

        going = result == NONE
        phi = self.potential()
        reward[going] += phi[going] - self.phi[going]
        self.phi = np.where(going, phi, self.phi)
        return reward, result

    # ---------------------------------------------------------------- what the AI sees
    def observe(self):
        d, gx, gy = self.route_query()
        rays = self.rays(self.all_rects()) / RAY_MAX
        core = np.stack([self.vx / 10, self.vy / 10, np.sin(self.a), np.cos(self.a), self.w / 3,
                         self.x / W * 2 - 1, self.y / H * 2 - 1, self.wind / 3,
                         (self.pad_x - self.x) / 10, (self.pad_top + LAND_HEIGHT - self.y) / 10,
                         self.pad_vx / 3, self.pad_w / 4, (self.vx - self.pad_vx) / 10,
                         gx, gy, np.minimum(d, 60) / 30], axis=1)
        dist = np.where(self.valid, self.block_dist(), np.inf)
        order = np.argsort(dist, axis=1)[:, :K_OBS]
        b = np.take_along_axis(self.blocks, order[:, :, None], axis=1)
        ok = np.take_along_axis(self.valid, order, axis=1)[:, :, None]
        feats = np.stack([((b[..., 0] + b[..., 2]) / 2 - self.x[:, None]) / 10,
                          ((b[..., 1] + b[..., 3]) / 2 - self.y[:, None]) / 10,
                          (b[..., 2] - b[..., 0]) / 20, (b[..., 3] - b[..., 1]) / 20], axis=2)
        feats = np.where(ok, feats, 0.0).reshape(self.n, -1)
        obs = np.concatenate([core, rays, feats], axis=1)
        assert obs.shape[1] == OBS_DIM
        return np.clip(obs, -5, 5).astype(np.float32)
