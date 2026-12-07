"""Many rockets stepped at once with numpy arrays, for fast training.

Same rules as sim.Rocket (tests/test_batch.py checks they match step for step).
The app keeps using sim.Rocket; training uses this.
"""
from __future__ import annotations

import numpy as np

from . import sim as _sim
from .backend import to_host
from .sim import (ANG_DAMP, BODY_PTS, CP_BONUS, CP_RADIUS, DT, FUEL_BONUS, GRID, K_OBS, LAND_HEIGHT, LEG_TIPS,
                  MAX_GIMBAL, MAX_SPIN_ACCEL, PATH_COST, PATH_SLACK, SMOOTH_COST, SPIN_COST, RCS_ACCEL, RCS_FUEL, RCS_SPIN, MAX_THRUST, N_RAYS, OBS_DIM, PAD_THICK,
                  RAY_MAX, SAFE_ANGLE, SAFE_SPIN, SAFE_VX, SAFE_VY, SOFT_BONUS, SUBSTEPS, Level,
                  RouteMap, bob_at, engine_out, wind_at)

# per-rocket copies of these Level fields (wind_at and bob_at read them by name off the sim)
LEVEL_FIELDS = ("wind", "wind_amp", "wind_period", "wind_phase", "gust", "gravity", "fuel",
                "bob_amp", "bob_period", "bob_phase", "pad_x", "pad_top", "pad_w", "pad_vx",
                "time_mult", "fail_at", "fail_for", "fail_part", "thrust", "leak", "spawn_w",
                "switch_at", "switch_kind", "switch_x", "switch_y")

FAR = np.array([1e6, 1e6, 1e6 + 1, 1e6 + 1])  # filler for unused block slots
RAY_ANG = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
RAY_DX, RAY_DY = np.cos(RAY_ANG), np.sin(RAY_ANG)
with np.errstate(divide="ignore"):
    RAY_IX = np.where(np.abs(RAY_DX) < 1e-9, 1e9, 1.0 / RAY_DX)
    RAY_IY = np.where(np.abs(RAY_DY) < 1e-9, 1e9, 1.0 / RAY_DY)

NONE, LANDED, CRASHED, TIMEOUT = 0, 1, 2, 3
RESULT_NAMES = {LANDED: "landed", CRASHED: "crashed", TIMEOUT: "timeout"}


class BatchSim:
    def __init__(self, n, xp=np):
        """xp is numpy (CPU) or cupy (NVIDIA GPU)."""
        self.n = n
        self.xp = xp
        self.levels: list[Level | None] = [None] * n
        self.routes = [RouteMap() for _ in range(n)]
        self.route_src = [None] * n               # which map object each rocket last copied in
        self.k_max = int(3 * _sim.MAP ** 2) + 3     # most blocks any level has at this map size, plus slack
        self.BOUNDS, self.FAR = xp.asarray(_sim.BOUNDS), xp.asarray(FAR)
        self.BODY_PTS, self.LEG_TIPS = xp.asarray(BODY_PTS), xp.asarray(LEG_TIPS)
        self.RAY_IX, self.RAY_IY = xp.asarray(RAY_IX), xp.asarray(RAY_IY)
        z = lambda: xp.zeros(n)
        self.x, self.y, self.vx, self.vy, self.a, self.w = z(), z(), z(), z(), z(), z()
        self.thr, self.gim, self.rcs, self.phi, self.route_d = z(), z(), z(), z(), z()
        for name in LEVEL_FIELDS:
            setattr(self, name, z())
        self.pad_lo, self.pad_hi, self.pad_dy, self.fuel_used = z(), z(), z(), z()
        self.cp_x, self.cp_y, self.cp_left = z(), z(), z()    # checkpoint still to fly through (Moon mission)
        self.cp_host = np.zeros(n, dtype=bool)                  # cp_left kept on the CPU too, for route maps
        self.pad_slot = z()          # half-metre slot each moving pad's route map was built for
        self.wind_period += 8.0      # unused slots still need a non-zero period
        self.bob_period += 4.0
        self.steps = xp.zeros(n, dtype=int)
        self.blocks = xp.tile(self.FAR, (n, self.k_max, 1))
        self.valid = xp.zeros((n, self.k_max), dtype=bool)
        ny, nx = self.routes[0].ny, self.routes[0].nx
        self.dist = xp.zeros((n, ny, nx), dtype=np.float32)    # route maps are float32 (half the GPU memory)
        self.dir = xp.zeros((n, ny, nx, 2), dtype=np.float32)
        self.idx = xp.arange(n)

    # ---------------------------------------------------------------- levels
    def pad_rects(self):
        top = self.pad_top + self.pad_dy
        return self.xp.stack([self.pad_x - self.pad_w / 2, top - PAD_THICK,
                              self.pad_x + self.pad_w / 2, top], axis=1)

    def all_rects(self):
        """(n, 4 + k_max + 1, 4): world bounds, blocks, pad last."""
        xp = self.xp
        return xp.concatenate([xp.broadcast_to(self.BOUNDS, (self.n, 4, 4)), self.blocks,
                               self.pad_rects()[:, None]], axis=1)

    def _routes(self, idxs):
        """Bring the given rockets' route maps up to date, copying only the ones that changed, all at once."""
        changed, dists, dirs = [], [], []
        for i in idxs:
            lv, r = self.levels[i], self.routes[i]
            solids = np.vstack([np.array(lv.obstacles, dtype=float).reshape(-1, 4), [lv.pad_rect()]])
            r.build(lv, solids, lv.checkpoint if self.cp_host[i] else None)
            if self.route_src[i] is not r.dist:
                changed.append(i)
                dists.append(r.dist)
                dirs.append(r.dir)
                self.route_src[i] = r.dist
        if changed:
            xp = self.xp
            k = xp.asarray(np.array(changed))
            self.dist[k] = xp.asarray(np.stack(dists))
            self.dir[k] = xp.asarray(np.stack(dirs))

    def set_level(self, i, lv: Level, route: RouteMap | None = None):
        """Put a fresh rocket in env i on level lv. Pass the layout's route map to reuse it."""
        self.set_levels([i], [lv], [route])

    def set_levels(self, idxs, lvs, routes):
        """Fresh rockets in several envs at once (one copy to the GPU per field instead of one per rocket)."""
        xp, n = self.xp, len(idxs)
        f = lambda: np.zeros(n)
        x, y, vx, vy, a, lo, hi, cpx, cpy = f(), f(), f(), f(), f(), f(), f(), f(), f()
        fields = {name: f() for name in LEVEL_FIELDS}
        blocks = np.tile(FAR, (n, self.k_max, 1))
        valid = np.zeros((n, self.k_max), dtype=bool)
        for k, (i, lv, route) in enumerate(zip(idxs, lvs, routes)):
            if len(lv.obstacles) > self.k_max:
                raise ValueError(f"at most {self.k_max} blocks per level")
            self.levels[i] = lv
            self.routes[i] = route if route is not None else RouteMap()
            if route is None:
                self.route_src[i] = None
            x[k], y[k] = lv.spawn
            vx[k], vy[k] = lv.spawn_v
            a[k] = lv.spawn_angle
            for name, arr in fields.items():
                arr[k] = getattr(lv, name)
            lo[k], hi[k] = lv.pad_range
            self.cp_host[i] = lv.checkpoint is not None
            cpx[k], cpy[k] = lv.checkpoint or (0.0, 0.0)
            m = len(lv.obstacles)
            if m:
                blocks[k, :m] = lv.obstacles
                valid[k, :m] = True
        I = xp.asarray(np.array(idxs))
        for name, val in (("x", x), ("y", y), ("vx", vx), ("vy", vy), ("a", a), ("pad_lo", lo), ("pad_hi", hi),
                          ("cp_x", cpx), ("cp_y", cpy), ("cp_left", self.cp_host[idxs].astype(float)),
                          ("blocks", blocks), ("valid", valid), *fields.items()):
            getattr(self, name)[I] = xp.asarray(val)
        self.fuel_used[I] = 0.0
        self.pad_slot[I] = xp.round(self.pad_x[I] * 2) / 2
        self.pad_dy[I] = 0.0
        self.pad_dy[I] = bob_at(self, 0.0, xp)[0][I]
        self.w[I] = self.spawn_w[I]
        self.thr[I] = 0.0
        self.gim[I] = 0.0
        self.rcs[I] = 0.0
        self.steps[I] = 0
        self._routes(idxs)
        phi, d = self.potential()
        self.phi[I], self.route_d[I] = phi[I], d[I]

    # ---------------------------------------------------------------- helpers
    def route_query(self):
        xp = self.xp
        ny, nx = self.dist.shape[1:]
        fx = xp.clip(self.x / GRID - 0.5, 0, nx - 1.001)
        fy = xp.clip(self.y / GRID - 0.5, 0, ny - 1.001)
        j, i = fx.astype(int), fy.astype(int)
        tx, ty = fx - j, fy - i
        d, k = self.dist, self.idx
        val = ((1 - tx) * (1 - ty) * d[k, i, j] + tx * (1 - ty) * d[k, i, j + 1] +
               (1 - tx) * ty * d[k, i + 1, j] + tx * ty * d[k, i + 1, j + 1])
        di = self.dir[k, xp.round(fy).astype(int), xp.round(fx).astype(int)]
        return val, di[:, 0], di[:, 1]

    def block_dist(self):
        xp = self.xp
        b = self.blocks
        qx = xp.clip(self.x[:, None], b[:, :, 0], b[:, :, 2])
        qy = xp.clip(self.y[:, None], b[:, :, 1], b[:, :, 3])
        return xp.hypot(qx - self.x[:, None], qy - self.y[:, None])

    def clearance(self):
        xp = self.xp
        c = xp.minimum(xp.minimum(self.x, _sim.W - self.x), _sim.H - self.y)
        return xp.minimum(c, self.block_dist().min(axis=1)) - 0.6

    def potential(self):
        xp = self.xp
        d, _, _ = self.route_query()
        near = xp.where(self.cp_left > 0, 0.0, xp.exp(-d / 4.0))
        vrel = xp.hypot(self.vx - self.pad_vx, self.vy - self.pad_vy())
        danger = xp.maximum(0.0, 2.5 - self.clearance())
        return (-1.0 * d - (0.3 + 2.5 * near) * vrel - 4.0 * xp.abs(self.a) - 0.5 * xp.abs(self.w)
                - 3.0 * danger), d

    def time(self):
        return self.steps * DT

    def pad_vy(self):
        return bob_at(self, self.time(), self.xp)[1]

    def body_points(self, pts):
        xp = self.xp
        c, s = xp.cos(self.a)[:, None], xp.sin(self.a)[:, None]
        return xp.stack([self.x[:, None] + c * pts[:, 0] - s * pts[:, 1],
                         self.y[:, None] + s * pts[:, 0] + c * pts[:, 1]], axis=2)

    def rays(self, rects):
        xp = self.xp
        ox, oy = self.x[:, None, None], self.y[:, None, None]
        r = rects[:, None, :, :]
        ix, iy = self.RAY_IX[None, :, None], self.RAY_IY[None, :, None]
        tx1, tx2 = (r[..., 0] - ox) * ix, (r[..., 2] - ox) * ix
        ty1, ty2 = (r[..., 1] - oy) * iy, (r[..., 3] - oy) * iy
        tmin = xp.maximum(xp.minimum(tx1, tx2), xp.minimum(ty1, ty2))
        tmax = xp.minimum(xp.maximum(tx1, tx2), xp.maximum(ty1, ty2))
        hit = tmax >= xp.maximum(tmin, 0)
        t = xp.where(hit, xp.maximum(tmin, 0), RAY_MAX)
        return xp.minimum(t.min(axis=2), RAY_MAX)

    # ---------------------------------------------------------------- step
    def step(self, actions):
        """Advance every rocket one step. Returns (rewards, results); results are NONE/LANDED/CRASHED/TIMEOUT.
        Rockets with a result must be given a new level (set_level) before the next step."""
        xp = self.xp
        thr = xp.clip((actions[:, 0] + 1) / 2, 0, 1)
        gim = xp.clip(actions[:, 1], -1, 1) * MAX_GIMBAL
        rcs = xp.clip(actions[:, 2], -1, 1) if actions.shape[1] > 2 else xp.zeros(self.n)
        limited = self.fuel > 0
        left = xp.maximum(self.fuel - self.fuel_used, 0.0)
        main_out, side_out = engine_out(self, self.time())
        thr = xp.where(main_out, 0.0, thr)
        rcs = xp.where(side_out, 0.0, rcs)
        thr = xp.where(limited, xp.minimum(thr, left / DT), thr)
        rcs = xp.where(limited & (left - thr * DT <= 0), 0.0, rcs)
        self.fuel_used += (thr + RCS_FUEL * xp.abs(rcs) + self.leak) * DT
        jerk = xp.abs(thr - self.thr) + xp.abs(gim - self.gim) / MAX_GIMBAL + xp.abs(rcs - self.rcs)
        self.thr, self.gim, self.rcs = thr, gim, rcs
        wind = wind_at(self, self.time(), xp)[0]
        h = DT / SUBSTEPS
        spin = -thr * xp.sin(gim) / xp.sin(MAX_GIMBAL) * MAX_SPIN_ACCEL - rcs * RCS_SPIN
        S = rcs * RCS_ACCEL
        for _ in range(SUBSTEPS):
            T = thr * MAX_THRUST * self.thrust
            ax = -T * xp.sin(self.a + gim) + S * xp.cos(self.a) + wind
            ay = T * xp.cos(self.a + gim) + S * xp.sin(self.a) - self.gravity
            alpha = spin - ANG_DAMP * self.w
            self.vx += ax * h
            self.vy += ay * h
            self.w += alpha * h
            self.x += self.vx * h
            self.y += self.vy * h
            self.a += self.w * h
        self.a = (self.a + xp.pi) % (2 * xp.pi) - xp.pi

        moving = to_host(xp.nonzero(self.pad_vx)[0])
        if len(moving):
            m = xp.asarray(moving)
            self.pad_x[m] += self.pad_vx[m] * DT
            half = self.pad_w[m] / 2
            bounce = (self.pad_x[m] - half < self.pad_lo[m]) | (self.pad_x[m] + half > self.pad_hi[m])
            b = m[bounce]
            self.pad_vx[b] = -self.pad_vx[b]
            self.pad_x[b] = xp.minimum(xp.maximum(self.pad_x[b], self.pad_lo[b] + self.pad_w[b] / 2),
                                       self.pad_hi[b] - self.pad_w[b] / 2)
            # a route map only changes when its pad crosses into a new half-metre slot (see RouteMap.build)
            slot = xp.round(self.pad_x[m] * 2) / 2
            new = slot != self.pad_slot[m]
            self.pad_slot[m] = slot
            moved = to_host(m[new])
            if len(moved):
                px, pv = to_host(self.pad_x[m[new]]), to_host(self.pad_vx[m[new]])
                for k, i in enumerate(moved):
                    lv = self.levels[i]
                    lv.pad_x, lv.pad_vx = float(px[k]), float(pv[k])
                self._routes(moved)

        self.pad_dy = bob_at(self, (self.steps + 1) * DT, xp)[0]
        self.steps += 1
        switched = self._switch()
        reward = -0.05 * thr - 0.02 * xp.abs(rcs) - 0.03 - SMOOTH_COST * jerk - SPIN_COST * xp.abs(self.w)
        result = xp.zeros(self.n, dtype=int)

        # contacts
        rects = self.all_rects()
        pts = self.body_points(self.BODY_PTS)
        inside = ((pts[:, :, None, 0] > rects[:, None, :, 0]) & (pts[:, :, None, 0] < rects[:, None, :, 2]) &
                  (pts[:, :, None, 1] > rects[:, None, :, 1]) & (pts[:, :, None, 1] < rects[:, None, :, 3]))
        touched = inside.any(axis=(1, 2))
        other = inside[:, :, :-1].any(axis=(1, 2))
        pad_hit = inside[:, :, -1]
        legs_x = self.body_points(self.LEG_TIPS)[:, :, 0]
        px0, px1 = self.pad_x - self.pad_w / 2, self.pad_x + self.pad_w / 2
        legs_on = (legs_x >= px0[:, None]).all(1) & (legs_x <= px1[:, None]).all(1)
        only_legs = ~pad_hit[:, :5].any(1)
        vy = self.vy - self.pad_vy()
        soft = ((xp.abs(self.vx - self.pad_vx) < SAFE_VX) & (vy > -SAFE_VY) &
                (xp.abs(self.a) < SAFE_ANGLE) & (xp.abs(self.w) < SAFE_SPIN))
        landed = touched & ~other & legs_on & only_legs & soft & (self.cp_left == 0)
        crashed = touched & ~landed
        result[crashed] = CRASHED
        result[landed] = LANDED
        if landed.any():
            L = landed
            soft = (0.6 * (1 - xp.abs(vy[L]) / SAFE_VY) + 0.2 * (1 - xp.abs(self.vx[L] - self.pad_vx[L]) / SAFE_VX)
                    + 0.2 * (1 - xp.abs(self.a[L]) / SAFE_ANGLE))
            fuel_left = xp.where(self.fuel[L] > 0, xp.maximum(self.fuel[L] - self.fuel_used[L], 0.0)
                                 / xp.maximum(self.fuel[L], 1e-9), 0.0)
            reward[L] += (100.0 + 20.0 * (1 - xp.abs(self.x[L] - self.pad_x[L]) / (self.pad_w[L] / 2))
                          + SOFT_BONUS * soft + FUEL_BONUS * fuel_left)
            self.y[landed] = self.pad_top[landed] + self.pad_dy[landed] + LAND_HEIGHT
            self.vx[landed] = self.vy[landed] = self.w[landed] = self.a[landed] = 0.0
        reward[crashed] -= 80.0
        timeout = ~touched & (self.steps >= _sim.flight_steps() * self.time_mult)
        result[timeout] = TIMEOUT
        reward[timeout] -= 80.0

        going = result == NONE
        reached = None
        if self.cp_host.any():
            reached = going & (self.cp_left > 0) & (xp.hypot(self.x - self.cp_x, self.y - self.cp_y) < CP_RADIUS)
            hit = to_host(xp.nonzero(reached)[0])
            if len(hit):           # now head for the pad; the shaping restarts from the new route below
                self.cp_left[xp.asarray(hit)] = 0.0
                self.cp_host[hit] = False
                self._routes(hit)
                reward[reached] += CP_BONUS
        phi, d = self.potential()
        moved = xp.hypot(self.vx, self.vy) * DT
        wasted = xp.minimum(xp.maximum(PATH_SLACK * moved - (self.route_d - d), 0.0), moved)
        shaped = going & ~switched if reached is None else going & ~reached & ~switched
        reward[shaped] += phi[shaped] - self.phi[shaped] - PATH_COST * wasted[shaped]
        self.phi = xp.where(going, phi, self.phi)
        self.route_d = xp.where(going, d, self.route_d)
        return reward, result

    def _switch(self):
        """Mid-flight switches due this step (see sim.Rocket.switch). Returns which rockets switched."""
        xp = self.xp
        due = (self.switch_at > 0) & ((self.steps - 1) * DT < self.switch_at) & (self.switch_at <= self.steps * DT)
        hit = to_host(xp.nonzero(due)[0])
        if not len(hit):
            return due
        k = xp.asarray(hit)
        kind = self.switch_kind[k]
        for code, name in ((2, "gravity"), (3, "wind")):
            j = k[kind == code]
            getattr(self, name)[j] = self.switch_x[j]
        pad = k[kind == 1]
        if len(pad):
            self.pad_x[pad], self.pad_top[pad] = self.switch_x[pad], self.switch_y[pad]
            self.pad_slot[pad] = xp.round(self.pad_x[pad] * 2) / 2
            moved = to_host(pad)
            px, py = to_host(self.pad_x[pad]), to_host(self.pad_top[pad])
            for m, i in enumerate(moved):
                self.levels[i].pad_x, self.levels[i].pad_top = float(px[m]), float(py[m])
            self._routes(moved)
        return due

    # ---------------------------------------------------------------- what the AI sees
    def observe(self):
        xp = self.xp
        d, gx, gy = self.route_query()
        rays = self.rays(self.all_rects()) / RAY_MAX
        wind, dwind = wind_at(self, self.time(), xp)
        fuel = xp.where(self.fuel > 0, xp.maximum(self.fuel - self.fuel_used, 0.0) / xp.maximum(self.fuel, 1e-9), 1.0)
        cp = self.cp_left > 0
        tx = xp.where(cp, self.cp_x, self.pad_x)
        ty = xp.where(cp, self.cp_y, self.pad_top + self.pad_dy + LAND_HEIGHT)
        core = xp.stack([self.vx / 10, self.vy / 10, xp.sin(self.a), xp.cos(self.a), self.w / 3,
                         self.x / _sim.W * 2 - 1, self.y / _sim.H * 2 - 1, wind / 3,
                         (tx - self.x) / 10, (ty - self.y) / 10,
                         self.pad_vx / 3, self.pad_w / 4, (self.vx - self.pad_vx) / 10,
                         gx, gy, xp.minimum(d, 150) / 30,
                         dwind / 3, self.gravity / 10, fuel, self.pad_vy()], axis=1)
        dist = xp.where(self.valid, self.block_dist(), xp.inf)
        order = xp.argsort(dist, axis=1)[:, :K_OBS]
        b = xp.take_along_axis(self.blocks, order[:, :, None], axis=1)
        ok = xp.take_along_axis(self.valid, order, axis=1)[:, :, None]
        feats = xp.stack([((b[..., 0] + b[..., 2]) / 2 - self.x[:, None]) / 10,
                          ((b[..., 1] + b[..., 3]) / 2 - self.y[:, None]) / 10,
                          (b[..., 2] - b[..., 0]) / 20, (b[..., 3] - b[..., 1]) / 20], axis=2)
        feats = xp.where(ok, feats, 0.0).reshape(self.n, -1)
        main_out, side_out = engine_out(self, self.time())
        new = xp.stack([main_out.astype(float), side_out.astype(float), self.cp_left, (self.thrust - 1) * 2], axis=1)
        obs = xp.concatenate([core, rays, feats, new], axis=1)
        assert obs.shape[1] == OBS_DIM
        return xp.clip(obs, -5, 5).astype(xp.float32)
