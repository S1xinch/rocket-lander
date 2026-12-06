"""Random level generators, from easy to hard (the curriculum)."""
from __future__ import annotations

import numpy as np

from . import sim
from .sim import WORLDS, Level

LEVEL_NAMES = {
    1: "Easy Pad",
    2: "Pad Anywhere",
    3: "Narrow Pad",
    4: "Wind",
    5: "Obstacles",
    6: "Through the Gap",
    7: "Moving Pad",
    8: "Other Worlds",
    9: "Low Fuel",
    10: "Sea Landing",
    11: "Everything",
    12: "Moon Mission",
    13: "Curveballs",
    14: "Switch Up",
}


def _wind(rng, lv, base, swing=True):
    """Wind with a random average, and (sometimes) a swing from side to side plus gusts."""
    lv.wind = float(rng.uniform(-base, base))
    if swing and rng.random() < 0.6:
        lv.wind_amp = float(rng.uniform(0.5, 2.0))
        lv.wind_period = float(rng.uniform(4.0, 10.0))
        lv.wind_phase = float(rng.uniform(0, 2 * np.pi))
        lv.gust = float(rng.uniform(0.0, 0.8))


def _world(rng, lv):
    lv.gravity = float(rng.choice(list(WORLDS.values())))


def _fuel(rng, lv):
    """Enough fuel for a careful landing on this world, but not for hovering about."""
    lv.fuel = float(3.0 + rng.uniform(5.0, 9.0) * lv.gravity / 9.8)


def _sea(rng, lv):
    """A barge low on the water that bobs and drifts."""
    _pad(rng, lv, rng.uniform(3.0, 4.0), y_range=(1.2, 2.0))
    lv.bob_amp = float(rng.uniform(0.15, 0.45))
    lv.bob_period = float(rng.uniform(3.0, 5.0))
    lv.bob_phase = float(rng.uniform(0, 2 * np.pi))
    lv.pad_vx = float(rng.choice([-1, 1]) * rng.uniform(0.1, 0.5))


def _spawn(rng, lv, x_range=None, y_range=None):
    """Start somewhere along the top of the map (or in the given ranges)."""
    x_range = x_range or (2.5, sim.W - 2.5)
    y_range = y_range or (sim.H - 7.0, sim.H - 3.0)
    lv.spawn = (float(rng.uniform(*x_range)), float(rng.uniform(*y_range)))
    lv.spawn_v = (float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-2.0, 0.0)))
    lv.spawn_angle = float(rng.uniform(-0.15, 0.15))
    if lv.tumble:
        _tumble_start(rng, lv)


def _tumble_start(rng, lv):
    lv.spawn_angle = float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.0))
    lv.spawn_w = float(rng.choice([-1, 1]) * rng.uniform(0.8, 2.0))


def _near_pad(rng, lv):
    """Level 1: start above the pad (spread wider and higher on bigger maps)."""
    m = sim.MAP
    _spawn(rng, lv, (lv.pad_x - 3 * m, lv.pad_x + 3 * m), (14.0 * m, 20.0 * m))
    lv.spawn = (float(np.clip(lv.spawn[0], 2.5, sim.W - 2.5)), lv.spawn[1])


def _pad(rng, lv, width, y_range=None):
    lv.pad_w = float(width)
    lv.pad_x = float(rng.uniform(1.0 + width / 2, sim.W - 1.0 - width / 2))
    y_range = y_range or (1.0, 8.0 * sim.MAP)
    lv.pad_top = float(rng.uniform(*y_range))


def _blocks(rng, lv, n):
    """Random blocks in the middle band that never cover the pad or the spawn. Bigger maps get more of
    them (same number per square metre), so long flights have just as much to steer around."""
    px0, py0, px1, py1 = lv.pad_rect()
    area = sim.MAP ** 2
    n = round(n * area)
    tries = 0
    while len(lv.obstacles) < n and tries < 50 * area:
        tries += 1
        w, h = rng.uniform(1.5, 6.0), rng.uniform(0.8, 3.0)
        x0 = rng.uniform(0, sim.W - w)
        y0 = rng.uniform(lv.pad_top + 3.0, max(lv.pad_top + 3.5, 17.0 * sim.MAP))
        r = (float(x0), float(y0), float(x0 + w), float(y0 + h))
        sx, sy = lv.spawn
        if r[0] - 2.0 < sx < r[2] + 2.0 and r[1] - 4.0 < sy < r[3] + 4.0:
            continue
        if r[0] < px1 + 1 and r[2] > px0 - 1 and r[1] < py1 + 3:
            continue
        lv.obstacles.append(r)


def _gap(rng, lv):
    """A full-width barrier with one hole in it, pad underneath (like the video)."""
    gy = float(rng.uniform(12.0, 17.0) * sim.MAP)
    gw = float(rng.uniform(2.8, 4.5))
    gx = float(rng.uniform(1.5, sim.W - 1.5 - gw))
    lv.obstacles += [(0.0, gy, gx, gy + 0.5), (gx + gw, gy, sim.W, gy + 0.5)]
    _pad(rng, lv, rng.uniform(2.0, 3.5), y_range=(1.0, gy - 5.0))
    return gy


def _mission(rng, lv):
    """Level 12: lift off from a pad on Earth, fly over the top of the Moon, come back down and land on it."""
    m = sim.MAP
    _pad(rng, lv, 3.5, (1.0, 3.0))
    mw, mh = 4.0 * m, 3.0 * m
    mx, my = float(rng.uniform(0.35, 0.65) * sim.W), float(rng.uniform(0.55, 0.62) * sim.H)
    lv.moon = (mx - mw / 2, my, mx + mw / 2, my + mh)
    lv.obstacles.append(lv.moon)
    lv.checkpoint = (mx, my + mh + 3.5)        # far enough above that a rocket ticking it off clears the Moon
    lv.time_mult = 2.0                         # there and back takes about twice as long as one landing
    lv.spawn = (lv.pad_x, lv.pad_top + sim.LAND_HEIGHT + 0.05)   # on the pad, engine lit, already climbing
    lv.spawn_v = (0.0, 3.0)
    if rng.random() < 0.5:
        _wind(rng, lv, 1.5)


def _add_twist(lv, text):
    lv.twist = f"{lv.twist}, {text}" if lv.twist else text


def _weak_engine(rng, lv):
    """Less engine power, but always enough to climb on this world."""
    lv.thrust = float(min(1.0, max(rng.uniform(0.65, 0.85), 1.35 * lv.gravity / sim.MAX_THRUST)))
    if lv.thrust < 1.0:
        _add_twist(lv, f"weak engine {lv.thrust:.0%}")


def _tumble(rng, lv):
    if lv.checkpoint:
        return                 # the mission launches off the pad
    lv.tumble = True
    _tumble_start(rng, lv)
    _add_twist(lv, "tumbling start")


def _leak(rng, lv):
    """A leaking tank: fuel drains away even with the engine off, so there's no time to hang about."""
    if not lv.fuel:
        _fuel(rng, lv)
    lv.fuel *= 1.4 * lv.time_mult
    lv.leak = float(rng.uniform(0.15, 0.35))
    _add_twist(lv, "leaking fuel")


def _new_pad_spot(rng, lv):
    """Somewhere else for the pad: well away from where it was and clear of every block."""
    half = lv.pad_w / 2
    for _ in range(30):
        x = float(rng.uniform(1.0 + half, sim.W - 1.0 - half))
        top = lv.pad_top if lv.bob_amp else float(rng.uniform(1.0, 8.0 * sim.MAP))
        if abs(x - lv.pad_x) < max(4.0, sim.W / 4):
            continue
        if not any(x0 < x + half + 1 and x1 > x - half - 1 and y0 < top + 3 and y1 > top - 1
                   for x0, y0, x1, y1 in lv.obstacles):
            return x, top
    return None


def _switch(rng, lv):
    """Partway through the flight something changes: the pad moves, gravity changes or the wind turns."""
    secs = sim.flight_steps() * lv.time_mult * sim.DT
    lv.switch_at = float(rng.uniform(1.5, max(2.0, 0.35 * secs)))
    kind = int(rng.integers(1, 4))
    spot = _new_pad_spot(rng, lv) if kind == 1 else None
    worlds = [g for g in WORLDS.values() if g != lv.gravity and lv.thrust * sim.MAX_THRUST >= 1.35 * g]
    if kind == 1 and spot:
        lv.switch_x, lv.switch_y = spot
        _add_twist(lv, "pad moves")
    elif kind == 2 and worlds:
        lv.switch_x = float(rng.choice(worlds))
        _add_twist(lv, "gravity changes")
    else:
        kind = 3
        side = -np.sign(lv.wind) if lv.wind else rng.choice([-1, 1])
        lv.switch_x = float(side * rng.uniform(2.0, 3.5))
        _add_twist(lv, "wind turns")
    lv.switch_kind = kind


CURVEBALLS = (_weak_engine, _tumble, _leak)
SURPRISES = False         # Settings option: half of all flights on every level get a curveball or a switch


def set_surprises(on):
    global SURPRISES
    SURPRISES = bool(on)


FAILURES = False          # Settings option: engines cut out for a moment mid-flight (always on in the Moon Mission)


def set_engine_failures(on):
    global FAILURES
    FAILURES = bool(on)


def _failure(rng, lv):
    """Most flights get one failure: the main engine cuts out briefly, or the side thrusters for longer."""
    lv.fail_for = 0.0
    if not (FAILURES or lv.checkpoint) or rng.random() < 0.25:
        return
    lv.fail_part = int(rng.integers(1, 3))
    lv.fail_for = float(rng.uniform(0.4, 1.0) if lv.fail_part == 1 else rng.uniform(1.0, 2.5))
    latest = sim.flight_steps() * lv.time_mult * sim.DT * 0.6
    lv.fail_at = float(rng.uniform(1.0, max(1.5, latest)))


RANDOM_SPAWN = False      # Settings option: start anywhere clear on the map, not just along the top
SPAWN_CLEAR = 2.5         # metres kept between a random start and any block


def set_random_spawn(on):
    global RANDOM_SPAWN
    RANDOM_SPAWN = bool(on)


def _clear(lv, sx, sy):
    """A random start is well away from every block and not hanging just above the pad."""
    m = SPAWN_CLEAR
    if any(x0 - m < sx < x1 + m and y0 - m < sy < y1 + m for x0, y0, x1, y1 in lv.obstacles):
        return False
    return not (abs(sx - lv.pad_x) < lv.pad_w / 2 + 2.0 and sy < lv.pad_top + 6.0)


def respawn(lv: Level, n: int, rng: np.random.Generator):
    """New start position and speed on an existing layout, clear of its blocks (and a new engine failure)."""
    _failure(rng, lv)
    if lv.checkpoint:
        return lv              # the mission always starts on the pad
    if RANDOM_SPAWN:
        for _ in range(50):
            _spawn(rng, lv, y_range=(6.0, sim.H - 3.0))
            if _clear(lv, *lv.spawn):
                return lv
    for _ in range(20):
        if n == 1:
            _near_pad(rng, lv)
        else:
            _spawn(rng, lv)
        sx, sy = lv.spawn
        if not any(x0 - 2.0 < sx < x1 + 2.0 and y0 - 4.0 < sy < y1 + 4.0 for x0, y0, x1, y1 in lv.obstacles):
            return lv
    return lv


def make_level(n: int, rng: np.random.Generator) -> Level:
    lv = Level(name=LEVEL_NAMES.get(n, "?"))
    _make(n, lv, rng)
    if SURPRISES and n < 13 and rng.random() < 0.5:
        rng.choice(CURVEBALLS + (_switch,))(rng, lv)
    _failure(rng, lv)
    return lv


def _make(n, lv, rng):
    if n == 14:
        # the finale: any earlier level's layout, and partway through the flight something switches
        base = int(rng.integers(2, 13))
        _make(base, lv, rng)
        lv.twist = LEVEL_NAMES[base]
        if rng.random() < 0.5:
            rng.choice(CURVEBALLS)(rng, lv)
        _switch(rng, lv)
    elif n == 13:
        # one or two surprises about the rocket itself, on an ordinary layout
        _pad(rng, lv, rng.uniform(2.5, 3.5))
        _spawn(rng, lv)
        _blocks(rng, lv, int(rng.integers(0, 3)))
        for f in rng.choice(CURVEBALLS, size=int(rng.integers(1, 3)), replace=False):
            f(rng, lv)
    elif n == 12:
        _mission(rng, lv)
    elif n == 1:
        _pad(rng, lv, 4.0, (1.0, 4.0))
        _near_pad(rng, lv)
    elif n in (2, 3, 4):
        _pad(rng, lv, 3.5 if n != 3 else rng.uniform(1.6, 2.2))
        _spawn(rng, lv)
        if n == 4:
            _wind(rng, lv, 2.5)
    elif n == 5:
        _pad(rng, lv, rng.uniform(2.2, 3.5))
        _spawn(rng, lv)
        _blocks(rng, lv, int(rng.integers(1, 4)))
    elif n == 6:
        _gap(rng, lv)
        _spawn(rng, lv)
    elif n == 7:
        _pad(rng, lv, rng.uniform(2.5, 3.5))
        lv.pad_vx = float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.5))
        _spawn(rng, lv)
    elif n == 8:
        _pad(rng, lv, rng.uniform(2.5, 3.5))
        _world(rng, lv)
        _spawn(rng, lv)
    elif n == 9:
        _pad(rng, lv, rng.uniform(2.5, 3.5))
        _world(rng, lv)
        _fuel(rng, lv)
        _spawn(rng, lv)
    elif n == 10:
        _sea(rng, lv)
        _spawn(rng, lv)
        if rng.random() < 0.5:
            _wind(rng, lv, 1.5)
    else:
        r = rng.random()
        if r < 0.25:
            _sea(rng, lv)
        elif r < 0.6:
            _gap(rng, lv)
        else:
            _pad(rng, lv, rng.uniform(2.0, 3.5))
        _spawn(rng, lv)
        if not lv.obstacles and not lv.bob_amp:
            _blocks(rng, lv, int(rng.integers(0, 3)))
        if rng.random() < 0.5:
            _wind(rng, lv, 2.0)
        if rng.random() < 0.4 and not lv.bob_amp:
            lv.pad_vx = float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.0))
        if rng.random() < 0.5:
            _world(rng, lv)
        if rng.random() < 0.4:
            _fuel(rng, lv)
