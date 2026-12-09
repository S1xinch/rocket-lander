//! 2D rocket landing simulator, ported from rocketlander/sim.py line for line.
//!
//! Coordinates: metres, x to the right, y up. Angle 0 is upright, positive is counter-clockwise.
//! Python keeps map size and flight limit as module globals; here they travel in `Cfg`.

use crate::route::RouteMap;
use std::f64::consts::PI;

pub const G: f64 = 9.8;
pub const MAX_THRUST: f64 = 18.0;
pub const MAX_GIMBAL: f64 = 0.15;
pub const DT: f64 = 1.0 / 30.0;
pub const SUBSTEPS: usize = 2;
pub const ANG_DAMP: f64 = 0.6;
pub const MAX_SPIN_ACCEL: f64 = 4.0;
pub const RCS_ACCEL: f64 = 1.5;
pub const RCS_SPIN: f64 = 2.0;
pub const RCS_FUEL: f64 = 0.25;
pub const ACT_DIM: usize = 3;

pub const LEG_TIPS: [[f64; 2]; 2] = [[-0.6, -1.15], [0.6, -1.15]];
pub const BODY_PTS: [[f64; 2]; 7] =
    [[0.0, 1.0], [-0.25, 0.5], [0.25, 0.5], [-0.25, -0.9], [0.25, -0.9], [-0.6, -1.15], [0.6, -1.15]];
pub const LAND_HEIGHT: f64 = 1.15;

pub const PAD_THICK: f64 = 0.3;
pub const N_RAYS: usize = 16;
pub const RAY_MAX: f64 = 12.0;
pub const K_OBS: usize = 4;
pub const GRID: f64 = 0.5;
pub const MARGIN_X: f64 = 0.8;
pub const MARGIN_Y: f64 = 1.2;
// blocks get a wider berth: at the pad's margins a route hugging a block corner clears the legs by ~5 cm
pub const BLOCK_MARGIN_X: f64 = 1.4;
pub const BLOCK_MARGIN_Y: f64 = 2.0;

pub const SAFE_VX: f64 = 1.5;
pub const SAFE_VY: f64 = 3.0;
pub const SAFE_ANGLE: f64 = 0.3;
pub const SAFE_SPIN: f64 = 1.2;
pub const SOFT_BONUS: f64 = 40.0;
pub const PATH_COST: f64 = 0.3;
pub const SMOOTH_COST: f64 = 0.03;
pub const SPIN_COST: f64 = 0.05;
pub const PATH_SLACK: f64 = 0.9;
pub const FUEL_BONUS: f64 = 30.0;
pub const CP_RADIUS: f64 = 2.0;
pub const CP_BONUS: f64 = 50.0;
pub const WORLDS: [(&str, f64); 4] = [("Moon", 1.6), ("Mars", 3.7), ("Earth", G), ("Heavy", 15.0)];

pub const NEW_INPUTS: usize = 4;
pub const OBS_DIM: usize = 8 + 5 + 3 + 4 + N_RAYS + 4 * K_OBS + NEW_INPUTS;

pub type Rect = [f64; 4];

/// Settings that Python keeps as per-process globals (sim.MAP, sim.MAX_STEPS, levels.SURPRISES, ...).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cfg {
    pub map: f64,
    pub max_steps: u32,
    pub surprises: bool,
    pub failures: bool,
    pub random_spawn: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg { map: 1.0, max_steps: 500, surprises: false, failures: false, random_spawn: false }
    }
}

impl Cfg {
    pub fn w(&self) -> f64 {
        20.0 * self.map
    }
    pub fn h(&self) -> f64 {
        30.0 * self.map
    }
    /// Flight limit in steps, stretched with the map (Python: int(MAX_STEPS * MAP)).
    pub fn flight_steps(&self) -> i64 {
        (self.max_steps as f64 * self.map) as i64
    }
    pub fn bounds(&self) -> [Rect; 4] {
        let (w, h) = (self.w(), self.h());
        [
            [-5.0, -5.0, 0.0, h + 5.0],
            [w, -5.0, w + 5.0, h + 5.0],
            [-5.0, -5.0, w + 5.0, 0.0],
            [-5.0, h, w + 5.0, h + 5.0],
        ]
    }
}

/// Python's float `%`: the result takes the divisor's sign (Rust's `%` takes the dividend's).
pub fn py_mod(x: f64, y: f64) -> f64 {
    let m = x % y;
    if m != 0.0 { if (y < 0.0) != (m < 0.0) { m + y } else { m } } else { 0.0f64.copysign(y) }
}

/// Python's two-argument min/max: the first argument wins unless the second is strictly smaller/larger.
pub fn pmin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}
pub fn pmax(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}
/// np.clip(x, lo, hi) = minimum(maximum(x, lo), hi), NaN passing through as numpy does.
pub fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    np_min(np_max(x, lo), hi)
}
pub fn np_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b < a {
        b
    } else {
        a
    }
}
pub fn np_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

/// Serializes to the same dict as dataclasses.asdict (what from_json reads).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Level {
    pub pad_x: f64,
    pub pad_top: f64,
    pub pad_w: f64,
    pub pad_vx: f64,
    pub pad_range: (f64, f64),
    pub obstacles: Vec<Rect>,
    pub wind: f64,
    pub wind_amp: f64,
    pub wind_period: f64,
    pub wind_phase: f64,
    pub gust: f64,
    pub gravity: f64,
    pub fuel: f64,
    pub bob_amp: f64,
    pub bob_period: f64,
    pub bob_phase: f64,
    pub pad_dy: f64,
    pub spawn: (f64, f64),
    pub spawn_v: (f64, f64),
    pub spawn_angle: f64,
    pub checkpoint: Option<(f64, f64)>,
    pub moon: Option<Rect>,
    pub time_mult: f64,
    pub fail_at: f64,
    pub fail_for: f64,
    pub fail_part: i64,
    pub thrust: f64,
    pub leak: f64,
    pub spawn_w: f64,
    pub tumble: bool,
    pub switch_at: f64,
    pub switch_kind: i64,
    pub switch_x: f64,
    pub switch_y: f64,
    pub twist: String,
    pub name: String,
}

impl Level {
    /// Level() with Python's defaults; pad_range depends on the map width, as in the dataclass.
    pub fn new(cfg: &Cfg) -> Self {
        Level {
            pad_x: 10.0,
            pad_top: 2.0,
            pad_w: 4.0,
            pad_vx: 0.0,
            pad_range: (2.0, cfg.w() - 2.0),
            obstacles: vec![],
            wind: 0.0,
            wind_amp: 0.0,
            wind_period: 8.0,
            wind_phase: 0.0,
            gust: 0.0,
            gravity: G,
            fuel: 0.0,
            bob_amp: 0.0,
            bob_period: 4.0,
            bob_phase: 0.0,
            pad_dy: 0.0,
            spawn: (10.0, 26.0),
            spawn_v: (0.0, 0.0),
            spawn_angle: 0.0,
            checkpoint: None,
            moon: None,
            time_mult: 1.0,
            fail_at: 0.0,
            fail_for: 0.0,
            fail_part: 0,
            thrust: 1.0,
            leak: 0.0,
            spawn_w: 0.0,
            tumble: false,
            switch_at: 0.0,
            switch_kind: 0,
            switch_x: 0.0,
            switch_y: 0.0,
            twist: String::new(),
            name: String::new(),
        }
    }

    /// Level(**d) from a dataclasses.asdict dict (the Sandbox scenario in training options, test fixtures).
    /// Missing fields keep their defaults, as in Python.
    pub fn from_json(v: &serde_json::Value, cfg: &Cfg) -> Result<Level, String> {
        let mut lv = Level::new(cfg);
        let obj = v.as_object().ok_or("a level must be a JSON object")?;
        let num = |x: &serde_json::Value, k: &str| x.as_f64().ok_or(format!("{k} must be a number"));
        let pair = |x: &serde_json::Value, k: &str| -> Result<(f64, f64), String> {
            match x.as_array().map(|a| a.as_slice()) {
                Some([a, b]) => Ok((num(a, k)?, num(b, k)?)),
                _ => Err(format!("{k} must be a pair")),
            }
        };
        let rect = |x: &serde_json::Value, k: &str| -> Result<Rect, String> {
            match x.as_array().map(|a| a.as_slice()) {
                Some([a, b, c, d]) => Ok([num(a, k)?, num(b, k)?, num(c, k)?, num(d, k)?]),
                _ => Err(format!("{k} must hold 4 numbers")),
            }
        };
        for (k, x) in obj {
            let f = || num(x, k);
            match k.as_str() {
                "pad_x" => lv.pad_x = f()?,
                "pad_top" => lv.pad_top = f()?,
                "pad_w" => lv.pad_w = f()?,
                "pad_vx" => lv.pad_vx = f()?,
                "pad_range" => lv.pad_range = pair(x, k)?,
                "obstacles" => {
                    lv.obstacles = x
                        .as_array()
                        .ok_or("obstacles must be a list")?
                        .iter()
                        .map(|r| rect(r, k))
                        .collect::<Result<_, _>>()?
                }
                "wind" => lv.wind = f()?,
                "wind_amp" => lv.wind_amp = f()?,
                "wind_period" => lv.wind_period = f()?,
                "wind_phase" => lv.wind_phase = f()?,
                "gust" => lv.gust = f()?,
                "gravity" => lv.gravity = f()?,
                "fuel" => lv.fuel = f()?,
                "bob_amp" => lv.bob_amp = f()?,
                "bob_period" => lv.bob_period = f()?,
                "bob_phase" => lv.bob_phase = f()?,
                "pad_dy" => lv.pad_dy = f()?,
                "spawn" => lv.spawn = pair(x, k)?,
                "spawn_v" => lv.spawn_v = pair(x, k)?,
                "spawn_angle" => lv.spawn_angle = f()?,
                "checkpoint" => lv.checkpoint = if x.is_null() { None } else { Some(pair(x, k)?) },
                "moon" => lv.moon = if x.is_null() { None } else { Some(rect(x, k)?) },
                "time_mult" => lv.time_mult = f()?,
                "fail_at" => lv.fail_at = f()?,
                "fail_for" => lv.fail_for = f()?,
                "fail_part" => lv.fail_part = f()? as i64,
                "thrust" => lv.thrust = f()?,
                "leak" => lv.leak = f()?,
                "spawn_w" => lv.spawn_w = f()?,
                "tumble" => lv.tumble = x.as_bool().ok_or("tumble must be true or false")?,
                "switch_at" => lv.switch_at = f()?,
                "switch_kind" => lv.switch_kind = f()? as i64,
                "switch_x" => lv.switch_x = f()?,
                "switch_y" => lv.switch_y = f()?,
                "twist" => lv.twist = x.as_str().unwrap_or_default().to_string(),
                "name" => lv.name = x.as_str().unwrap_or_default().to_string(),
                _ => return Err(format!("unknown level field {k}")), // Level(**d) raises on these too
            }
        }
        Ok(lv)
    }

    pub fn pad_rect(&self) -> Rect {
        let top = self.pad_top + self.pad_dy;
        [self.pad_x - self.pad_w / 2.0, top - PAD_THICK, self.pad_x + self.pad_w / 2.0, top]
    }
}

/// Wind and how fast it's changing at time t: base, a slow swing, and two faster gust waves.
pub fn wind_at(lv: &Level, t: f64) -> (f64, f64) {
    let k = 2.0 * PI / lv.wind_period;
    let (a1, a2) = (2.3 * t + 3.0 * lv.wind_phase, 5.9 * t + 5.0 * lv.wind_phase);
    let w = lv.wind + lv.wind_amp * (k * t + lv.wind_phase).sin() + lv.gust * (0.6 * a1.sin() + 0.4 * a2.sin());
    let dw = lv.wind_amp * k * (k * t + lv.wind_phase).cos() + lv.gust * (1.38 * a1.cos() + 2.36 * a2.cos());
    (w, dw)
}

/// Sea barge: how far the pad has bobbed up and its vertical speed at time t.
pub fn bob_at(lv: &Level, t: f64) -> (f64, f64) {
    let k = 2.0 * PI / lv.bob_period;
    (lv.bob_amp * (k * t + lv.bob_phase).sin(), lv.bob_amp * k * (k * t + lv.bob_phase).cos())
}

/// Engine failure at time t: (main engine out, side thrusters out).
pub fn engine_out(lv: &Level, t: f64) -> (bool, bool) {
    let on = lv.fail_for > 0.0 && t >= lv.fail_at && t < lv.fail_at + lv.fail_for;
    (on && lv.fail_part == 1, on && lv.fail_part == 2)
}

pub fn softness(vy: f64, vx_rel: f64, angle: f64) -> f64 {
    0.6 * (1.0 - vy.abs() / SAFE_VY) + 0.2 * (1.0 - vx_rel.abs() / SAFE_VX) + 0.2 * (1.0 - angle.abs() / SAFE_ANGLE)
}

/// Ray directions: np.linspace(0, 2pi, N_RAYS, endpoint=False) is i * (2pi / N). Worked out once.
fn ray_dirs() -> &'static [(f64, f64); N_RAYS] {
    static DIRS: std::sync::OnceLock<[(f64, f64); N_RAYS]> = std::sync::OnceLock::new();
    DIRS.get_or_init(|| {
        let step = 2.0 * PI / N_RAYS as f64;
        std::array::from_fn(|i| {
            let a = i as f64 * step;
            (a.cos(), a.sin())
        })
    })
}

pub fn ray_distances(ox: f64, oy: f64, rects: &[Rect]) -> [f64; N_RAYS] {
    // From a finite spot no slab time is NaN, so numpy's NaN-spreading min/max equal the plain ones (much faster).
    if ox.is_finite() && oy.is_finite() { rays(ox, oy, rects, pmin, pmax) } else { rays(ox, oy, rects, np_min, np_max) }
}

#[inline(always)]
fn rays(
    ox: f64,
    oy: f64,
    rects: &[Rect],
    min: impl Fn(f64, f64) -> f64,
    max: impl Fn(f64, f64) -> f64,
) -> [f64; N_RAYS] {
    let inv = ray_inv();
    let mut best = [f64::INFINITY; N_RAYS];
    // rects outside, rays inside: the same min order per ray, but the 16 rays run side by side (SIMD)
    for r in rects {
        for (b, &(ix, iy)) in best.iter_mut().zip(inv) {
            let (tx1, tx2) = ((r[0] - ox) * ix, (r[2] - ox) * ix);
            let (ty1, ty2) = ((r[1] - oy) * iy, (r[3] - oy) * iy);
            let tmin = max(min(tx1, tx2), min(ty1, ty2));
            let tmax = min(max(tx1, tx2), max(ty1, ty2));
            let t = if tmax >= max(tmin, 0.0) { max(tmin, 0.0) } else { RAY_MAX };
            *b = min(*b, t);
        }
    }
    best.map(|b| min(b, RAY_MAX))
}

/// 1 / ray direction per axis (1e9 for an axis the ray doesn't move along), worked out once.
fn ray_inv() -> &'static [(f64, f64); N_RAYS] {
    static INV: std::sync::OnceLock<[(f64, f64); N_RAYS]> = std::sync::OnceLock::new();
    let inv = |d: f64| if d.abs() < 1e-9 { 1e9 } else { 1.0 / d };
    INV.get_or_init(|| ray_dirs().map(|(dx, dy)| (inv(dx), inv(dy))))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Landed = 1,
    Crashed = 2,
    Timeout = 3,
}

/// One rocket flying in one level.
#[derive(Clone)]
pub struct Rocket {
    pub cfg: Cfg,
    pub level: Level,
    pub route: RouteMap,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub a: f64,
    pub w: f64,
    pub throttle: f64,
    pub gimbal: f64,
    pub rcs: f64,
    pub steps: i64,
    pub done: bool,
    pub result: Option<Outcome>,
    pub fuel_used: f64,
    pub cp_left: i64,
    pub phi: f64,
    pub route_d: f64,
    pub soft_bonus: f64,
    pub obs_rects: Vec<Rect>,
    pub solids: Vec<Rect>,    // obstacles, then the pad last
    pub all_rects: Vec<Rect>, // map bounds, then solids
}

impl Rocket {
    pub fn new(level: Level, cfg: Cfg) -> Self {
        Self::with_route(level, cfg, RouteMap::new(&cfg))
    }

    /// A rocket that reuses a route map (and its cache) from an earlier rocket in the same layout.
    pub fn with_route(level: Level, cfg: Cfg, route: RouteMap) -> Self {
        let mut r = Rocket {
            cfg,
            level,
            route,
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            a: 0.0,
            w: 0.0,
            throttle: 0.0,
            gimbal: 0.0,
            rcs: 0.0,
            steps: 0,
            done: false,
            result: None,
            fuel_used: 0.0,
            cp_left: 0,
            phi: 0.0,
            route_d: 0.0,
            soft_bonus: 0.0,
            obs_rects: vec![],
            solids: vec![],
            all_rects: vec![],
        };
        r.reset();
        r
    }

    pub fn reset(&mut self) {
        let lv = &self.level;
        (self.x, self.y) = lv.spawn;
        (self.vx, self.vy) = lv.spawn_v;
        (self.a, self.w) = (lv.spawn_angle, lv.spawn_w);
        (self.throttle, self.gimbal, self.rcs) = (0.0, 0.0, 0.0);
        self.steps = 0;
        self.done = false;
        self.result = None;
        self.fuel_used = 0.0;
        self.cp_left = lv.checkpoint.is_some() as i64;
        self.level.pad_dy = bob_at(&self.level, 0.0).0;
        self.refresh_level();
        (self.phi, self.route_d) = self.potential();
    }

    /// Call after changing the level (moving the pad, adding obstacles).
    pub fn refresh_level(&mut self) {
        self.obs_rects = self.level.obstacles.clone();
        self.solids = self.obs_rects.clone();
        self.solids.push(self.level.pad_rect());
        self.all_rects = self.cfg.bounds().to_vec();
        self.all_rects.extend_from_slice(&self.solids);
        let goal = self.goal();
        self.route.build(&self.level, &self.solids, goal);
    }

    pub fn goal(&self) -> Option<(f64, f64)> {
        if self.cp_left != 0 { self.level.checkpoint } else { None }
    }

    fn body_point(&self, p: [f64; 2], (c, s): (f64, f64)) -> (f64, f64) {
        (self.x + c * p[0] - s * p[1], self.y + s * p[0] + c * p[1])
    }

    fn set_pad(&mut self) {
        let pad = self.level.pad_rect();
        *self.solids.last_mut().unwrap() = pad;
        *self.all_rects.last_mut().unwrap() = pad;
    }

    pub fn step(&mut self, action: [f64; 3]) -> f64 {
        if self.done {
            return 0.0;
        }
        let mut thr = np_clip((action[0] + 1.0) / 2.0, 0.0, 1.0);
        let gim = np_clip(action[1], -1.0, 1.0) * MAX_GIMBAL;
        let mut rcs = np_clip(action[2], -1.0, 1.0);
        let (main_out, side_out) = engine_out(&self.level, self.steps as f64 * DT);
        if main_out {
            thr = 0.0;
        }
        if side_out {
            rcs = 0.0;
        }
        if self.level.fuel != 0.0 {
            let left = pmax(self.level.fuel - self.fuel_used, 0.0);
            thr = pmin(thr, left / DT);
            if left - thr * DT <= 0.0 {
                rcs = 0.0;
            }
        }
        let jerk = (thr - self.throttle).abs() + (gim - self.gimbal).abs() / MAX_GIMBAL + (rcs - self.rcs).abs();
        (self.throttle, self.gimbal, self.rcs) = (thr, gim, rcs);
        let wind = wind_at(&self.level, self.steps as f64 * DT).0;
        let h = DT / SUBSTEPS as f64;
        let lv = &self.level;
        for _ in 0..SUBSTEPS {
            let t = thr * MAX_THRUST * lv.thrust;
            let s = rcs * RCS_ACCEL;
            let ax = -t * (self.a + gim).sin() + s * self.a.cos() + wind;
            let ay = t * (self.a + gim).cos() + s * self.a.sin() - lv.gravity;
            let alpha = -thr * gim.sin() / MAX_GIMBAL.sin() * MAX_SPIN_ACCEL - rcs * RCS_SPIN - ANG_DAMP * self.w;
            self.vx += ax * h;
            self.vy += ay * h;
            self.w += alpha * h;
            self.x += self.vx * h;
            self.y += self.vy * h;
            self.a += self.w * h;
        }
        self.a = py_mod(self.a + PI, 2.0 * PI) - PI;
        self.fuel_used += (thr + RCS_FUEL * rcs.abs() + lv.leak) * DT;
        if self.level.pad_vx != 0.0 {
            let lv = &mut self.level;
            lv.pad_x += lv.pad_vx * DT;
            let (lo, hi) = lv.pad_range;
            if lv.pad_x - lv.pad_w / 2.0 < lo || lv.pad_x + lv.pad_w / 2.0 > hi {
                lv.pad_vx = -lv.pad_vx;
                lv.pad_x = pmin(pmax(lv.pad_x, lo + lv.pad_w / 2.0), hi - lv.pad_w / 2.0);
            }
            self.set_pad();
            let goal = self.goal();
            self.route.build(&self.level, &self.solids, goal);
        }
        if self.level.bob_amp != 0.0 {
            self.level.pad_dy = bob_at(&self.level, (self.steps + 1) as f64 * DT).0;
            self.set_pad();
        }
        self.steps += 1;
        let sw = self.level.switch_at;
        let switched = sw != 0.0 && (self.steps - 1) as f64 * DT < sw && sw <= self.steps as f64 * DT;
        if switched {
            self.switch();
        }
        let mut reward = -0.05 * thr - 0.02 * rcs.abs() - 0.03 - SMOOTH_COST * jerk - SPIN_COST * self.w.abs();
        self.check_contacts();
        let lv = &self.level;
        if self.done {
            if self.result == Some(Outcome::Landed) {
                reward += 100.0 + 20.0 * (1.0 - (self.x - lv.pad_x).abs() / (lv.pad_w / 2.0)) + self.soft_bonus;
                if lv.fuel != 0.0 {
                    reward += FUEL_BONUS * pmax(lv.fuel - self.fuel_used, 0.0) / lv.fuel;
                }
            } else {
                reward -= 80.0;
            }
            return reward;
        }
        if self.steps as f64 >= self.cfg.flight_steps() as f64 * lv.time_mult {
            (self.done, self.result) = (true, Some(Outcome::Timeout));
            return reward - 80.0;
        }
        if let (true, Some((cx, cy))) = (self.cp_left != 0, lv.checkpoint)
            && (self.x - cx).hypot(self.y - cy) < CP_RADIUS
        {
            self.cp_left = 0; // now head for the pad; restart the shaping from the new route
            self.route.build(&self.level, &self.solids, None);
            (self.phi, self.route_d) = self.potential();
            return reward + CP_BONUS;
        }
        if switched {
            (self.phi, self.route_d) = self.potential();
            return reward;
        }
        let (phi, d) = self.potential();
        let moved = self.vx.hypot(self.vy) * DT;
        reward += phi - self.phi - PATH_COST * pmin(pmax(PATH_SLACK * moved - (self.route_d - d), 0.0), moved);
        (self.phi, self.route_d) = (phi, d);
        reward
    }

    /// The mid-flight switch: the pad jumps somewhere else, or gravity or the wind changes.
    fn switch(&mut self) {
        let lv = &mut self.level;
        match lv.switch_kind {
            1 => {
                (lv.pad_x, lv.pad_top) = (lv.switch_x, lv.switch_y);
                self.refresh_level();
            }
            2 => lv.gravity = lv.switch_x,
            3 => lv.wind = lv.switch_x,
            _ => {}
        }
    }

    pub fn potential(&self) -> (f64, f64) {
        let d = self.route.query(self.x, self.y).0;
        let near = if self.cp_left != 0 { 0.0 } else { (-d / 4.0).exp() };
        let vrel = (self.vx - self.level.pad_vx).hypot(self.vy - self.pad_vy());
        let danger = pmax(0.0, 2.5 - self.clearance());
        (-d - (0.3 + 2.5 * near) * vrel - 4.0 * self.a.abs() - 0.5 * self.w.abs() - 3.0 * danger, d)
    }

    pub fn pad_vy(&self) -> f64 {
        if self.level.bob_amp != 0.0 { bob_at(&self.level, self.steps as f64 * DT).1 } else { 0.0 }
    }

    /// Distance from each block (point to rect), as numpy computes it.
    fn block_dist(&self, r: &Rect) -> f64 {
        let qx = np_clip(self.x, r[0], r[2]);
        let qy = np_clip(self.y, r[1], r[3]);
        (qx - self.x).hypot(qy - self.y)
    }

    /// Distance from the rocket's centre to the nearest block or side wall (not the pad or floor).
    pub fn clearance(&self) -> f64 {
        let mut c = pmin(pmin(self.x, self.cfg.w() - self.x), self.cfg.h() - self.y);
        if !self.obs_rects.is_empty() {
            let m = self.obs_rects.iter().map(|r| self.block_dist(r)).fold(f64::INFINITY, np_min);
            c = pmin(c, m);
        }
        c - 0.6
    }

    fn check_contacts(&mut self) {
        let cs = (self.a.cos(), self.a.sin());
        let pts = BODY_PTS.map(|p| self.body_point(p, cs));
        let inside = |(px, py): (f64, f64), r: &Rect| px > r[0] && px < r[2] && py > r[1] && py < r[3];
        let n = self.all_rects.len();
        let pad = self.all_rects[n - 1];
        let pad_hit = pts.map(|p| inside(p, &pad));
        let other_hit = pts.iter().any(|&p| self.all_rects[..n - 1].iter().any(|r| inside(p, r)));
        if !other_hit && !pad_hit.iter().any(|&h| h) {
            return;
        }
        if other_hit {
            (self.done, self.result) = (true, Some(Outcome::Crashed));
            return;
        }
        // only the pad was touched: did we land?
        let lv = &self.level;
        let legs = LEG_TIPS.map(|p| self.body_point(p, cs));
        let [px0, _, px1, _] = lv.pad_rect();
        let legs_on = legs.iter().all(|l| l.0 >= px0) && legs.iter().all(|l| l.0 <= px1);
        let only_legs = !pad_hit[..5].iter().any(|&h| h);
        let vy = self.vy - self.pad_vy();
        let soft = (self.vx - lv.pad_vx).abs() < SAFE_VX
            && vy > -SAFE_VY
            && self.a.abs() < SAFE_ANGLE
            && self.w.abs() < SAFE_SPIN;
        self.done = true;
        let landed = legs_on && only_legs && soft && self.cp_left == 0;
        self.result = Some(if landed { Outcome::Landed } else { Outcome::Crashed });
        if landed {
            self.soft_bonus = SOFT_BONUS * softness(vy, self.vx - lv.pad_vx, self.a);
            self.y = lv.pad_top + lv.pad_dy + LAND_HEIGHT;
            (self.vx, self.vy, self.w) = (0.0, 0.0, 0.0);
            self.a = 0.0;
        }
    }

    pub fn observe(&self) -> [f32; OBS_DIM] {
        let lv = &self.level;
        let (d, gx, gy) = self.route.query(self.x, self.y);
        let rays = ray_distances(self.x, self.y, &self.all_rects);
        let t = self.steps as f64 * DT;
        let (wind, dwind) = wind_at(lv, t);
        let fuel = if lv.fuel != 0.0 { pmax(lv.fuel - self.fuel_used, 0.0) / lv.fuel } else { 1.0 };
        let (tx, ty) = match (self.cp_left != 0, lv.checkpoint) {
            (true, Some(cp)) => cp,
            _ => (lv.pad_x, lv.pad_top + lv.pad_dy + LAND_HEIGHT),
        };
        let (w, h) = (self.cfg.w(), self.cfg.h());
        let mut o: Vec<f64> = vec![
            self.vx / 10.0,
            self.vy / 10.0,
            self.a.sin(),
            self.a.cos(),
            self.w / 3.0,
            self.x / w * 2.0 - 1.0,
            self.y / h * 2.0 - 1.0,
            wind / 3.0,
            (tx - self.x) / 10.0,
            (ty - self.y) / 10.0,
            lv.pad_vx / 3.0,
            lv.pad_w / 4.0,
            (self.vx - lv.pad_vx) / 10.0,
            gx,
            gy,
            pmin(d, 150.0) / 30.0,
            dwind / 3.0,
            lv.gravity / 10.0,
            fuel,
            self.pad_vy(),
        ];
        o.extend(rays.iter().map(|r| r / RAY_MAX));
        let mut feats = [0.0; 4 * K_OBS];
        // np.argsort: stable for the few blocks a level has; ties broken by index to make that explicit
        let mut order: Vec<(f64, usize)> = self.obs_rects.iter().map(|r| self.block_dist(r)).zip(0..).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (k, &(_, i)) in order.iter().take(K_OBS).enumerate() {
            let [x0, y0, x1, y1] = self.obs_rects[i];
            feats[4 * k..4 * k + 4].copy_from_slice(&[
                ((x0 + x1) / 2.0 - self.x) / 10.0,
                ((y0 + y1) / 2.0 - self.y) / 10.0,
                (x1 - x0) / 20.0,
                (y1 - y0) / 20.0,
            ]);
        }
        o.extend(feats);
        let (m_out, s_out) = engine_out(lv, t);
        o.extend([m_out as i64 as f64, s_out as i64 as f64, self.cp_left as f64, (lv.thrust - 1.0) * 2.0]);
        // np.array(o, dtype=float32) then clip(-5, 5), both in float32
        std::array::from_fn(|i| (o[i] as f32).clamp(-5.0, 5.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_mod_matches_python() {
        // values from Python: (x % y) for each pair
        assert_eq!(py_mod(-1.0, 2.0 * PI), 2.0 * PI - 1.0);
        assert_eq!(py_mod(1.0, 2.0 * PI), 1.0);
        assert_eq!(py_mod(0.0, 2.0 * PI).to_bits(), 0.0f64.to_bits());
        assert_eq!(py_mod(-0.0, 2.0 * PI).to_bits(), 0.0f64.to_bits()); // Python gives +0.0
        assert_eq!(py_mod(2.0 * PI, 2.0 * PI), 0.0);
        assert_eq!(py_mod(-7.5, 2.0), 0.5);
        // a tiny negative wraps to just under the divisor, unlike rem_euclid's edge handling
        assert_eq!(py_mod(-1e-300, 2.0 * PI), 2.0 * PI);
    }

    #[test]
    fn numpy_min_max_keep_nan() {
        assert!(np_min(f64::NAN, 1.0).is_nan() && np_min(1.0, f64::NAN).is_nan());
        assert!(np_clip(f64::NAN, -1.0, 1.0).is_nan());
        assert_eq!(np_clip(3.0, -1.0, 1.0), 1.0);
        assert!(1.0f64.min(f64::NAN) == 1.0); // the trap this guards against
    }

    #[test]
    fn obs_dim_matches_python() {
        assert_eq!(OBS_DIM, 56);
    }
}
