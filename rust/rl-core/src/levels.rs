//! Random level generators, from easy to hard (the curriculum), ported from rocketlander/levels.py.
//! Same draws in the same order, but from Rust's PCG64 stream: numpy's seeding differs, so the
//! levels themselves differ. Tests check them by rules and by distribution against Python's.

use crate::sim::{Cfg, DT, LAND_HEIGHT, Level, MAX_THRUST, Rect, WORLDS};
use rand::{RngExt, SeedableRng};
use rand_pcg::Pcg64;
use std::f64::consts::PI;

pub const LEVEL_NAMES: [&str; 14] = [
    "Easy Pad",
    "Pad Anywhere",
    "Narrow Pad",
    "Wind",
    "Obstacles",
    "Through the Gap",
    "Moving Pad",
    "Other Worlds",
    "Low Fuel",
    "Sea Landing",
    "Everything",
    "Moon Mission",
    "Curveballs",
    "Switch Up",
];
pub const TOP_LEVEL: usize = 14;
pub const SPAWN_CLEAR: f64 = 2.5;

/// The numpy Generator calls levels.py makes, on a PCG64 stream.
pub struct Rng(Pcg64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(Pcg64::seed_from_u64(seed))
    }
    /// rng.random(): [0, 1)
    pub fn random(&mut self) -> f64 {
        self.0.random::<f64>()
    }
    /// rng.uniform(a, b) = a + (b - a) * random(), which (unlike random_range) also takes a >= b
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }
    /// rng.integers(lo, hi): lo inclusive, hi exclusive
    pub fn integers(&mut self, lo: i64, hi: i64) -> i64 {
        self.0.random_range(lo..hi)
    }
    pub fn choose<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.integers(0, items.len() as i64) as usize]
    }
    /// Standard normal (Box-Muller). numpy uses a ziggurat, so the numbers differ but the distribution doesn't.
    pub fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.random(); // (0, 1], so the log is finite
        let u2 = self.random();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
    /// rng.permutation(n)
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            p.swap(i, self.integers(0, i as i64 + 1) as usize);
        }
        p
    }
    /// rng.choice([-1, 1])
    pub fn sign(&mut self) -> f64 {
        self.choose(&[-1.0, 1.0])
    }
}

#[derive(Clone, Copy)]
enum Curveball {
    WeakEngine,
    Tumble,
    Leak,
    Switch,
}
const CURVEBALLS: [Curveball; 3] = [Curveball::WeakEngine, Curveball::Tumble, Curveball::Leak];

struct Gen<'a> {
    rng: &'a mut Rng,
    cfg: Cfg,
}

impl Gen<'_> {
    fn wind(&mut self, lv: &mut Level, base: f64) {
        lv.wind = self.rng.uniform(-base, base);
        if self.rng.random() < 0.6 {
            lv.wind_amp = self.rng.uniform(0.5, 2.0);
            lv.wind_period = self.rng.uniform(4.0, 10.0);
            lv.wind_phase = self.rng.uniform(0.0, 2.0 * PI);
            lv.gust = self.rng.uniform(0.0, 0.8);
        }
    }

    fn world(&mut self, lv: &mut Level) {
        lv.gravity = self.rng.choose(&WORLDS.map(|w| w.1));
    }

    /// Enough fuel for a careful landing on this world, but not for hovering about.
    fn fuel(&mut self, lv: &mut Level) {
        lv.fuel = 3.0 + self.rng.uniform(5.0, 9.0) * lv.gravity / 9.8;
    }

    fn sea(&mut self, lv: &mut Level) {
        let w = self.rng.uniform(3.0, 4.0);
        self.pad(lv, w, Some((1.2, 2.0)));
        lv.bob_amp = self.rng.uniform(0.15, 0.45);
        lv.bob_period = self.rng.uniform(3.0, 5.0);
        lv.bob_phase = self.rng.uniform(0.0, 2.0 * PI);
        let s = self.rng.sign();
        lv.pad_vx = s * self.rng.uniform(0.1, 0.5);
    }

    /// Start somewhere along the top of the map (or in the given ranges).
    fn spawn(&mut self, lv: &mut Level, x_range: Option<(f64, f64)>, y_range: Option<(f64, f64)>) {
        let (w, h) = (self.cfg.w(), self.cfg.h());
        let (x0, x1) = x_range.unwrap_or((2.5, w - 2.5));
        let (y0, y1) = y_range.unwrap_or((h - 7.0, h - 3.0));
        let x = self.rng.uniform(x0, x1);
        lv.spawn = (x, self.rng.uniform(y0, y1));
        let vx = self.rng.uniform(-1.5, 1.5);
        lv.spawn_v = (vx, self.rng.uniform(-2.0, 0.0));
        lv.spawn_angle = self.rng.uniform(-0.15, 0.15);
        if lv.tumble {
            self.tumble_start(lv);
        }
    }

    fn tumble_start(&mut self, lv: &mut Level) {
        let s = self.rng.sign();
        lv.spawn_angle = s * self.rng.uniform(0.5, 1.0);
        let s = self.rng.sign();
        lv.spawn_w = s * self.rng.uniform(0.8, 2.0);
    }

    /// Level 1: start above the pad (spread wider and higher on bigger maps).
    fn near_pad(&mut self, lv: &mut Level) {
        let m = self.cfg.map;
        self.spawn(lv, Some((lv.pad_x - 3.0 * m, lv.pad_x + 3.0 * m)), Some((14.0 * m, 20.0 * m)));
        lv.spawn.0 = crate::sim::np_clip(lv.spawn.0, 2.5, self.cfg.w() - 2.5);
    }

    fn pad(&mut self, lv: &mut Level, width: f64, y_range: Option<(f64, f64)>) {
        lv.pad_w = width;
        lv.pad_x = self.rng.uniform(1.0 + width / 2.0, self.cfg.w() - 1.0 - width / 2.0);
        let (y0, y1) = y_range.unwrap_or((1.0, 8.0 * self.cfg.map));
        lv.pad_top = self.rng.uniform(y0, y1);
    }

    /// Random blocks in the middle band that never cover the pad or the spawn; same count per square metre.
    fn blocks(&mut self, lv: &mut Level, n: i64) {
        let [px0, py0, px1, py1] = lv.pad_rect();
        let _ = py0;
        let area = self.cfg.map * self.cfg.map;
        let n = (n as f64 * area).round_ties_even() as usize; // Python's round(): 4.5 -> 4
        let mut tries = 0.0;
        let (w_map, map) = (self.cfg.w(), self.cfg.map);
        while lv.obstacles.len() < n && tries < 50.0 * area {
            tries += 1.0;
            let w = self.rng.uniform(1.5, 6.0);
            let h = self.rng.uniform(0.8, 3.0);
            let x0 = self.rng.uniform(0.0, w_map - w);
            let y0 = self.rng.uniform(lv.pad_top + 3.0, (lv.pad_top + 3.5).max(17.0 * map));
            let r: Rect = [x0, y0, x0 + w, y0 + h];
            let (sx, sy) = lv.spawn;
            if r[0] - 2.0 < sx && sx < r[2] + 2.0 && r[1] - 4.0 < sy && sy < r[3] + 4.0 {
                continue;
            }
            if r[0] < px1 + 1.0 && r[2] > px0 - 1.0 && r[1] < py1 + 3.0 {
                continue;
            }
            lv.obstacles.push(r);
        }
    }

    /// A full-width barrier with one hole in it, pad underneath.
    fn gap(&mut self, lv: &mut Level) {
        let w = self.cfg.w();
        let gy = self.rng.uniform(12.0, 17.0) * self.cfg.map;
        let gw = self.rng.uniform(2.8, 4.5);
        let gx = self.rng.uniform(1.5, w - 1.5 - gw);
        lv.obstacles.extend([[0.0, gy, gx, gy + 0.5], [gx + gw, gy, w, gy + 0.5]]);
        let pw = self.rng.uniform(2.0, 3.5);
        self.pad(lv, pw, Some((1.0, gy - 5.0)));
    }

    /// Level 12: lift off from a pad, fly over the top of the Moon, come back down and land on it.
    fn mission(&mut self, lv: &mut Level) {
        let m = self.cfg.map;
        self.pad(lv, 3.5, Some((1.0, 3.0)));
        let (mw, mh) = (4.0 * m, 3.0 * m);
        let mx = self.rng.uniform(0.35, 0.65) * self.cfg.w();
        let my = self.rng.uniform(0.55, 0.62) * self.cfg.h();
        let moon = [mx - mw / 2.0, my, mx + mw / 2.0, my + mh];
        lv.moon = Some(moon);
        lv.obstacles.push(moon);
        lv.checkpoint = Some((mx, my + mh + 3.5));
        lv.time_mult = 2.0;
        lv.spawn = (lv.pad_x, lv.pad_top + LAND_HEIGHT + 0.05);
        lv.spawn_v = (0.0, 3.0);
        if self.rng.random() < 0.5 {
            self.wind(lv, 1.5);
        }
    }

    fn curveball(&mut self, lv: &mut Level, c: Curveball) {
        match c {
            Curveball::WeakEngine => {
                lv.thrust = self.rng.uniform(0.65, 0.85).max(1.35 * lv.gravity / MAX_THRUST).min(1.0);
                if lv.thrust < 1.0 {
                    add_twist(lv, &format!("weak engine {:.0}%", lv.thrust * 100.0));
                }
            }
            Curveball::Tumble => {
                if lv.checkpoint.is_some() {
                    return; // the mission launches off the pad
                }
                lv.tumble = true;
                self.tumble_start(lv);
                add_twist(lv, "tumbling start");
            }
            Curveball::Leak => {
                if lv.fuel == 0.0 {
                    self.fuel(lv);
                }
                lv.fuel *= 1.4 * lv.time_mult;
                lv.leak = self.rng.uniform(0.15, 0.35);
                add_twist(lv, "leaking fuel");
            }
            Curveball::Switch => self.switch(lv),
        }
    }

    /// Somewhere else for the pad: well away from where it was and clear of every block.
    fn new_pad_spot(&mut self, lv: &Level) -> Option<(f64, f64)> {
        let half = lv.pad_w / 2.0;
        let w = self.cfg.w();
        for _ in 0..30 {
            let x = self.rng.uniform(1.0 + half, w - 1.0 - half);
            let top = if lv.bob_amp != 0.0 { lv.pad_top } else { self.rng.uniform(1.0, 8.0 * self.cfg.map) };
            if (x - lv.pad_x).abs() < 4.0f64.max(w / 4.0) {
                continue;
            }
            let blocked = lv.obstacles.iter().any(|&[x0, y0, x1, y1]| {
                x0 < x + half + 1.0 && x1 > x - half - 1.0 && y0 < top + 3.0 && y1 > top - 1.0
            });
            if !blocked {
                return Some((x, top));
            }
        }
        None
    }

    /// Partway through the flight something changes: the pad moves, gravity changes or the wind turns.
    fn switch(&mut self, lv: &mut Level) {
        let secs = self.cfg.flight_steps() as f64 * lv.time_mult * DT;
        lv.switch_at = self.rng.uniform(1.5, 2.0f64.max(0.35 * secs));
        let mut kind = self.rng.integers(1, 4);
        let spot = if kind == 1 { self.new_pad_spot(lv) } else { None };
        let worlds: Vec<f64> =
            WORLDS.iter().map(|w| w.1).filter(|&g| g != lv.gravity && lv.thrust * MAX_THRUST >= 1.35 * g).collect();
        if let (1, Some((x, y))) = (kind, spot) {
            (lv.switch_x, lv.switch_y) = (x, y);
            add_twist(lv, "pad moves");
        } else if kind == 2 && !worlds.is_empty() {
            lv.switch_x = self.rng.choose(&worlds);
            add_twist(lv, "gravity changes");
        } else {
            kind = 3;
            let side = if lv.wind != 0.0 { -lv.wind.signum() } else { self.rng.sign() };
            lv.switch_x = side * self.rng.uniform(2.0, 3.5);
            add_twist(lv, "wind turns");
        }
        lv.switch_kind = kind;
    }

    /// Most flights get one failure: the main engine cuts out briefly, or the side thrusters for longer.
    fn failure(&mut self, lv: &mut Level) {
        lv.fail_for = 0.0;
        if !(self.cfg.failures || lv.checkpoint.is_some()) || self.rng.random() < 0.25 {
            return;
        }
        lv.fail_part = self.rng.integers(1, 3);
        lv.fail_for = if lv.fail_part == 1 { self.rng.uniform(0.4, 1.0) } else { self.rng.uniform(1.0, 2.5) };
        let latest = self.cfg.flight_steps() as f64 * lv.time_mult * DT * 0.6;
        lv.fail_at = self.rng.uniform(1.0, 1.5f64.max(latest));
    }

    /// A random start is well away from every block and not hanging just above the pad.
    fn clear(lv: &Level, sx: f64, sy: f64) -> bool {
        let m = SPAWN_CLEAR;
        if lv.obstacles.iter().any(|&[x0, y0, x1, y1]| x0 - m < sx && sx < x1 + m && y0 - m < sy && sy < y1 + m) {
            return false;
        }
        !((sx - lv.pad_x).abs() < lv.pad_w / 2.0 + 2.0 && sy < lv.pad_top + 6.0)
    }

    fn make(&mut self, n: usize, lv: &mut Level) {
        match n {
            14 => {
                // the finale: any earlier level's layout, and partway through the flight something switches
                let base = self.rng.integers(2, 13) as usize;
                self.make(base, lv);
                lv.twist = LEVEL_NAMES[base - 1].to_string();
                if self.rng.random() < 0.5 {
                    let c = self.rng.choose(&CURVEBALLS);
                    self.curveball(lv, c);
                }
                self.switch(lv);
            }
            13 => {
                let w = self.rng.uniform(2.5, 3.5);
                self.pad(lv, w, None);
                self.spawn(lv, None, None);
                let b = self.rng.integers(0, 3);
                self.blocks(lv, b);
                let k = self.rng.integers(1, 3) as usize;
                // rng.choice(CURVEBALLS, size=k, replace=False): k different ones in random order
                let mut pool = CURVEBALLS.to_vec();
                for i in 0..k {
                    let j = self.rng.integers(i as i64, pool.len() as i64) as usize;
                    pool.swap(i, j);
                    self.curveball(lv, pool[i]);
                }
            }
            12 => self.mission(lv),
            1 => {
                self.pad(lv, 4.0, Some((1.0, 4.0)));
                self.near_pad(lv);
            }
            2..=4 => {
                let w = if n != 3 { 3.5 } else { self.rng.uniform(1.6, 2.2) };
                self.pad(lv, w, None);
                self.spawn(lv, None, None);
                if n == 4 {
                    self.wind(lv, 2.5);
                }
            }
            5 => {
                let w = self.rng.uniform(2.2, 3.5);
                self.pad(lv, w, None);
                self.spawn(lv, None, None);
                let b = self.rng.integers(1, 4);
                self.blocks(lv, b);
            }
            6 => {
                self.gap(lv);
                self.spawn(lv, None, None);
            }
            7 => {
                let w = self.rng.uniform(2.5, 3.5);
                self.pad(lv, w, None);
                let s = self.rng.sign();
                lv.pad_vx = s * self.rng.uniform(0.5, 1.5);
                self.spawn(lv, None, None);
            }
            8 | 9 => {
                let w = self.rng.uniform(2.5, 3.5);
                self.pad(lv, w, None);
                self.world(lv);
                if n == 9 {
                    self.fuel(lv);
                }
                self.spawn(lv, None, None);
            }
            10 => {
                self.sea(lv);
                self.spawn(lv, None, None);
                if self.rng.random() < 0.5 {
                    self.wind(lv, 1.5);
                }
            }
            _ => {
                let r = self.rng.random();
                if r < 0.25 {
                    self.sea(lv);
                } else if r < 0.6 {
                    self.gap(lv);
                } else {
                    let w = self.rng.uniform(2.0, 3.5);
                    self.pad(lv, w, None);
                }
                self.spawn(lv, None, None);
                if lv.obstacles.is_empty() && lv.bob_amp == 0.0 {
                    let b = self.rng.integers(0, 3);
                    self.blocks(lv, b);
                }
                if self.rng.random() < 0.5 {
                    self.wind(lv, 2.0);
                }
                if self.rng.random() < 0.4 && lv.bob_amp == 0.0 {
                    let s = self.rng.sign();
                    lv.pad_vx = s * self.rng.uniform(0.3, 1.0);
                }
                if self.rng.random() < 0.5 {
                    self.world(lv);
                }
                if self.rng.random() < 0.4 {
                    self.fuel(lv);
                }
            }
        }
    }
}

fn add_twist(lv: &mut Level, text: &str) {
    lv.twist = if lv.twist.is_empty() { text.to_string() } else { format!("{}, {}", lv.twist, text) };
}

/// A new random layout for level n (1 to 14).
pub fn make_level(n: usize, rng: &mut Rng, cfg: &Cfg) -> Level {
    let mut lv = Level::new(cfg);
    lv.name = LEVEL_NAMES.get(n.wrapping_sub(1)).unwrap_or(&"?").to_string();
    let mut g = Gen { rng, cfg: *cfg };
    g.make(n, &mut lv);
    if cfg.surprises && n < 13 && g.rng.random() < 0.5 {
        let c = g.rng.choose(&[Curveball::WeakEngine, Curveball::Tumble, Curveball::Leak, Curveball::Switch]);
        g.curveball(&mut lv, c);
    }
    g.failure(&mut lv);
    lv
}

/// New start position and speed on an existing layout, clear of its blocks (and a new engine failure).
pub fn respawn(lv: &mut Level, n: usize, rng: &mut Rng, cfg: &Cfg) {
    let mut g = Gen { rng, cfg: *cfg };
    g.failure(lv);
    if lv.checkpoint.is_some() {
        return; // the mission always starts on the pad
    }
    if cfg.random_spawn {
        for _ in 0..50 {
            g.spawn(lv, None, Some((6.0, cfg.h() - 3.0)));
            if Gen::clear(lv, lv.spawn.0, lv.spawn.1) {
                return;
            }
        }
    }
    for _ in 0..20 {
        if n == 1 {
            g.near_pad(lv);
        } else {
            g.spawn(lv, None, None);
        }
        let (sx, sy) = lv.spawn;
        if !lv
            .obstacles
            .iter()
            .any(|&[x0, y0, x1, y1]| x0 - 2.0 < sx && sx < x1 + 2.0 && y0 - 4.0 < sy && sy < y1 + 4.0)
        {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_count_rounds_halves_to_even() {
        // map 1.5: 2 blocks * 2.25 = 4.5 -> Python round() gives 4, not 5
        assert_eq!((2.0f64 * 2.25).round_ties_even(), 4.0);
        assert_eq!((3.0f64 * 2.25).round_ties_even(), 7.0);
    }

    #[test]
    fn uniform_accepts_reversed_and_empty_ranges_like_numpy() {
        let mut r = Rng::new(1);
        assert_eq!(r.uniform(2.0, 2.0), 2.0);
        let v = r.uniform(3.0, 1.0);
        assert!((1.0..=3.0).contains(&v));
    }

    #[test]
    fn every_level_follows_its_rules() {
        for cfg in [Cfg::default(), Cfg { map: 3.0, surprises: true, failures: true, ..Cfg::default() }] {
            let mut rng = Rng::new(7);
            let (w, h) = (cfg.w(), cfg.h());
            for n in 1..=TOP_LEVEL {
                for _ in 0..300 {
                    let mut lv = make_level(n, &mut rng, &cfg);
                    let half = lv.pad_w / 2.0;
                    assert!(lv.pad_x - half >= 1.0 - 1e-9 && lv.pad_x + half <= w - 1.0 + 1e-9, "pad off map on {n}");
                    assert!(
                        lv.spawn.0 > 0.0 && lv.spawn.0 < w && lv.spawn.1 > 0.0 && lv.spawn.1 < h,
                        "spawn off map on {n}"
                    );
                    assert!(lv.obstacles.iter().all(|r| r[0] >= 0.0 && r[2] <= w + 1e-9), "block off map on {n}");
                    assert_eq!(lv.checkpoint.is_some(), n == 12 || (n == 14 && lv.twist.starts_with("Moon")));
                    if n == 14 {
                        assert!((1..=3).contains(&lv.switch_kind) && lv.switch_at >= 1.5);
                    }
                    if lv.fail_for > 0.0 {
                        assert!((1..=2).contains(&lv.fail_part));
                    }
                    respawn(&mut lv, n, &mut rng, &cfg);
                }
            }
        }
    }

    #[test]
    fn random_spawns_stay_clear_of_blocks() {
        let cfg = Cfg { random_spawn: true, ..Cfg::default() };
        let mut rng = Rng::new(3);
        let (mut clear, mut total) = (0, 0);
        for _ in 0..2000 {
            let mut lv = make_level(5, &mut rng, &cfg);
            respawn(&mut lv, 5, &mut rng, &cfg);
            total += 1;
            clear += Gen::clear(&lv, lv.spawn.0, lv.spawn.1) as i32;
        }
        assert!(clear as f64 / total as f64 > 0.98, "{clear} of {total} random spawns clear");
    }
}
