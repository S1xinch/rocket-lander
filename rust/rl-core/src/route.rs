//! Shortest route distance to the pad around obstacles, ported from sim.RouteMap.
//! The numbers must match Python's bit for bit where possible: same sweep order, same running sums,
//! same rounding for ties, float32 storage, float64 queries.

use crate::sim::{CP_RADIUS, Cfg, GRID, LAND_HEIGHT, Level, MARGIN_X, MARGIN_Y, Rect, pmax, pmin};
use std::collections::HashMap;
use std::sync::Arc;

type Key = (u64, u64, u64, Vec<u64>, Option<(u64, u64)>);
type Maps = (Arc<[f32]>, Arc<[f32]>); // dist (ny*nx), dir (ny*nx*2)

#[derive(Clone)]
pub struct RouteMap {
    pub x0: f64,
    pub ny: usize,
    pub nx: usize,
    w: f64,
    pub dist: Arc<[f32]>,
    pub dir: Arc<[f32]>,
    key: Option<Key>,
    cache: HashMap<Key, Maps>,
    wide: HashMap<(u64, u64), RouteMap>, // shares Python's 16-entry budget with `cache`
}

const SHIFTS: [(isize, isize, f64); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.414),
    (-1, 1, 1.414),
    (1, -1, 1.414),
    (1, 1, 1.414),
];

/// numpy's x.round(6): rint(x * 1e6) / 1e6, halves to even.
fn round6(x: f64) -> f64 {
    (x * 1e6).round_ties_even() / 1e6
}

impl RouteMap {
    pub fn new(cfg: &Cfg) -> Self {
        Self::with_width(cfg, 0.0, cfg.w())
    }

    fn with_width(cfg: &Cfg, x0: f64, width: f64) -> Self {
        let (ny, nx) = ((cfg.h() / GRID) as usize, (width / GRID) as usize);
        RouteMap {
            x0,
            ny,
            nx,
            w: cfg.w(),
            dist: Arc::from(vec![]),
            dir: Arc::from(vec![]),
            key: None,
            cache: HashMap::new(),
            wide: HashMap::new(),
        }
    }

    fn cx(&self, j: usize) -> f64 {
        self.x0 + (j as f64 + 0.5) * GRID
    }
    fn cy(i: usize) -> f64 {
        (i as f64 + 0.5) * GRID
    }

    /// Route to the pad, or to goal (x, y) instead when given (a checkpoint). `solids` ends with the pad.
    pub fn build(&mut self, level: &Level, solids: &[Rect], goal: Option<(f64, f64)>) {
        let slot = (level.pad_x * 2.0).round_ties_even() / 2.0;
        let blocks = solids[..solids.len() - 1].iter().flatten().map(|v| v.to_bits()).collect();
        let key: Key = (
            slot.to_bits(),
            level.pad_top.to_bits(),
            level.pad_w.to_bits(),
            blocks,
            goal.map(|(x, y)| (x.to_bits(), y.to_bits())),
        );
        if self.key.as_ref() == Some(&key) {
            return;
        }
        self.key = Some(key.clone());
        if let Some((d, r)) = self.cache.get(&key) {
            (self.dist, self.dir) = (d.clone(), r.clone());
            return;
        }
        let (ny, nx) = (self.ny, self.nx);
        if level.pad_vx != 0.0 && solids.len() == 1 && goal.is_none() {
            // moving pad, no blocks: the map just slides with the pad, so cut it out of one wide map
            let w = self.w;
            let tkey = (level.pad_top.to_bits(), level.pad_w.to_bits());
            let wide = self.wide.entry(tkey).or_insert_with(|| {
                let cfg = Cfg { map: w / 20.0, ..Cfg::default() };
                let mut wide = RouteMap::with_width(&cfg, -w, 3.0 * w);
                let mut centred = Level::new(&cfg);
                (centred.pad_x, centred.pad_top, centred.pad_w) = (w / 2.0, level.pad_top, level.pad_w);
                wide.build(&centred, &[centred.pad_rect()], None);
                wide
            });
            let s = ((slot - w / 2.0) / GRID).round_ties_even() as isize;
            let c0 = (nx as isize - s) as usize; // Python slices [:, nx - s : 2 nx - s]
            let wnx = wide.nx;
            let mut dist = Vec::with_capacity(ny * nx);
            let mut dir = Vec::with_capacity(ny * nx * 2);
            for i in 0..ny {
                dist.extend_from_slice(&wide.dist[i * wnx + c0..i * wnx + c0 + nx]);
                dir.extend_from_slice(&wide.dir[2 * (i * wnx + c0)..2 * (i * wnx + c0 + nx)]);
            }
            (self.dist, self.dir) = (dist.into(), dir.into());
            return;
        }
        let mut pad_x = level.pad_x;
        let mut solids = solids.to_vec();
        if level.pad_vx != 0.0 {
            // moving pad: build for its half-metre slot so every rocket in that slot gets the same map
            pad_x = slot;
            let last = solids.len() - 1;
            (solids[last][0], solids[last][2]) = (pad_x - level.pad_w / 2.0, pad_x + level.pad_w / 2.0);
        }
        let mut cost = vec![1.0f64; ny * nx];
        for &[x0, y0, x1, y1] in &solids {
            for i in 0..ny {
                let cy = Self::cy(i);
                for j in 0..nx {
                    let cx = self.cx(j);
                    let c = &mut cost[i * nx + j];
                    if cx > x0 - MARGIN_X && cx < x1 + MARGIN_X && cy > y0 - MARGIN_Y && cy < y1 + MARGIN_Y {
                        *c = c.max(4.0);
                    }
                    if cx > x0 && cx < x1 && cy > y0 && cy < y1 {
                        *c = 1000.0;
                    }
                }
            }
        }
        let n = ny * nx;
        let mut flat = vec![f64::INFINITY; n + 1]; // the grid plus one inf cell that off-grid entries point at
        let ty = ((level.pad_top + LAND_HEIGHT) / GRID) as usize;
        let ty = ty.min(ny - 1);
        let (gx0, gx1) = (pad_x - level.pad_w / 2.0 + 0.4, pad_x + level.pad_w / 2.0 - 0.4);
        let mut cols: Vec<usize> = (0..nx).filter(|&j| self.cx(j) >= gx0 && self.cx(j) <= gx1).collect();
        if cols.is_empty() {
            let j = ((pad_x - self.x0) / GRID) as i64; // int() truncates toward zero, like `as`
            cols.push(j.max(0).min(nx as i64 - 1) as usize);
        }
        match goal {
            Some((gx, gy)) => {
                for i in 0..ny {
                    for j in 0..nx {
                        if (self.cx(j) - gx).hypot(Self::cy(i) - gy) < CP_RADIUS {
                            flat[i * nx + j] = 0.0;
                        }
                    }
                }
            }
            None => cols.iter().for_each(|&j| flat[ty * nx + j] = 0.0),
        }
        // edge weight from each cell to its neighbour in each direction; off-grid neighbours cost 1000
        let cost_at = |i: isize, j: isize| {
            if i < 0 || j < 0 || i >= ny as isize || j >= nx as isize {
                1000.0
            } else {
                cost[i as usize * nx + j as usize]
            }
        };
        let mut wts = vec![vec![0.0f64; n + 1]; 8]; // + a trailing 0 for off-grid entries
        for (k, &(dy, dx, step)) in SHIFTS.iter().enumerate() {
            for i in 0..ny {
                for j in 0..nx {
                    let nb = cost_at(i as isize + dy, j as isize + dx);
                    wts[k][i * nx + j] = step * GRID * (cost[i * nx + j] + nb) / 2.0;
                }
            }
        }
        // each line is relaxed end to end in one go, both ways; a few rounds settle the routes that turn
        let runs = runs(ny, nx, &wts);
        for _ in 0..4 * (nx + ny) {
            let before = flat.clone();
            for (cells, csum) in &runs {
                let mut m = f64::INFINITY;
                for (&c, &cs) in cells.iter().zip(csum) {
                    if c == LINE_START {
                        m = f64::INFINITY;
                        continue;
                    }
                    let v = flat[c];
                    m = np_min_acc(m, v - cs);
                    let nv = np_min_acc(v, m + cs);
                    if c < n {
                        flat[c] = nv;
                    }
                }
            }
            // running sums can wobble the last bit, so not exact equality (NaN from inf - inf counts as no change)
            if !before.iter().zip(&flat).any(|(b, f)| b - f > 1e-9) {
                break;
            }
        }
        let d = &mut flat[..n];
        // route arrow: follow the cheapest next cell a few steps ahead and point at it
        let at = |d: &[f64], i: isize, j: isize| {
            if i < 0 || j < 0 || i >= ny as isize || j >= nx as isize {
                f64::INFINITY
            } else {
                d[i as usize * nx + j as usize]
            }
        };
        let mut par = vec![(0usize, 0usize); n];
        for i in 0..ny {
            for j in 0..nx {
                let p = i * nx + j;
                let mut best = 0;
                let mut best_v = f64::INFINITY;
                for (k, &(dy, dx, _)) in SHIFTS.iter().enumerate() {
                    let v = round6(at(d, i as isize + dy, j as isize + dx) + wts[k][p]);
                    if k == 0 || v < best_v {
                        (best, best_v) = (k, v); // np.argmin: the first of equal values wins
                    }
                }
                let (dy, dx, _) = SHIFTS[best];
                par[p] = if d[p] <= 0.0 {
                    (i, j)
                } else {
                    (
                        (i as isize + dy).clamp(0, ny as isize - 1) as usize,
                        (j as isize + dx).clamp(0, nx as isize - 1) as usize,
                    )
                };
            }
        }
        let mut dir = vec![0.0f32; 2 * n];
        for i in 0..ny {
            for j in 0..nx {
                let (mut wy, mut wx) = (i, j);
                for _ in 0..6 {
                    (wy, wx) = par[wy * nx + wx];
                }
                let (vx, vy) = (self.cx(wx) - self.cx(j), Self::cy(wy) - Self::cy(i));
                let nrm = vx.hypot(vy);
                let (vx, vy) = if nrm > 0.0 { (vx / nrm.max(1e-9), vy / nrm.max(1e-9)) } else { (0.0, -1.0) };
                (dir[2 * (i * nx + j)], dir[2 * (i * nx + j) + 1]) = (vx as f32, vy as f32);
            }
        }
        let far = d.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max) + 50.0;
        let dist: Vec<f32> = d.iter().map(|&v| if v.is_finite() { v } else { far } as f32).collect();
        (self.dist, self.dir) = (dist.into(), dir.into());
        if self.cache.len() + self.wide.len() > 16 {
            self.cache.clear();
            self.wide.clear();
        }
        self.cache.insert(key, (self.dist.clone(), self.dir.clone()));
    }

    /// Route distance (bilinear, float64 maths) and arrow (nearest cell) at (x, y).
    pub fn query(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let fx = pmin(pmax(x / GRID - 0.5, 0.0), self.nx as f64 - 1.001);
        let fy = pmin(pmax(y / GRID - 0.5, 0.0), self.ny as f64 - 1.001);
        let (j, i) = (fx as usize, fy as usize);
        let (tx, ty) = (fx - j as f64, fy - i as f64);
        let nx = self.nx;
        let d = |a: usize, b: usize| self.dist[(i + a) * nx + j + b] as f64;
        let val = (1.0 - tx) * (1.0 - ty) * d(0, 0)
            + tx * (1.0 - ty) * d(0, 1)
            + (1.0 - tx) * ty * d(1, 0)
            + tx * ty * d(1, 1);
        let k = 2 * (fy.round_ties_even() as usize * nx + fx.round_ties_even() as usize);
        (val, self.dir[k] as f64, self.dir[k + 1] as f64)
    }
}

/// np.minimum for the sweeps, where NaN would spread (it can't arise here, but numpy would keep it).
fn np_min_acc(a: f64, b: f64) -> f64 {
    crate::sim::np_min(a, b)
}

/// The 8 relaxation runs Python builds from sim._lines: every column, row and both diagonals, each walked
/// forwards with one edge direction and backwards with the opposite one. Each run is a list of lines,
/// flattened here into (cells, running edge cost) with the line breaks kept by resetting at each line start.
fn runs(ny: usize, nx: usize, wts: &[Vec<f64>]) -> Vec<(Vec<usize>, Vec<f64>)> {
    let n = ny * nx;
    let off = n; // the trailing inf cell / zero weight, Python's index -1
    let cell = |i: usize, x: isize| if x >= 0 && (x as usize) < nx { i * nx + x as usize } else { off };
    // lines as cell lists: down (columns), right (rows), down-right and down-left diagonals
    let down: Vec<Vec<usize>> = (0..nx).map(|j| (0..ny).map(|i| i * nx + j).collect()).collect();
    let right: Vec<Vec<usize>> = (0..ny).map(|i| (0..nx).map(|j| i * nx + j).collect()).collect();
    let width = nx + ny - 1;
    let dr: Vec<Vec<usize>> =
        (0..width).map(|c| (0..ny).map(|y| cell(y, c as isize - (ny as isize - 1) + y as isize)).collect()).collect();
    let dl: Vec<Vec<usize>> = (0..width).map(|c| (0..ny).map(|y| cell(y, c as isize - y as isize)).collect()).collect();
    let mut out = vec![];
    // SHIFTS: 0 up, 1 down, 2 left, 3 right, 4 up-left, 5 up-right, 6 down-left, 7 down-right
    for (lines, f, r) in [(down, 0, 1), (right, 2, 3), (dr, 4, 7), (dl, 5, 6)] {
        for (k, rev) in [(f, false), (r, true)] {
            let mut cells = vec![];
            let mut csum = vec![];
            for line in &lines {
                let ordered: Vec<usize> = if rev { line.iter().rev().copied().collect() } else { line.clone() };
                let mut s = 0.0;
                cells.push(LINE_START);
                csum.push(0.0);
                for &c in &ordered {
                    s += if c == off { 0.0 } else { wts[k][c] };
                    cells.push(c);
                    csum.push(s);
                }
            }
            out.push((cells, csum));
        }
    }
    out
}

const LINE_START: usize = usize::MAX;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round6_halves_to_even_like_numpy() {
        assert_eq!(round6(0.0000025), 0.000002); // 2.5e-6 * 1e6 = 2.5 -> 2
        assert_eq!(round6(0.0000035), 0.000004);
        assert_eq!(round6(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn pad_slot_rounds_halves_to_even() {
        // Python: round(10.25 * 2) / 2 == 10.0 and round(10.75 * 2) / 2 == 11.0
        assert_eq!((10.25f64 * 2.0).round_ties_even() / 2.0, 10.0);
        assert_eq!((10.75f64 * 2.0).round_ties_even() / 2.0, 11.0);
        assert_eq!((10.25f64 * 2.0).round() / 2.0, 10.5); // the trap
    }
}
