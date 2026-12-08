//! Draws a neural network live (the rocket's or a creature's), explains whatever point you hover, and graphs one
//! output against one input with a polynomial that matches it (brainview.py).

use crate::theme::Theme;
use crate::view::font;
use eframe::egui::{self, Align2, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2, pos2, vec2};
use rl_core::nn::Tensor;
use rl_core::sim::{K_OBS, N_RAYS};
use std::collections::VecDeque;

const EDGES_PER_LAYER: f32 = 260.0; // connections drawn per layer at normal zoom; zooming in shows more
const MAX_ZOOM: f32 = 20.0;
pub const GRAPH_H: f32 = 200.0; // height of the graph strip under the diagram
const CHAIN_WIDTH: usize = 6; // a traced chain keeps this many strongest links per layer on each side
const DEGREE: usize = 5; // polynomial degree; 5 matched every one-input curve we tried to within 0.02

pub fn rocket_inputs() -> Vec<String> {
    let mut v: Vec<String> = [
        "Speed sideways",
        "Speed up/down",
        "Tilt (sin)",
        "Tilt (cos)",
        "Spin",
        "Position across",
        "Height",
        "Wind",
        "Target: distance across",
        "Target: distance down",
        "Pad speed",
        "Pad width",
        "Speed compared to pad",
        "Route arrow across",
        "Route arrow up/down",
        "Route distance",
        "Wind changing",
        "Gravity",
        "Fuel left",
        "Pad speed up/down",
    ]
    .map(String::from)
    .to_vec();
    v.extend((0..N_RAYS).map(|i| format!("Distance sensor {}°", i * 360 / N_RAYS)));
    for k in 0..K_OBS {
        for f in ["distance across", "distance up/down", "width", "height"] {
            v.push(format!("Block {}: {f}", k + 1));
        }
    }
    v.extend(["Main engine out", "Side thrusters out", "Checkpoint to go"].map(String::from));
    v
}

pub fn rocket_label(k: usize, v: f64) -> String {
    match k {
        0 => format!("Throttle {}%", ((v + 1.0) * 50.0) as i64),
        1 => format!("Engine {:+.0}%", v * 100.0),
        _ => format!("Side {:+.0}%", v * 100.0),
    }
}

/// One layer: a row-major (inputs x outputs) weight matrix and a bias.
pub struct Layer {
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
}

impl Layer {
    fn at(&self, i: usize, j: usize) -> f64 {
        self.w[i * self.cols + j]
    }
}

pub fn from_tensors(t: &[Tensor]) -> Vec<Layer> {
    t.as_chunks::<2>()
        .0
        .iter()
        .map(|p| Layer {
            w: p[0].data.iter().map(|&x| x as f64).collect(),
            b: p[1].data.iter().map(|&x| x as f64).collect(),
            rows: p[0].rows(),
            cols: p[0].cols(),
        })
        .collect()
}

pub fn from_brain(b: &rl_core::creatures::Brain) -> Vec<Layer> {
    b.layers
        .iter()
        .enumerate()
        .map(|(i, (w, bias))| Layer { w: w.clone(), b: bias.clone(), rows: b.sizes[i], cols: b.sizes[i + 1] })
        .collect()
}

fn mix(c: Color32, t: f32, base: Color32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let m = |a: u8, b: u8| (b as f32 + (a as f32 - b as f32) * t) as u8;
    Color32::from_rgb(m(c.r(), base.r()), m(c.g(), base.g()), m(c.b(), base.b()))
}

fn forward(layers: &[Layer], obs: &[f64], last_tanh: bool) -> Vec<Vec<f64>> {
    let mut acts = vec![obs.to_vec()];
    for (i, l) in layers.iter().enumerate() {
        let x = acts.last().unwrap();
        let mut y = l.b.clone();
        for (r, &xi) in x.iter().enumerate().take(l.rows) {
            for (o, &w) in y.iter_mut().zip(&l.w[r * l.cols..(r + 1) * l.cols]) {
                *o += xi * w;
            }
        }
        let squash = i < layers.len() - 1 || last_tanh;
        y.iter_mut().for_each(|v| *v = if squash { v.tanh() } else { v.clamp(-1.0, 1.0) });
        acts.push(y);
    }
    acts
}

/// Least-squares polynomial (highest power first, like np.polyfit), on x scaled to [-1, 1] for a well-conditioned solve.
fn polyfit(xs: &[f64], ys: &[f64], deg: usize) -> Vec<f64> {
    let s = xs.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-12);
    let n = deg + 1;
    let mut a = vec![vec![0.0; n + 1]; n]; // normal equations, powers lowest first
    for (&x, &y) in xs.iter().zip(ys) {
        let u = x / s;
        let pw: Vec<f64> = (0..n).map(|k| u.powi(k as i32)).collect();
        for r in 0..n {
            for c in 0..n {
                a[r][c] += pw[r] * pw[c];
            }
            a[r][n] += pw[r] * y;
        }
    }
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, piv);
        for r in 0..n {
            if r != col && a[col][col] != 0.0 {
                let f = a[r][col] / a[col][col];
                for c in col..=n {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    let low: Vec<f64> =
        (0..n).map(|k| if a[k][k] != 0.0 { a[k][n] / a[k][k] / s.powi(k as i32) } else { 0.0 }).collect();
    low.into_iter().rev().collect()
}

fn polyval(coef: &[f64], x: f64) -> f64 {
    coef.iter().fold(0.0, |acc, &c| acc * x + c)
}

/// '0.12 + 0.80x − 0.30x²' from polyfit coefficients (highest power first); tiny terms left out.
fn formula(coef: &[f64]) -> String {
    const SUP: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    let deg = coef.len() - 1;
    let mut terms: Vec<(bool, String)> = vec![];
    for (i, &c) in coef.iter().enumerate() {
        let p = deg - i;
        if c.abs() < 0.005 {
            continue;
        }
        let pow = match p {
            0 => String::new(),
            1 => "x".into(),
            _ => format!("x{}", p.to_string().chars().map(|d| SUP[d as usize - '0' as usize]).collect::<String>()),
        };
        terms.push((c < 0.0, format!("{:.2}{pow}", c.abs())));
    }
    terms.reverse(); // lowest power first reads more naturally
    let Some((neg, first)) = terms.first() else { return "0".into() };
    let mut out = format!("{}{first}", if *neg { "−" } else { "" });
    for (neg, mag) in &terms[1..] {
        out += &format!("{}{mag}", if *neg { " − " } else { " + " });
    }
    out
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-9)).clamp(0.0, 1.0);
    (a + ab * t - p).length()
}

pub struct BrainView {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    last_tanh: bool,
    label: fn(usize, f64) -> String,
    pick: [usize; 2], // the input and output the graph shows
    zoom: f32,
    pan: Vec2,
    live: bool,                    // lines show what flows right now (weight x value), not just weight
    focus: Option<(usize, usize)>, // (layer, index) of the dot whose chain is traced
    values: VecDeque<f64>,         // the critic's recent guesses, for the confidence meter
}

impl BrainView {
    pub fn new(inputs: Vec<String>, outputs: Vec<String>, last_tanh: bool, label: fn(usize, f64) -> String) -> Self {
        BrainView {
            inputs,
            outputs,
            last_tanh,
            label,
            pick: [0, 0],
            zoom: 1.0,
            pan: Vec2::ZERO,
            live: true,
            focus: None,
            values: VecDeque::new(),
        }
    }

    pub fn rocket() -> Self {
        BrainView::new(
            rocket_inputs(),
            ["Throttle", "Engine angle", "Side thrusters"].map(String::from).to_vec(),
            false,
            rocket_label,
        )
    }

    fn name_of(&self, n_cols: usize, li: usize, k: usize) -> String {
        if li == 0 {
            self.inputs.get(k).cloned().unwrap_or(format!("input {k}"))
        } else if li == n_cols - 1 {
            self.outputs.get(k).cloned().unwrap_or(format!("output {k}"))
        } else {
            format!("H{li} #{}", k + 1)
        }
    }

    fn layer_name(n_cols: usize, li: usize) -> String {
        if li == 0 {
            "Inputs".into()
        } else if li == n_cols - 1 {
            "Outputs".into()
        } else {
            format!("Hidden layer {li}")
        }
    }

    fn layout(sizes: &[usize], rect: Rect) -> Vec<Vec<Pos2>> {
        let (left, right) = (rect.left() + 185.0, rect.right() - 165.0);
        let (top, bottom) = (rect.top() + 30.0, rect.bottom() - 46.0); // clear of the column titles and controls
        sizes
            .iter()
            .enumerate()
            .map(|(li, &n)| {
                let x = left + (right - left) * li as f32 / (sizes.len() - 1) as f32;
                if n == 1 {
                    return vec![pos2(x, (top + bottom) / 2.0)];
                }
                let span = if n <= 4 { (bottom - top).min(n as f32 * 26.0) } else { bottom - top };
                let start = (top + bottom - span) / 2.0;
                (0..n).map(|k| pos2(x, start + span * k as f32 / (n - 1) as f32)).collect()
            })
            .collect()
    }

    fn flow(&self, l: &Layer, acts: &[f64], i: usize, j: usize) -> f64 {
        (l.at(i, j) * if self.live { acts[i] } else { 1.0 }).abs()
    }

    /// Per layer: (from, to, strength -1..1) for the k strongest connections.
    fn strongest(&self, layers: &[Layer], acts: &[Vec<f64>], k: usize) -> Vec<Vec<(usize, usize, f32)>> {
        layers
            .iter()
            .enumerate()
            .map(|(li, l)| {
                let mut all: Vec<(f64, usize)> =
                    (0..l.rows * l.cols).map(|e| (self.flow(l, &acts[li], e / l.cols, e % l.cols), e)).collect();
                let n = k.min(all.len());
                if n < all.len() {
                    all.select_nth_unstable_by(n, |a, b| b.0.total_cmp(&a.0));
                    all.truncate(n);
                }
                let top = all.iter().fold(0.0f64, |m, e| m.max(e.0));
                let top = if top > 0.0 { top } else { 1.0 };
                all.iter()
                    .map(|&(f, e)| {
                        let (i, j) = (e / l.cols, e % l.cols);
                        let sign = (l.at(i, j) * if self.live { acts[li][i] } else { 1.0 }).signum();
                        (i, j, (sign * f / top) as f32)
                    })
                    .collect()
            })
            .collect()
    }

    /// The strongest paths through dot k of layer li: per layer, the CHAIN_WIDTH strongest links into the dots
    /// found so far (walking back to the inputs) and out of them (walking on to the outputs).
    fn chain(&self, layers: &[Layer], acts: &[Vec<f64>], li: usize, k: usize) -> Vec<(usize, Vec<(usize, usize)>)> {
        let mut out = vec![];
        let mut back = vec![k];
        for l in (0..li).rev() {
            let mut cand: Vec<(f64, usize, usize)> = (0..layers[l].rows)
                .flat_map(|i| back.iter().map(move |&j| (i, j)))
                .map(|(i, j)| (self.flow(&layers[l], &acts[l], i, j), i, j))
                .collect();
            cand.sort_by(|a, b| b.0.total_cmp(&a.0));
            cand.truncate(CHAIN_WIDTH);
            out.push((l, cand.iter().map(|c| (c.1, c.2)).collect()));
            back = cand.iter().map(|c| c.1).collect();
            back.sort_unstable();
            back.dedup();
        }
        let mut fwd = vec![k];
        for (l, layer) in layers.iter().enumerate().skip(li) {
            let mut cand: Vec<(f64, usize, usize)> = fwd
                .iter()
                .flat_map(|&i| (0..layer.cols).map(move |j| (i, j)))
                .map(|(i, j)| (self.flow(layer, &acts[l], i, j), i, j))
                .collect();
            cand.sort_by(|a, b| b.0.total_cmp(&a.0));
            cand.truncate(CHAIN_WIDTH);
            out.push((l, cand.iter().map(|c| (c.1, c.2)).collect()));
            fwd = cand.iter().map(|c| c.2).collect();
            fwd.sort_unstable();
            fwd.dedup();
        }
        out
    }

    fn to_screen(&self, rect: Rect, p: Pos2) -> Pos2 {
        let c = rect.center();
        c + (p - c) * self.zoom + self.pan
    }

    fn clamp_pan(&mut self, rect: Rect) {
        let lim = (self.zoom - 1.0) * rect.size() / 2.0; // never drag the diagram's edge into view
        self.pan = self.pan.clamp(-lim, lim);
    }

    fn zoom_at(&mut self, rect: Rect, mouse: Pos2, factor: f32) {
        let z = (self.zoom * factor).clamp(1.0, MAX_ZOOM);
        let m = mouse - rect.center();
        self.pan = m - (m - self.pan) * (z / self.zoom);
        self.zoom = z;
        self.clamp_pan(rect);
    }

    /// Draw the network in `full` (the graph takes its bottom GRAPH_H). value: the critic's guess, if any.
    pub fn show(&mut self, ui: &mut Ui, full: Rect, t: &Theme, layers: &[Layer], obs: &[f64], value: Option<f64>) {
        let small = font(13.0, "regular");
        let med = font(16.0, "semibold");
        let p = ui.painter().clone();
        p.rect_filled(full, 0.0, t.panel);
        let rect = Rect::from_min_max(full.min, pos2(full.right(), full.bottom() - GRAPH_H));
        let resp = ui.interact(rect, ui.scope_id().with("brain"), Sense::click_and_drag());
        let mouse = ui.input(|i| i.pointer.hover_pos());
        let inside = mouse.is_some_and(|m| rect.contains(m));
        // scroll zooms, dragging pans, L toggles live signal, 0 resets the zoom
        let (scroll, l_key, zero) =
            ui.input(|i| (i.smooth_scroll_delta.y, i.key_pressed(egui::Key::L), i.key_pressed(egui::Key::Num0)));
        if let (true, Some(m)) = (inside, mouse)
            && scroll != 0.0
        {
            self.zoom_at(rect, m, 1.2f32.powf(scroll / 50.0));
        }
        if resp.dragged() {
            self.pan += resp.drag_delta();
        }
        if l_key {
            self.live = !self.live;
        }
        if zero {
            (self.zoom, self.pan) = (1.0, Vec2::ZERO);
        }
        self.clamp_pan(rect); // the window may have been resized
        let sizes: Vec<usize> = std::iter::once(layers[0].rows).chain(layers.iter().map(|l| l.cols)).collect();
        let n_cols = sizes.len();
        self.pick = [self.pick[0].min(sizes[0] - 1), self.pick[1].min(sizes[n_cols - 1] - 1)];
        let acts = forward(layers, obs, self.last_tanh);
        let pos: Vec<Vec<Pos2>> =
            Self::layout(&sizes, rect).iter().map(|c| c.iter().map(|&q| self.to_screen(rect, q)).collect()).collect();
        if self.focus.is_some_and(|(l, k)| l >= n_cols || k >= sizes[l]) {
            self.focus = None; // a different brain is showing
        }
        let clip = p.with_clip_rect(rect);
        let k = (EDGES_PER_LAYER * self.zoom.sqrt()) as usize;
        let mut best_edge: (f32, Option<(usize, usize, usize)>) = (6.0, None); // an edge counts as hovered within 6 px
        for (li, edges) in self.strongest(layers, &acts, k).iter().enumerate() {
            for &(i, j, m) in edges {
                let (a, b) = (pos[li][i], pos[li + 1][j]);
                if !Rect::from_two_pos(a, b).intersects(rect) {
                    continue;
                }
                let col = if self.focus.is_some() {
                    t.line
                } else {
                    mix(if m > 0.0 { t.pos } else { t.neg }, 0.15 + 0.6 * m.abs(), t.panel)
                };
                clip.line_segment([a, b], Stroke::new(1.0, col));
                if let (true, Some(mp)) = (inside, mouse) {
                    let d = seg_dist(mp, a, b);
                    if d < best_edge.0 {
                        best_edge = (d, Some((li, i, j)));
                    }
                }
            }
        }
        if let Some((fl, fk)) = self.focus {
            for (l, links) in self.chain(layers, &acts, fl, fk) {
                for (i, j) in links {
                    let v = layers[l].at(i, j) * if self.live { acts[l][i] } else { 1.0 };
                    clip.line_segment(
                        [pos[l][i], pos[l + 1][j]],
                        Stroke::new(2.0, if v > 0.0 { t.pos } else { t.neg }),
                    );
                }
            }
        }
        let mut hover: (f32, Option<(usize, usize)>) = (9.0, None);
        for (li, pts) in pos.iter().enumerate() {
            let gap = if pts.len() > 1 { pts[1].y - pts[0].y } else { 99.0 };
            let r = if li == 0 || li == n_cols - 1 { 6.0 } else { (3.0 + gap / 6.0).min(7.0).floor() };
            for (kk, &q) in pts.iter().enumerate() {
                if !rect.expand(10.0).contains(q) {
                    continue;
                }
                let v = acts[li][kk];
                clip.circle_filled(
                    q,
                    r,
                    mix(if v > 0.0 { t.pos } else { t.neg }, 0.25 + 0.75 * v.abs().min(1.0) as f32, t.panel),
                );
                let picked = (li == 0 && kk == self.pick[0]) || (li == n_cols - 1 && kk == self.pick[1]);
                let pk = picked as u8 as f32;
                clip.circle_stroke(q, r + pk, Stroke::new(1.0 + pk, if picked { t.ink } else { t.muted }));
                if li > 0 && li < n_cols - 1 && gap >= 16.0 {
                    clip.text(
                        pos2(q.x + r + 4.0, q.y),
                        Align2::LEFT_CENTER,
                        format!("{v:+.2}"),
                        small.clone(),
                        t.muted,
                    );
                }
                if let (true, Some(mp)) = (inside, mouse) {
                    let d = mp.distance(q);
                    if d < hover.0 {
                        hover = (d, Some((li, kk)));
                    }
                }
            }
        }
        if let Some((fl, fk)) = self.focus {
            clip.circle_stroke(pos[fl][fk], 10.0, Stroke::new(2.0, t.ink));
        }
        // labels for inputs and outputs: every one once there is room
        let gap = if pos[0].len() > 1 { pos[0][1].y - pos[0][0].y } else { 99.0 };
        let step = ((12.0 / gap).ceil() as usize).max(1);
        for (kk, q) in pos[0].iter().enumerate() {
            if kk % step == 0 && rect.top() < q.y && q.y < rect.bottom() {
                clip.text(
                    pos2(q.x - 10.0, q.y),
                    Align2::RIGHT_CENTER,
                    self.name_of(n_cols, 0, kk),
                    small.clone(),
                    t.muted,
                );
            }
        }
        for (kk, q) in pos[n_cols - 1].iter().enumerate() {
            clip.text(
                pos2(q.x + 12.0, q.y),
                Align2::LEFT_CENTER,
                (self.label)(kk, acts[n_cols - 1][kk]),
                med.clone(),
                t.ink,
            );
        }
        let hover = hover.1;
        let edge_hover = if hover.is_none() { best_edge.1 } else { None };
        if let Some((li, i, j)) = edge_hover {
            clip.line_segment([pos[li][i], pos[li + 1][j]], Stroke::new(2.0, t.ink));
        }
        clip.rect_filled(Rect::from_min_size(rect.min, vec2(rect.width(), 22.0)), 0.0, t.panel); // titles stay readable when zoomed
        for (li, pts) in pos.iter().enumerate() {
            clip.text(
                pos2(pts[0].x, rect.top() + 18.0),
                Align2::CENTER_BOTTOM,
                Self::layer_name(n_cols, li),
                small.clone(),
                t.muted,
            );
        }
        // live signal toggle and a hint, bottom left
        clip.rect_filled(Rect::from_min_max(pos2(rect.left(), rect.bottom() - 40.0), rect.max), 0.0, t.panel);
        let label = format!("Live signal: {}", if self.live { "On" } else { "Off" });
        let lw = p.layout_no_wrap(label.clone(), small.clone(), t.ink).size().x;
        let live_btn = Rect::from_min_size(pos2(rect.left() + 12.0, rect.bottom() - 34.0), vec2(lw + 20.0, 26.0));
        clip.rect(
            live_btn,
            CornerRadius::same(4),
            if self.live { t.btn_on } else { t.btn },
            Stroke::new(1.0, t.btn_line),
            StrokeKind::Inside,
        );
        clip.text(
            live_btn.center(),
            Align2::CENTER_CENTER,
            label,
            small.clone(),
            if self.live { t.btn_on_text } else { t.ink },
        );
        let zoom = if self.zoom > 1.0 { format!("Zoom {:.1}x. ", self.zoom) } else { String::new() };
        clip.text(
            pos2(live_btn.right() + 12.0, live_btn.center().y),
            Align2::LEFT_CENTER,
            format!("{zoom}Scroll: zoom. Drag: move. 0: reset. Click a dot: trace its chain."),
            small.clone(),
            t.muted,
        );
        let meter = self.meter(&clip, rect, value, t);
        let on_meter = meter.zip(mouse).is_some_and(|(b, m)| b.contains(m));
        if resp.clicked() {
            if mouse.is_some_and(|m| live_btn.contains(m)) {
                self.live = !self.live;
            } else {
                // clicking a dot traces its chain (click it again or empty space to stop); input and output dots
                // are also picked for the graph
                self.focus = if hover != self.focus { hover } else { None };
                match hover {
                    Some((0, kk)) => self.pick[0] = kk,
                    Some((l, kk)) if l == n_cols - 1 => self.pick[1] = kk,
                    _ => {}
                }
            }
        }
        self.graph(
            &p,
            Rect::from_min_max(
                pos2(full.left() + 16.0, rect.bottom()),
                pos2(full.right() - 16.0, full.bottom() - 12.0),
            ),
            t,
            layers,
            obs,
            n_cols,
        );
        let Some(m) = mouse.filter(|_| inside) else { return };
        let lines = if on_meter {
            [
                "Confidence",
                "The critic's guess of the reward still to come",
                "on this flight. It's the brain's teacher during",
                "training. It drops just before a crash and",
                "climbs when a landing is lined up.",
            ]
            .map(String::from)
            .to_vec()
        } else if let Some((li, kk)) = hover {
            p.circle_stroke(pos[li][kk], 9.0, Stroke::new(2.0, t.ink));
            self.describe(layers, &acts, n_cols, li, kk)
        } else if let Some((li, i, j)) = edge_hover {
            let (w, v) = (layers[li].at(i, j), acts[li][i]);
            vec![
                "Connection".into(),
                format!("{} → {}", self.name_of(n_cols, li, i), self.name_of(n_cols, li + 1, j)),
                format!("Weight: {w:+.3}"),
                format!("Signal now: {v:+.2} x {w:+.2} = {:+.2}", v * w),
                "Positive pushes the next dot up, negative pushes it down".into(),
            ]
        } else {
            return;
        };
        tooltip(&p, full, m, &lines, t);
    }

    /// Confidence: the critic's live guess and its last few seconds, top right of the diagram. Returns its box.
    fn meter(&mut self, p: &egui::Painter, rect: Rect, value: Option<f64>, t: &Theme) -> Option<Rect> {
        let Some(v) = value else {
            self.values.clear();
            return None;
        };
        self.values.push_back(v);
        if self.values.len() > 300 {
            self.values.pop_front();
        }
        let small = font(13.0, "regular");
        let b = Rect::from_min_size(pos2(rect.right() - 182.0, rect.top() + 26.0), vec2(170.0, 84.0));
        p.rect(b, CornerRadius::same(4), t.card, Stroke::new(1.0, t.line), StrokeKind::Inside);
        p.text(b.min + vec2(10.0, 6.0), Align2::LEFT_TOP, "Confidence", small.clone(), t.muted);
        p.text(pos2(b.right() - 10.0, b.top() + 6.0), Align2::RIGHT_TOP, format!("{v:+.1}"), small, t.ink);
        let lo = self.values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = self.values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mid, span) = ((lo + hi) / 2.0, (hi - lo).max(1.0)); // never stretch tiny wobbles to full height
        let plot = Rect::from_min_size(b.min + vec2(10.0, 30.0), vec2(b.width() - 20.0, b.height() - 40.0));
        let pts: Vec<Pos2> = self
            .values
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                pos2(
                    plot.left() + plot.width() * i as f32 / 299.0,
                    plot.center().y - ((x - mid) / span) as f32 * plot.height(),
                )
            })
            .collect();
        if pts.len() > 1 {
            p.line(pts, Stroke::new(2.0, t.accent));
        }
        Some(b)
    }

    /// The picked output against the picked input: the real curve, and a polynomial drawn over it.
    fn graph(&self, p: &egui::Painter, b: Rect, t: &Theme, layers: &[Layer], obs: &[f64], n_cols: usize) {
        let (small, med) = (font(13.0, "regular"), font(16.0, "semibold"));
        let [k, m] = self.pick;
        let now = obs[k];
        let (lo, hi) = ((now - 0.5).min(-1.0), (now + 0.5).max(1.0));
        let xs: Vec<f64> = (0..120).map(|i| lo + (hi - lo) * i as f64 / 119.0).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let mut o = obs.to_vec();
                o[k] = x;
                forward(layers, &o, self.last_tanh).pop().unwrap()[m]
            })
            .collect();
        let coef = polyfit(&xs, &ys, DEGREE);
        let fit: Vec<f64> = xs.iter().map(|&x| polyval(&coef, x)).collect();
        p.rect(b, 0.0, t.card, Stroke::new(1.0, t.line), StrokeKind::Inside);
        let plot = Rect::from_min_max(b.min + vec2(40.0, 50.0), pos2(b.right() - 16.0, b.bottom() - 24.0));
        let px = |x: f64, y: f64| {
            pos2(
                plot.left() + ((x - lo) / (hi - lo)) as f32 * plot.width(),
                plot.center().y - (y / 1.05) as f32 * plot.height() / 2.0,
            )
        };
        for y in [-1.0, 0.0, 1.0] {
            p.line_segment([px(lo, y), px(hi, y)], Stroke::new(1.0, t.grid));
            let lab = if y == 0.0 { "0".to_string() } else { format!("{y:+}") };
            p.text(pos2(plot.left() - 6.0, px(lo, y).y), Align2::RIGHT_CENTER, lab, small.clone(), t.muted);
        }
        p.line(xs.iter().zip(&ys).map(|(&x, &y)| px(x, y)).collect(), Stroke::new(5.0, t.muted));
        p.line(xs.iter().zip(&fit).map(|(&x, &y)| px(x, y)).collect(), Stroke::new(2.0, t.pos));
        p.circle_filled(px(now, rl_core::creatures::interp(now, &xs, &ys)), 5.0, t.ink);
        let (out, inp) = (self.name_of(n_cols, n_cols - 1, m), self.name_of(n_cols, 0, k));
        p.text(b.min + vec2(10.0, 6.0), Align2::LEFT_TOP, format!("{out} vs {inp}"), med, t.ink);
        let gap = fit.iter().zip(&ys).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let mut info = format!("≈ {}   (x = {inp}, now {now:+.2}; biggest gap {gap:.3})", formula(&coef));
        if p.layout_no_wrap(info.clone(), small.clone(), t.pos).size().x > b.width() - 20.0 {
            info = format!("≈ {}", formula(&coef)); // long formulas: drop the note rather than run off the box
        }
        p.text(b.min + vec2(10.0, 30.0), Align2::LEFT_TOP, info, small.clone(), t.pos);
        p.text(
            pos2(px(lo, 0.0).x, plot.bottom() + 12.0),
            Align2::LEFT_CENTER,
            format!("{lo:+.2}"),
            small.clone(),
            t.muted,
        );
        p.text(
            pos2(px(hi, 0.0).x, plot.bottom() + 12.0),
            Align2::RIGHT_CENTER,
            format!("{hi:+.2}"),
            small.clone(),
            t.muted,
        );
        p.text(
            pos2(b.right() - 10.0, b.top() + 9.0),
            Align2::RIGHT_TOP,
            "Grey: the real brain. Orange: the polynomial.",
            small,
            t.muted,
        );
    }

    fn describe(&self, layers: &[Layer], acts: &[Vec<f64>], n_cols: usize, li: usize, k: usize) -> Vec<String> {
        let last = n_cols - 1;
        let v = acts[li][k];
        let title = if li == 0 {
            "Inputs (what it senses)".to_string()
        } else if li == last {
            "Outputs (what it does)".to_string()
        } else {
            format!("Hidden layer {li}")
        };
        let mut lines = vec![title];
        if li == 0 {
            lines.extend([
                self.name_of(n_cols, 0, k),
                format!("Value now: {v:+.2}"),
                "Click to graph this input".into(),
            ]);
        } else if li == last {
            lines.extend([
                self.name_of(n_cols, li, k),
                format!("Output now: {v:+.2}"),
                format!("Bias: {:+.2}", layers[li - 1].b[k]),
                "Click to graph this output".into(),
            ]);
        } else {
            lines.extend([
                format!("Neuron {} of {}", k + 1, acts[li].len()),
                format!("Firing now: {v:+.2} (range -1 to +1)"),
                format!("Bias: {:+.2}", layers[li - 1].b[k]),
            ]);
        }
        if li > 0 {
            let l = &layers[li - 1];
            let mut push: Vec<(f64, usize)> = (0..l.rows).map(|i| (l.at(i, k) * acts[li - 1][i], i)).collect();
            push.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
            lines.push("Biggest pushes right now:".into());
            for &(x, i) in push.iter().take(3) {
                lines.push(format!("  {}: {x:+.2}", self.name_of(n_cols, li - 1, i)));
            }
        }
        if li < last {
            let l = &layers[li];
            let mut w: Vec<(f64, usize)> = (0..l.cols).map(|j| (l.at(k, j), j)).collect();
            w.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
            lines.push("Feeds most into:".into());
            for &(x, j) in w.iter().take(3) {
                lines.push(format!("  {} (weight {x:+.2})", self.name_of(n_cols, li + 1, j)));
            }
        }
        lines
    }
}

fn tooltip(p: &egui::Painter, area: Rect, mouse: Pos2, lines: &[String], t: &Theme) {
    let small = font(13.0, "regular");
    let galleys: Vec<_> = lines
        .iter()
        .enumerate()
        .map(|(i, s)| p.layout_no_wrap(s.clone(), small.clone(), if i == 0 { t.muted } else { t.ink }))
        .collect();
    let w = galleys.iter().fold(0.0f32, |m, g| m.max(g.size().x)) + 20.0;
    let h = galleys.iter().map(|g| g.size().y + 2.0).sum::<f32>() + 14.0;
    let x = if mouse.x + 16.0 + w < area.right() { mouse.x + 16.0 } else { mouse.x - 16.0 - w };
    let y = (mouse.y + 12.0).min(area.bottom() - h);
    let tp = p.clone().with_layer_id(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("brain_tip")));
    tp.rect(
        Rect::from_min_size(pos2(x, y), vec2(w, h)),
        CornerRadius::same(4),
        t.card,
        Stroke::new(1.0, t.line),
        StrokeKind::Inside,
    );
    let mut yy = y + 7.0;
    for g in galleys {
        let hgt = g.size().y;
        tp.galley(pos2(x + 10.0, yy), g, t.ink);
        yy += hgt + 2.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polyfit_recovers_a_polynomial_and_formula_reads_like_python() {
        let xs: Vec<f64> = (0..120).map(|i| -1.5 + 3.0 * i as f64 / 119.0).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| 0.12 + 0.8 * x - 0.3 * x * x).collect();
        let c = polyfit(&xs, &ys, 5);
        assert!(xs.iter().all(|&x| (polyval(&c, x) - (0.12 + 0.8 * x - 0.3 * x * x)).abs() < 1e-9));
        assert_eq!(formula(&c), "0.12 + 0.80x − 0.30x²");
        assert_eq!(formula(&[0.0, 0.0]), "0");
    }
}
