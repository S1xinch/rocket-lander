//! Drawing the world and the rockets (App.draw_world, draw_rocket, draw_flyers in app.py).

use crate::theme::Theme;
use eframe::egui::{Align2, Color32, FontFamily, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, pos2, vec2};
use rl_core::levels::Rng;
use rl_core::sim::{CP_RADIUS, Cfg, DT, G, Level, N_RAYS, Outcome, Rocket, WORLDS, engine_out, ray_distances, wind_at};

/// World metres to screen points: the world as big as the area allows, centred in it.
#[derive(Clone, Copy)]
pub struct View {
    pub area: Rect, // where the world may go (left of the panel)
    pub ox: f32,
    pub oy: f32,
    pub scale: f32,
    pub w: f64,
    pub h: f64,
}

impl View {
    pub fn fit(area: Rect, cfg: &Cfg) -> View {
        let (w, h) = (cfg.w(), cfg.h());
        let (aw, ah) = (area.width() - 30.0, area.height() - 30.0);
        let scale = (aw / w as f32).min(ah / h as f32);
        View {
            area,
            ox: area.left() + 15.0 + (aw - w as f32 * scale) / 2.0,
            oy: area.top() + 15.0 + (ah - h as f32 * scale) / 2.0,
            scale,
            w,
            h,
        }
    }
    pub fn w2s(&self, x: f64, y: f64) -> Pos2 {
        pos2(self.ox + x as f32 * self.scale, self.oy + (self.h - y) as f32 * self.scale)
    }
    pub fn s2w(&self, p: Pos2) -> (f64, f64) {
        (((p.x - self.ox) / self.scale) as f64, self.h - ((p.y - self.oy) / self.scale) as f64)
    }
    pub fn rect(&self, r: [f64; 4]) -> Rect {
        Rect::from_two_pos(self.w2s(r[0], r[3]), self.w2s(r[2], r[1]))
    }
}

/// A rocket on screen, with its trail and the brain flying it (None = the app's current brain).
pub struct Flyer {
    pub rocket: Rocket,
    pub trail: Vec<(f64, f64)>,
    pub fade: f32,
    pub checkpoint: Option<usize>,
}

impl Flyer {
    pub fn new(rocket: Rocket, checkpoint: Option<usize>) -> Flyer {
        Flyer { rocket, trail: vec![], fade: 1.0, checkpoint }
    }

    pub fn step(&mut self, act: impl FnOnce(&Rocket) -> [f64; 3]) {
        if self.rocket.done {
            self.fade = (self.fade - 0.02).max(0.0);
            return;
        }
        let a = act(&self.rocket);
        self.rocket.step(a);
        self.trail.push((self.rocket.x, self.rocket.y));
        if self.trail.len() > 400 {
            self.trail.remove(0);
        }
    }
}

pub fn font(size: f32, family: &str) -> FontId {
    FontId::new(size, FontFamily::Name(family.into()))
}

pub struct Drawer<'a> {
    pub p: &'a Painter,
    pub v: View,
    pub t: Theme,
    pub time: f64, // seconds since the app started, for flicker and wind streaks
}

impl Drawer<'_> {
    pub fn text(&self, s: &str, pos: Pos2, f: FontId, color: Color32, anchor: Align2) -> Rect {
        self.p.text(pos, anchor, s, f, color)
    }

    pub fn world(&self, lv: &Level, live: Option<&Rocket>, stars: &[(f32, f32, u8)]) {
        let (p, v, t) = (self.p, &self.v, &self.t);
        let world = Rect::from_min_max(v.w2s(0.0, v.h), v.w2s(v.w, 0.0));
        let view = Rect::from_x_y_ranges(v.area.x_range(), world.y_range());
        p.rect_filled(view, 0.0, t.outside); // wide screens: the backdrop carries on past the walls
        p.rect_filled(world, 0.0, t.world);
        if t.stars > 0 {
            for &(x, y, b) in stars {
                let c = Color32::from_rgb(b, b.saturating_add(6), b.saturating_add(16));
                p.rect_filled(
                    Rect::from_min_size(
                        pos2(view.left() + x * view.width(), view.top() + y * view.height()),
                        vec2(1.0, 1.0),
                    ),
                    0.0,
                    c,
                );
            }
        }
        let step = 2.5;
        let (i0, i1) =
            ((v.s2w(view.left_top()).0 / step).floor() as i64, (v.s2w(view.right_top()).0 / step).ceil() as i64);
        for i in i0..=i1 {
            let x = v.w2s(i as f64 * step, 0.0).x;
            p.line_segment([pos2(x, world.top()), pos2(x, world.bottom())], Stroke::new(1.0, t.grid));
        }
        for j in 0..=(v.h / step) as i64 {
            let y = v.w2s(0.0, j as f64 * step).y;
            p.line_segment([pos2(view.left(), y), pos2(view.right(), y)], Stroke::new(1.0, t.grid));
        }
        for x in [0.0, v.w] {
            let sx = v.w2s(x, 0.0).x;
            let x0 = if x > 0.0 { sx - 4.0 } else { sx };
            p.rect_filled(Rect::from_x_y_ranges(x0..=x0 + 4.0, world.y_range()), 0.0, t.post);
        }
        let time = live.map_or(0, |r| r.steps) as f64 * DT;
        if lv.bob_amp != 0.0 {
            // sea: water along the bottom and the barge's hull down into it
            p.rect_filled(v.rect([0.0, 0.0, v.w, 0.5]), 0.0, t.water);
            let [px0, py0, px1, _] = lv.pad_rect();
            if py0 > 0.5 {
                p.rect_filled(v.rect([px0 + 0.2, 0.3, px1 - 0.2, py0]), 0.0, t.hull);
            }
        }
        for &r in &lv.obstacles {
            let rect = v.rect(r);
            if lv.moon == Some(r) {
                self.moon(rect);
                continue;
            }
            self.stripes(rect);
            p.rect_stroke(rect, 0.0, Stroke::new(1.0, t.block_edge), StrokeKind::Inside);
        }
        let pr = v.rect(lv.pad_rect());
        p.rect_filled(pr.translate(vec2(0.0, 3.0)), 0.0, t.pad_shadow);
        p.rect_filled(pr, 0.0, t.pad);
        let n = ((pr.width() / 18.0) as usize).max(2);
        for k in 0..n {
            let cx = pr.left() + (k as f32 + 0.5) * pr.width() / n as f32;
            p.rect_filled(Rect::from_min_size(pos2(cx - 4.0, pr.top() + 3.0), vec2(8.0, 4.0)), 0.0, t.pad_light);
        }
        if let Some((cx, cy)) = lv.checkpoint {
            // blue ring until the rocket has been over the Moon, green after
            let done = live.is_some_and(|r| r.cp_left == 0);
            let c = if done { t.cp_done } else { t.cp_todo };
            p.circle_stroke(v.w2s(cx, cy), CP_RADIUS as f32 * v.scale, Stroke::new(3.0, c));
        }
        let wind = wind_at(lv, time).0;
        if wind.abs() > 0.05 {
            self.wind(wind);
        }
        let mut notes: Vec<String> =
            WORLDS.iter().filter(|(_, g)| *g == lv.gravity && *g != G).map(|(n, _)| format!("{n} gravity")).collect();
        if lv.wind_amp != 0.0 || lv.gust != 0.0 {
            notes.push(format!("Wind {wind:+.1}"));
        }
        if let Some(r) = live {
            if lv.checkpoint.is_some() {
                notes.push(if r.cp_left != 0 { "Fly over the Moon" } else { "Now land back on Earth" }.into());
            }
            let (main_out, side_out) = engine_out(lv, time);
            if main_out || side_out {
                notes.push(if main_out { "ENGINE OUT" } else { "SIDE THRUSTERS OUT" }.into());
            }
            if lv.fuel != 0.0 {
                notes.push(format!("Fuel {:.0}%", (lv.fuel - r.fuel_used).max(0.0) / lv.fuel * 100.0));
            }
        }
        if !notes.is_empty() {
            self.text(&notes.join("   "), v.w2s(v.w - 0.4, 0.6), font(14.0, "regular"), t.muted, Align2::RIGHT_BOTTOM);
        }
    }

    /// Hazard stripes inside a block.
    fn stripes(&self, rect: Rect) {
        let p = self.p.with_clip_rect(rect.intersect(self.p.clip_rect()));
        p.rect_filled(rect, 0.0, self.t.stripe_a);
        let h = rect.height();
        let mut x = rect.left() - h;
        while x < rect.right() {
            let pts = vec![
                pos2(x, rect.bottom()),
                pos2(x + 11.0, rect.bottom()),
                pos2(x + 11.0 + h, rect.top()),
                pos2(x + h, rect.top()),
            ];
            p.add(Shape::convex_polygon(pts, self.t.stripe_b, Stroke::NONE));
            x += 22.0;
        }
    }

    /// The Moon block: a grey rounded rock with a few craters (it still collides as its rect).
    fn moon(&self, rect: Rect) {
        let r = rect.width().min(rect.height()) / 3.0;
        self.p.rect_filled(rect, r, self.t.moon);
        self.p.rect_stroke(rect, r, Stroke::new(2.0, self.t.moon_edge), StrokeKind::Inside);
        for (fx, fy, fr) in [(0.3, 0.35, 0.12), (0.65, 0.6, 0.16), (0.5, 0.2, 0.07), (0.25, 0.7, 0.08)] {
            let c = pos2(rect.left() + fx * rect.width(), rect.top() + fy * rect.height());
            self.p.circle_filled(c, (fr * rect.width().min(rect.height())).max(2.0), self.t.crater);
        }
    }

    fn wind(&self, wind: f64) {
        let v = &self.v;
        for k in 0..10 {
            let y = v.h * (0.15 + 0.08 * k as f64);
            let x = (k as f64 * 3.7 + self.time * wind * 2.0).rem_euclid(v.w);
            let a = v.w2s(x, y);
            let b = v.w2s(x - 1.5f64.copysign(wind), y);
            let s = Stroke::new(2.0, self.t.wind);
            self.p.line_segment([a, b], s);
            self.p.line_segment([a, pos2(a.x - 6f32.copysign(wind as f32), a.y - 4.0)], s);
        }
    }

    pub fn rocket(&self, r: &Rocket, alpha: f32, rays: bool) {
        let (p, v, t) = (self.p, &self.v, &self.t);
        let (c, s) = (r.a.cos(), r.a.sin());
        let tp = |px: f64, py: f64| v.w2s(r.x + c * px - s * py, r.y + s * px + c * py);
        let col = |c: Color32| c.gamma_multiply(alpha);
        let poly = |pts: Vec<Pos2>, c: Color32| p.add(Shape::convex_polygon(pts, col(c), Stroke::NONE));
        if rays && !r.done {
            let d = ray_distances(r.x, r.y, &r.all_rects);
            for (k, dk) in d.iter().enumerate() {
                let ang = 2.0 * std::f64::consts::PI * k as f64 / N_RAYS as f64;
                let end = v.w2s(r.x + ang.cos() * dk, r.y + ang.sin() * dk);
                p.line_segment([v.w2s(r.x, r.y), end], Stroke::new(1.0, t.ray));
            }
        }
        if !r.done && r.throttle > 0.02 {
            let ln = 0.5 + 1.6 * r.throttle * (0.85 + 0.15 * (self.time * 1000.0 * 0.05).sin());
            let g = r.gimbal;
            poly(
                vec![tp(-0.18, -1.05), tp(0.18, -1.05), tp(g.sin() * ln, -1.05 - g.cos() * ln)],
                Color32::from_rgb(250, 120, 30),
            );
            let l2 = ln * 0.55;
            poly(
                vec![tp(-0.1, -1.05), tp(0.1, -1.05), tp(g.sin() * l2, -1.05 - g.cos() * l2)],
                Color32::from_rgb(255, 220, 90),
            );
        }
        if !r.done && r.rcs.abs() > 0.05 {
            // side thruster puff, on the side opposite the push
            let side = -(1f64.copysign(r.rcs));
            let ln = 0.25 + 0.6 * r.rcs.abs();
            poly(vec![tp(side * 0.25, 0.62), tp(side * 0.25, 0.78), tp(side * (0.25 + ln), 0.7)], t.puff);
        }
        for side in [-1.0, 1.0] {
            p.line_segment([tp(side * 0.22, -0.55), tp(side * 0.6, -1.15)], Stroke::new(3.0, col(t.rocket_dark)));
        }
        poly(vec![tp(-0.25, -0.95), tp(0.25, -0.95), tp(0.25, 0.95), tp(-0.25, 0.95)], t.rocket);
        poly(vec![tp(-0.25, 0.8), tp(0.25, 0.8), tp(0.25, 1.0), tp(-0.25, 1.0)], t.rocket_dark);
        poly(vec![tp(-0.25, 0.2), tp(0.25, 0.2), tp(0.25, 0.3), tp(-0.25, 0.3)], t.rocket_dark);
        poly(vec![tp(-0.2, -0.95), tp(0.2, -0.95), tp(0.14, -1.1), tp(-0.14, -1.1)], t.rocket_dark);
        if r.result == Some(Outcome::Crashed) {
            p.circle_stroke(v.w2s(r.x, r.y), 10.0, Stroke::new(3.0, t.fail.gamma_multiply(alpha.min(160.0 / 255.0))));
        }
    }

    pub fn flyers(&self, flyers: &[Flyer], trails: bool, rays: bool) {
        if trails {
            for f in flyers.iter().filter(|f| f.trail.len() > 1) {
                let pts: Vec<Pos2> = f.trail.iter().step_by(2).map(|&(x, y)| self.v.w2s(x, y)).collect();
                let c = if f.rocket.result == Some(Outcome::Landed) { self.t.trail_ok } else { self.t.trail_bad };
                self.p.add(Shape::line(pts, Stroke::new(1.0, c)));
            }
        }
        for f in flyers.iter().filter(|f| f.rocket.done && f.rocket.result != Some(Outcome::Landed)) {
            self.rocket(&f.rocket, (70.0 * f.fade + 20.0) / 255.0, false);
        }
        for f in flyers.iter().filter(|f| !f.rocket.done || f.rocket.result == Some(Outcome::Landed)) {
            self.rocket(&f.rocket, 1.0, rays && flyers.len() <= 2);
        }
    }

    /// The big attempt counter at the world's top left, with a title above the middle.
    pub fn counter(&self, big: &str, small: &str, title: &str) {
        let v = &self.v;
        let mut at = v.w2s(0.6, v.h - 0.6);
        if !title.is_empty() {
            self.text(
                title,
                pos2(v.w2s(v.w / 2.0, 0.0).x, at.y + 4.0),
                font(17.0, "semibold"),
                self.t.ink,
                Align2::CENTER_TOP,
            );
            at.y += 30.0;
        }
        let f = if self.t.dark { font(42.0, "mono") } else { font(46.0, "display") };
        self.text(big, at, f, self.t.ink, Align2::LEFT_TOP);
        self.text(small, at + vec2(2.0, 48.0), font(14.0, "regular"), self.t.ok, Align2::LEFT_TOP);
    }
}

/// Dark mode's star field: brighter and denser towards the top (fractions of the view, brightness).
pub fn stars(n: usize) -> Vec<(f32, f32, u8)> {
    let mut rng = Rng::new(7);
    (0..n).map(|_| (rng.random() as f32, rng.random().powf(1.6) as f32 * 0.75, rng.integers(50, 140) as u8)).collect()
}
