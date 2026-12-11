//! The app: top bar of tabs, the world on the left, a panel on the right (rocketlander/app.py).

use crate::brainview::{self, BrainView};
use crate::creaturesview::Creatures;
use crate::policy::Policy;
use crate::settings::{self, Settings};
use crate::theme::{self, Theme};
use crate::training::{Msg, Training};
use crate::view::{Drawer, Flyer, View, font, stars};
use eframe::egui::{self, Align2, Pos2, Rect, Sense, Stroke, Ui, pos2, vec2};
use rl_core::levels::{LEVEL_NAMES, Rng, TOP_LEVEL, make_level, respawn};
use rl_core::route::RouteMap;
use rl_core::sim::{Cfg, DT, Level, Outcome, Rocket, WORLDS};
use rl_core::trainer::{Device, Method, Options, PASS_RATE, commas};
use rl_core::{brain, files};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

pub const PANEL_W: f32 = 330.0;
pub const TOP_H: f32 = 46.0;
const FLIGHT_STEPS: [u32; 6] = [300, 500, 750, 1000, 1500, 2000];
const MAP_SIZES: [f64; 4] = [1.0, 1.5, 2.0, 3.0];
const STEP_BUDGET: std::time::Duration = std::time::Duration::from_millis(8);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Screen {
    Train,
    Watch,
    Race,
    Replay,
    Sandbox,
    Brain,
    Creatures,
    Settings,
}

pub const SELFTEST: [(Screen, bool); 12] = [
    (Screen::Train, false),
    (Screen::Watch, false),
    (Screen::Replay, false),
    (Screen::Sandbox, false),
    (Screen::Brain, false),
    (Screen::Creatures, false), // Build
    (Screen::Creatures, false), // Evolve, evolving
    (Screen::Settings, false),
    (Screen::Train, true),
    (Screen::Creatures, true), // a creature's brain in dark mode
    (Screen::Race, false),
    (Screen::Race, true),
];

const TABS: [(Screen, &str); 8] = [
    (Screen::Train, "Train"),
    (Screen::Watch, "Watch"),
    (Screen::Race, "Race"),
    (Screen::Replay, "Training Replay"),
    (Screen::Sandbox, "Sandbox"),
    (Screen::Brain, "Brain"),
    (Screen::Creatures, "Creatures"),
    (Screen::Settings, "Settings"),
];
const WIDTHS: [usize; 5] = [32, 64, 128, 256, 512]; // brain builder choices

enum Drag {
    Spawn(f64, f64),
    Pad(f64, f64),
    Move(usize, f64, f64),
    Draw(f64, f64, f64, f64),
}

pub struct App {
    pub cfg: Settings,
    pub t: Theme,
    brain: PathBuf,
    policy: Policy,
    ckpts: Vec<PathBuf>,
    training: Option<Training>,
    train_setup: Option<String>, // the settings the running trainer started with
    train_status: String,
    train_sps: f64,
    train_log: Vec<String>,
    confirm_reset: bool,
    pub screen: Screen,
    flyers: Vec<Flyer>,
    level: Level,
    round_wait: u32,
    round_counted: bool,
    train_view_level: usize,
    watch_level_n: usize,
    replay_level_n: usize,
    watch_attempts: usize,
    watch_landed: usize,
    replay_seed: u64,
    replay_idx: usize,
    replay_policies: HashMap<usize, Policy>,
    focus_level: usize,
    race_level_n: usize,
    race_size: usize,
    race_lineup: Vec<Option<usize>>, // each lane's checkpoint, None = the brain as it is now
    race_wins: Vec<usize>,
    races: usize,
    sandbox_train: Option<Level>,
    sandbox_dirty: bool,
    edit: Option<Level>,
    edit_pad_speed: f64,
    auto_relaunch: bool,
    sandbox_results: (usize, usize),
    drag: Option<Drag>,
    rng: Rng,
    stars: Vec<(f32, f32, u8)>,
    pending_steps: f64,
    view: View,
    styled: Option<bool>, // the theme egui's widgets were last styled with
    brain_view: BrainView,
    brain_plan: Option<(usize, usize)>, // brain builder: hidden layers, neurons per layer
    confirm_resize: bool,
    resize_status: String,
    creatures: Creatures,
    #[cfg(not(target_arch = "wasm32"))]
    updates: crate::updater::Updates,
    #[cfg(not(target_arch = "wasm32"))]
    log_status: String,
}

impl App {
    pub fn new() -> App {
        let cfg = Settings::load();
        let brain_dir = settings::brain_dir();
        let ok = brain::check_brain(&brain_dir).unwrap_or(true);
        let seed = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        let t = theme::get(cfg.flag("dark"));
        let mut app = App {
            t,
            brain: brain_dir,
            policy: Policy::untrained(&rl_core::ppo::DEFAULT_HIDDEN),
            ckpts: vec![],
            training: None,
            train_setup: None,
            train_status: if ok {
                "Not training".into()
            } else {
                "This version's rocket sees differently, so your old brain was moved aside. Training starts fresh."
                    .into()
            },
            train_sps: 0.0,
            train_log: vec![],
            confirm_reset: false,
            screen: Screen::Train,
            flyers: vec![],
            level: Level::new(&Cfg::default()),
            round_wait: 0,
            round_counted: false,
            train_view_level: 1,
            watch_level_n: 6,
            replay_level_n: 6,
            watch_attempts: 0,
            watch_landed: 0,
            replay_seed: 0,
            replay_idx: 0,
            replay_policies: HashMap::new(),
            focus_level: 0,
            race_level_n: 6,
            race_size: 4,
            race_lineup: vec![],
            race_wins: vec![],
            races: 0,
            sandbox_train: None,
            sandbox_dirty: false,
            edit: None,
            edit_pad_speed: 0.0,
            auto_relaunch: true,
            sandbox_results: (0, 0),
            drag: None,
            rng: Rng::new(seed),
            stars: stars(t.stars.max(260)),
            pending_steps: 0.0,
            view: View::fit(Rect::from_min_size(Pos2::ZERO, vec2(670.0, 774.0)), &Cfg::default()),
            styled: None,
            brain_view: BrainView::rocket(),
            brain_plan: None,
            confirm_resize: false,
            resize_status: String::new(),
            creatures: Creatures::new(&cfg),
            #[cfg(not(target_arch = "wasm32"))]
            updates: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            log_status: String::new(),
            cfg,
        };
        app.reload_brain();
        app.new_train_round();
        app
    }

    /// The flight settings Python keeps as globals (sim.MAP, sim.MAX_STEPS, levels.SURPRISES, ...).
    fn sim_cfg(&self) -> Cfg {
        let steps = self.cfg.int("max_steps");
        let map = self.cfg.num("map_size");
        Cfg {
            map: if MAP_SIZES.contains(&map) { map } else { 1.0 },
            max_steps: if steps > 0 { steps as u32 } else { 500 },
            surprises: self.cfg.flag("surprises"),
            failures: self.cfg.flag("engine_failures"),
            random_spawn: self.cfg.flag("random_spawn"),
        }
    }

    // ------------------------------------------------------------ brain + training
    fn reload_brain(&mut self) {
        let path = self.brain.join("policy.npz");
        self.policy = if files::exists(&path) {
            Policy::load(&path).unwrap_or_else(|_| Policy::untrained(&brain::brain_shape(&self.brain)))
        } else {
            Policy::untrained(&brain::brain_shape(&self.brain))
        };
        self.ckpts = brain::checkpoints(&self.brain);
    }

    fn meta(&self) -> Value {
        self.policy.trained_meta().cloned().unwrap_or(Value::Null)
    }

    fn train_level(&self) -> usize {
        self.meta()["level"].as_u64().unwrap_or(1).clamp(1, TOP_LEVEL as u64) as usize
    }

    fn train_options(&self) -> Options {
        Options {
            cfg: self.sim_cfg(),
            method: Method::parse(self.cfg.text("train_method")),
            focus_level: self.focus_level,
            sandbox: self.sandbox_train.clone(),
            device: Device::parse(self.cfg.text("train_device")),
        }
    }

    fn wanted_setup(&self) -> String {
        let o = self.train_options();
        format!("{:?} {:?} {} {} {:?}", o.cfg, o.method, o.focus_level, o.sandbox.is_some(), o.device)
    }

    fn training(&self) -> bool {
        self.training.as_ref().is_some_and(Training::running)
    }

    fn start_training(&mut self, ctx: &egui::Context) {
        if self.training() {
            return;
        }
        let workers = Some(self.cfg.int("train_workers")).filter(|&n| n > 0).map(|n| n as usize);
        let ctx = ctx.clone();
        self.training =
            Some(Training::start(self.brain.clone(), workers, self.train_options(), move || ctx.request_repaint()));
        self.train_setup = Some(self.wanted_setup());
        self.train_status = "Starting...".into();
    }

    fn stop_training(&mut self, wait: bool) {
        if !self.training() {
            return;
        }
        if !wait {
            self.training.as_ref().unwrap().request_stop();
            self.train_status = "Stopping (saving progress)...".into();
            return;
        }
        self.training.as_mut().unwrap().stop_and_wait();
        self.poll_training();
        self.train_status = "Stopped. Progress saved.".into();
        self.reload_brain();
    }

    fn restart_training(&mut self, ctx: &egui::Context) {
        self.stop_training(true);
        self.start_training(ctx);
    }

    fn poll_training(&mut self) {
        let Some(tr) = &self.training else { return };
        let mut stopped = false;
        while let Ok(msg) = tr.rx.try_recv() {
            match msg {
                Msg::Started { workers, method, meta, log } => {
                    self.train_log.extend(log);
                    self.train_status = format!("Training ({method}) on {workers} CPU threads");
                    self.policy.meta = meta;
                }
                Msg::Update { meta, sps, weights, critic, log } => {
                    self.train_log.extend(log);
                    self.policy.weights = weights;
                    self.policy.critic = critic;
                    self.policy.meta = meta;
                    self.train_sps = sps;
                }
                Msg::Error(e) => self.train_status = e,
                Msg::Stopped { meta } => {
                    self.policy.meta = meta;
                    stopped = true;
                }
            }
        }
        let n = self.train_log.len();
        self.train_log.drain(..n.saturating_sub(6));
        if stopped {
            if !self.train_status.starts_with("Stopped by") && !self.train_status.starts_with("Couldn't") {
                self.train_status = "Stopped. Progress saved.".into();
            }
            self.reload_brain();
        }
    }

    fn reset_brain(&mut self) {
        if !self.confirm_reset {
            self.confirm_reset = true;
            return;
        }
        self.confirm_reset = false;
        self.stop_training(true);
        brain::reset_brain(&self.brain);
        self.reload_brain();
        self.train_log.clear();
        self.train_status = "Brain reset. The rocket knows nothing again.".into();
        self.new_train_round();
    }

    fn goto(&mut self, s: Screen, ctx: &egui::Context) {
        let watching = |x: Screen| matches!(x, Screen::Train | Screen::Brain);
        if watching(self.screen) && !watching(s) {
            self.reload_brain();
        }
        if self.screen == Screen::Settings
            && s != Screen::Settings
            && self.training()
            && self.train_setup.as_deref() != Some(&self.wanted_setup())
        {
            self.restart_training(ctx); // a training setting changed: switch now, not next time
        }
        self.screen = s;
        self.drag = None;
        match s {
            Screen::Train | Screen::Settings | Screen::Brain => self.new_train_round(),
            Screen::Creatures => self.creatures.new_replay(&self.cfg),
            Screen::Watch => self.new_watch_round(),
            Screen::Replay => self.start_replay(),
            Screen::Race => self.new_race(),
            Screen::Sandbox => self.start_sandbox(),
        }
    }

    // ------------------------------------------------------------ rounds of rockets
    fn spawn_blocked(lv: &Level) -> bool {
        let (sx, sy) = lv.spawn;
        lv.obstacles.iter().any(|&[x0, y0, x1, y1]| x0 - 1.0 < sx && sx < x1 + 1.0 && y0 - 1.5 < sy && sy < y1 + 1.5)
    }

    /// Rockets on copies of one level-n layout, each started its own way by place(lv, rng).
    /// Any that would start inside a block are left out.
    fn make_flyers(
        &mut self,
        n: usize,
        seed: u64,
        spawn_seeds: &[u64],
        ckpt: Option<usize>,
        place: impl Fn(&mut Level, &mut Rng, &Cfg),
    ) -> Vec<Flyer> {
        let cfg = self.sim_cfg();
        let mut route = RouteMap::new(&cfg);
        let mut flyers = vec![];
        for &s in spawn_seeds {
            let mut lv = make_level(n, &mut Rng::new(seed), &cfg);
            let mut r2 = Rng::new(s);
            if lv.checkpoint.is_some() {
                // the Moon Mission launches every rocket off the pad, each with its own route map
                respawn(&mut lv, n, &mut r2, &cfg);
                flyers.push(Flyer::new(Rocket::new(lv, cfg), ckpt));
                continue;
            }
            place(&mut lv, &mut r2, &cfg);
            if Self::spawn_blocked(&lv) {
                continue;
            }
            // a pad that moves or jumps changes its route map, so that can't be shared
            if lv.pad_vx != 0.0 || lv.switch_kind == 1 {
                flyers.push(Flyer::new(Rocket::new(lv, cfg), ckpt));
            } else {
                let r = Rocket::with_route(lv, cfg, route.clone());
                route = r.route.clone();
                flyers.push(Flyer::new(r, ckpt));
            }
        }
        flyers
    }

    fn fallback(&mut self, n: usize, seed: u64) -> Vec<Flyer> {
        let cfg = self.sim_cfg();
        vec![Flyer::new(Rocket::new(make_level(n, &mut Rng::new(seed), &cfg), cfg), None)]
    }

    fn rockets(&self) -> u64 {
        self.cfg.int("rockets").clamp(1, 12) as u64
    }

    fn new_train_round(&mut self) {
        let mut n = self.train_level();
        if self.focus_level > 0 {
            n = self.focus_level;
        } else if n == TOP_LEVEL {
            n = self.rng.integers(1, n as i64 + 1) as usize; // last level unlocked: a random level each round
        }
        self.train_view_level = n;
        let base = self.rng.integers(0, 1 << 30) as u64;
        let seeds: Vec<u64> = (1..=self.rockets()).map(|i| base + i).collect();
        let place = move |lv: &mut Level, r2: &mut Rng, cfg: &Cfg| {
            let (m, w, h) = (cfg.map, cfg.w(), cfg.h());
            lv.spawn = ((lv.spawn.0 + r2.uniform(-4.0, 4.0) * m).clamp(2.5, w - 2.5), r2.uniform(h - 8.0, h - 3.0));
            lv.spawn_v = (r2.uniform(-1.5, 1.5), r2.uniform(-2.0, 0.0));
            if n == 1 {
                lv.spawn = ((lv.pad_x + r2.uniform(-3.0, 3.0) * m).clamp(2.5, w - 2.5), r2.uniform(14.0, 20.0) * m);
            }
            if cfg.random_spawn {
                respawn(lv, n, r2, cfg); // show the starts training uses
            }
        };
        self.flyers = self.make_flyers(n, base, &seeds, None, place);
        if self.flyers.is_empty() {
            self.flyers = self.fallback(n, base);
        }
        self.level = self.flyers[0].rocket.level.clone();
        self.round_wait = 0;
    }

    fn new_watch_round(&mut self) {
        let (n, base) = (self.watch_level_n, self.rng.integers(0, 1 << 30) as u64);
        let seeds: Vec<u64> = (1..=self.rockets()).map(|i| base + i).collect();
        let place = |lv: &mut Level, r2: &mut Rng, cfg: &Cfg| {
            let (w, h) = (cfg.w(), cfg.h());
            lv.spawn =
                ((lv.spawn.0 + r2.uniform(-4.0, 4.0) * cfg.map).clamp(2.5, w - 2.5), r2.uniform(h - 8.0, h - 3.0));
            lv.spawn_v = (r2.uniform(-1.5, 1.5), r2.uniform(-2.0, 0.0));
            if !lv.tumble {
                lv.spawn_angle = r2.uniform(-0.15, 0.15);
            }
        };
        self.flyers = self.make_flyers(n, base, &seeds, None, place);
        if self.flyers.is_empty() {
            self.flyers = self.fallback(n, base);
        }
        self.level = self.flyers[0].rocket.level.clone();
        self.round_counted = false;
        self.round_wait = 0;
    }

    fn start_replay(&mut self) {
        self.reload_brain();
        self.replay_seed = self.rng.integers(0, 1 << 30) as u64;
        self.replay_idx = 0;
        self.replay_policies.clear();
        self.new_replay_batch();
    }

    fn focusing(&self) -> bool {
        self.focus_level == self.replay_level_n
    }

    /// Train the shared brain mostly on the level shown, or go back to normal training.
    fn toggle_focus(&mut self, ctx: &egui::Context) {
        self.focus_level = if self.focusing() { 0 } else { self.replay_level_n };
        if self.focus_level > 0 {
            self.sandbox_train = None;
        }
        if self.focus_level > 0 || self.training() {
            self.restart_training(ctx);
        }
        self.start_replay();
    }

    fn replay_policy(&mut self, idx: usize) -> Option<&Policy> {
        if !self.replay_policies.contains_key(&idx) {
            let p = Policy::load(self.ckpts.get(idx)?).ok()?;
            self.replay_policies.insert(idx, p);
        }
        self.replay_policies.get(&idx)
    }

    fn new_replay_batch(&mut self) {
        let (ckpt, seed) = if self.focusing() {
            // drilling this level: show the brain as it is now, not old snapshots
            (None, self.rng.integers(0, 1 << 30) as u64)
        } else if self.ckpts.is_empty() {
            self.flyers.clear();
            return;
        } else {
            let i = self.replay_idx.min(self.ckpts.len() - 1);
            if self.replay_policy(i).is_none() {
                self.flyers.clear();
                return;
            }
            (Some(i), self.replay_seed)
        };
        let place = |lv: &mut Level, r2: &mut Rng, cfg: &Cfg| {
            lv.spawn = ((lv.spawn.0 + r2.uniform(-3.0, 3.0) * cfg.map).clamp(2.5, cfg.w() - 2.5), lv.spawn.1);
            lv.spawn_v = (r2.uniform(-1.5, 1.5), r2.uniform(-2.0, 0.0));
        };
        let seeds: Vec<u64> = (0..5).map(|i| seed + 1000 * self.replay_idx as u64 + i).collect();
        self.flyers = self.make_flyers(self.replay_level_n, seed, &seeds, ckpt, place);
        self.level = match self.flyers.first() {
            Some(f) => f.rocket.level.clone(),
            None => {
                let cfg = self.sim_cfg();
                make_level(6, &mut self.rng, &cfg)
            }
        };
        self.round_wait = 0;
    }

    fn replay_meta(&self) -> Value {
        if self.focusing() {
            return self.meta();
        }
        let i = self.replay_idx.min(self.ckpts.len().saturating_sub(1));
        self.replay_policies.get(&i).map_or(Value::Null, |p| p.meta.clone())
    }

    // ------------------------------------------------------------ race
    /// Snapshots spread evenly over training (oldest first), then the brain as it is now.
    fn lineup(size: usize, ckpts: usize) -> Vec<Option<usize>> {
        let rivals = (size - 1).min(ckpts);
        (0..rivals).map(|j| Some(j * ckpts / rivals)).chain([None]).collect()
    }

    /// The lanes that won: the fastest landing, all of them on a tie, nobody if nobody landed.
    fn race_winners(results: &[(bool, i64)]) -> Vec<usize> {
        let best = results.iter().filter(|r| r.0).map(|r| r.1).min();
        (0..results.len()).filter(|&i| results[i].0 && Some(results[i].1) == best).collect()
    }

    /// Every racer flies the same layout from the same start.
    fn new_race(&mut self) {
        self.reload_brain();
        let lineup = Self::lineup(self.race_size, self.ckpts.len());
        if lineup != self.race_lineup {
            (self.race_wins, self.race_lineup, self.races) = (vec![0; lineup.len()], lineup, 0);
            self.replay_policies.clear();
        }
        let lineup = self.race_lineup.clone();
        for &i in lineup.iter().flatten() {
            self.replay_policy(i);
        }
        let (n, base) = (self.race_level_n, self.rng.integers(0, 1 << 30) as u64);
        let place = |lv: &mut Level, r2: &mut Rng, cfg: &Cfg| {
            lv.spawn = ((lv.spawn.0 + r2.uniform(-4.0, 4.0) * cfg.map).clamp(2.5, cfg.w() - 2.5), lv.spawn.1);
            lv.spawn_v = (r2.uniform(-1.5, 1.5), r2.uniform(-2.0, 0.0));
        };
        let mut one = self.make_flyers(n, base, &[base + 1], None, place);
        let first = if one.is_empty() { self.fallback(n, base).remove(0) } else { one.remove(0) };
        self.flyers = lineup.iter().map(|&c| Flyer::new(first.rocket.clone(), c)).collect();
        self.level = first.rocket.level;
        self.round_counted = false;
        self.round_wait = 0;
    }

    fn racer_name(&self, lane: usize) -> String {
        let m = match self.race_lineup[lane] {
            None => self.meta(),
            Some(c) => self.replay_policies.get(&c).map_or(Value::Null, |p| p.meta.clone()),
        };
        let steps = commas(m["timesteps"].as_u64().unwrap_or(0));
        if self.race_lineup[lane].is_none() { format!("Now, {steps} steps") } else { format!("At {steps} steps") }
    }

    fn racer_colors(&self) -> [egui::Color32; 4] {
        [self.t.accent, self.t.neg, self.t.ok, self.t.ink]
    }

    // ------------------------------------------------------------ sandbox
    fn start_sandbox(&mut self) {
        if self.edit.is_none() {
            let mut lv = Level::new(&self.sim_cfg());
            (lv.pad_x, lv.pad_top, lv.pad_w, lv.spawn) = (13.0, 3.0, 3.0, (5.0, 26.0));
            lv.obstacles = vec![[0.0, 14.0, 7.0, 14.5], [10.5, 14.0, 20.0, 14.5]];
            self.edit = Some(lv);
        }
        self.launch();
    }

    fn edit(&mut self) -> &mut Level {
        self.edit.as_mut().unwrap()
    }

    fn launch(&mut self) {
        let speed = self.edit_pad_speed;
        let lv = self.edit();
        lv.spawn_v = (0.0, -1.0);
        lv.spawn_angle = 0.0;
        lv.pad_vx = speed;
        let lv = lv.clone();
        self.flyers = vec![Flyer::new(Rocket::new(lv.clone(), self.sim_cfg()), None)];
        self.level = lv;
        self.round_counted = false;
        self.round_wait = 0;
    }

    fn level_changed(&mut self) {
        self.sandbox_dirty = true;
        let lv = self.edit.clone().unwrap();
        for f in &mut self.flyers {
            let (pad_vx, pad_dy, pad_x) = (f.rocket.level.pad_vx, f.rocket.level.pad_dy, f.rocket.level.pad_x);
            f.rocket.level = lv.clone();
            if pad_vx != 0.0 {
                (f.rocket.level.pad_vx, f.rocket.level.pad_x) = (pad_vx, pad_x); // a moving pad carries on from where it is
            }
            f.rocket.level.pad_dy = pad_dy;
            f.rocket.refresh_level();
        }
        self.level = self.flyers.first().map_or(lv, |f| f.rocket.level.clone());
    }

    fn sandbox_training(&self) -> bool {
        self.sandbox_train.is_some() && self.training()
    }

    /// Train the shared brain mostly on this scenario (or on the latest edits of it), or go back to normal.
    fn toggle_sandbox_train(&mut self, ctx: &egui::Context) {
        if self.sandbox_training() && !self.sandbox_dirty {
            self.sandbox_train = None;
        } else {
            let mut lv = self.edit.clone().unwrap();
            (lv.pad_vx, lv.pad_dy) = (self.edit_pad_speed, 0.0);
            self.sandbox_train = Some(lv);
            self.focus_level = 0;
        }
        self.sandbox_dirty = false;
        if self.sandbox_train.is_some() || self.training() {
            self.restart_training(ctx);
        }
    }

    fn sandbox_preset(&mut self, kind: &str) {
        let cfg = self.sim_cfg();
        match kind {
            "clear" => self.edit().obstacles.clear(),
            "gap" => {
                let gx = self.rng.uniform(2.0, 14.0) * cfg.map;
                let lv = self.edit();
                lv.obstacles = vec![[0.0, 14.0, gx, 14.5], [gx + 3.5, 14.0, cfg.w(), 14.5]];
                lv.pad_top = lv.pad_top.min(8.0);
            }
            _ => {
                let lv2 = make_level(11, &mut self.rng, &cfg);
                let lv = self.edit();
                (lv.obstacles, lv.pad_x, lv.pad_top, lv.pad_w) = (lv2.obstacles, lv2.pad_x, lv2.pad_top, lv2.pad_w);
            }
        }
        self.level_changed();
    }

    fn sandbox_mouse(&mut self, ui: &Ui) {
        let (pos, pressed, sec, down, released) = ui.input(|i| {
            (
                i.pointer.interact_pos(),
                i.pointer.primary_pressed(),
                i.pointer.secondary_pressed(),
                i.pointer.primary_down(),
                i.pointer.primary_released(),
            )
        });
        let Some(pos) = pos else { return };
        let (w, h) = (self.view.w, self.view.h);
        let (x, y) = self.view.s2w(pos);
        let inside =
            (0.0..=w).contains(&x) && (0.0..=h).contains(&y) && pos.x < ui.ctx().content_rect().right() - PANEL_W;
        let hit = |lv: &Level| {
            lv.obstacles.iter().position(|&[x0, y0, x1, y1]| x0 <= x && x <= x1 && y0 - 0.2 <= y && y <= y1 + 0.2)
        };
        if pressed && inside {
            let lv = self.edit.as_ref().unwrap();
            let (sx, sy) = lv.spawn;
            let [px0, py0, px1, py1] = lv.pad_rect();
            self.drag = Some(if (x - sx).hypot(y - sy) < 1.5 {
                Drag::Spawn(x - sx, y - sy)
            } else if px0 - 0.3 <= x && x <= px1 + 0.3 && py0 - 0.6 <= y && y <= py1 + 0.6 {
                Drag::Pad(x - lv.pad_x, y - lv.pad_top)
            } else if let Some(i) = hit(lv) {
                Drag::Move(i, x - lv.obstacles[i][0], y - lv.obstacles[i][1])
            } else {
                Drag::Draw(x, y, x, y)
            });
        } else if sec && inside {
            if let Some(i) = hit(self.edit.as_ref().unwrap()) {
                self.edit().obstacles.remove(i);
                self.level_changed();
            }
        } else if down && self.drag.is_some() {
            let (x, y) = (x.clamp(0.0, w), y.clamp(0.0, h));
            match self.drag {
                Some(Drag::Spawn(dx, dy)) => {
                    self.edit().spawn = ((x - dx).clamp(1.5, w - 1.5), (y - dy).clamp(3.0, h - 2.0))
                }
                Some(Drag::Pad(dx, dy)) => {
                    let lv = self.edit();
                    lv.pad_x = (x - dx).clamp(lv.pad_w / 2.0, w - lv.pad_w / 2.0);
                    lv.pad_top = (y - dy).clamp(0.5, h - 4.0);
                    self.level_changed();
                }
                Some(Drag::Move(i, dx, dy)) => {
                    let lv = self.edit();
                    let [x0, y0, x1, y1] = lv.obstacles[i];
                    let (nx, ny) = (x - dx, y - dy);
                    lv.obstacles[i] = [nx, ny, nx + x1 - x0, ny + y1 - y0];
                    self.level_changed();
                }
                Some(Drag::Draw(x0, y0, _, _)) => self.drag = Some(Drag::Draw(x0, y0, x, y)),
                None => {}
            }
        }
        if released {
            match self.drag.take() {
                Some(Drag::Spawn(..)) => self.sandbox_dirty = true,
                Some(Drag::Draw(x0, y0, x1, y1)) => {
                    let r = [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)];
                    if r[2] - r[0] > 0.3 && r[3] - r[1] > 0.3 {
                        self.edit().obstacles.push(r);
                        self.level_changed();
                    }
                }
                _ => {}
            }
        }
    }

    // ------------------------------------------------------------ stepping
    fn step_flyers(&mut self) {
        // one pass through the brain for all rockets flying the same snapshot
        let mut groups: BTreeMap<Option<usize>, Vec<usize>> = BTreeMap::new();
        for (i, f) in self.flyers.iter().enumerate() {
            if !f.rocket.done {
                groups.entry(f.checkpoint.filter(|c| self.replay_policies.contains_key(c))).or_default().push(i);
            }
        }
        let mut acts = vec![[0.0; 3]; self.flyers.len()];
        for (ckpt, idx) in &groups {
            let p = ckpt.and_then(|c| self.replay_policies.get(&c)).unwrap_or(&self.policy);
            let obs: Vec<_> = idx.iter().map(|&i| self.flyers[i].rocket.observe()).collect();
            for (&i, a) in idx.iter().zip(p.act_many(&obs)) {
                acts[i] = a;
            }
        }
        for (f, a) in self.flyers.iter_mut().zip(acts) {
            f.step(|_| a);
        }
    }

    fn all_done(&self) -> bool {
        !self.flyers.is_empty() && self.flyers.iter().all(|f| f.rocket.done)
    }

    fn update(&mut self) {
        if self.screen == Screen::Creatures {
            self.creatures.update(&self.cfg);
            return;
        }
        self.step_flyers();
        if !self.all_done() {
            return;
        }
        self.round_wait += 1;
        match self.screen {
            Screen::Creatures => {}
            Screen::Train | Screen::Settings | Screen::Brain => {
                if self.round_wait > 40 {
                    self.new_train_round();
                }
            }
            Screen::Watch => {
                if !self.round_counted {
                    self.round_counted = true;
                    self.watch_attempts += self.flyers.len();
                    self.watch_landed +=
                        self.flyers.iter().filter(|f| f.rocket.result == Some(Outcome::Landed)).count();
                }
                if self.round_wait > 50 {
                    self.new_watch_round();
                }
            }
            Screen::Race => {
                if !self.round_counted {
                    self.round_counted = true;
                    self.races += 1;
                    let results: Vec<_> = self
                        .flyers
                        .iter()
                        .map(|f| (f.rocket.result == Some(Outcome::Landed), f.rocket.steps))
                        .collect();
                    for i in Self::race_winners(&results) {
                        self.race_wins[i] += 1;
                    }
                }
                if self.round_wait > 75 {
                    self.new_race();
                }
            }
            Screen::Replay => {
                if self.round_wait > 30 {
                    if self.replay_idx + 1 < self.ckpts.len() {
                        self.replay_idx += 1;
                    }
                    self.new_replay_batch();
                }
            }
            Screen::Sandbox => {
                if !self.round_counted {
                    self.round_counted = true;
                    self.sandbox_results.1 += 1;
                    self.sandbox_results.0 += (self.flyers[0].rocket.result == Some(Outcome::Landed)) as usize;
                }
                if self.auto_relaunch && self.round_wait > 45 {
                    self.launch();
                }
            }
        }
    }

    // ------------------------------------------------------------ brain tab
    fn brain_hidden(&self) -> Vec<usize> {
        self.policy
            .weights
            .as_chunks::<2>()
            .0
            .iter()
            .take(self.policy.weights.len() / 2 - 1)
            .map(|p| p[0].cols())
            .collect()
    }

    fn plan(&mut self) -> (usize, usize) {
        let h = self.brain_hidden();
        *self.brain_plan.get_or_insert_with(|| {
            let big = h.iter().copied().max().unwrap_or(128) as i64;
            (h.len(), *WIDTHS.iter().min_by_key(|&&w| (w as i64 - big).abs()).unwrap())
        })
    }

    fn planned_hidden(&mut self) -> Vec<usize> {
        let (n, w) = self.plan();
        vec![w; n]
    }

    fn resize_label(&mut self) -> &'static str {
        let (new, cur, trained) = (self.planned_hidden(), self.brain_hidden(), !self.meta().is_null());
        if new == cur {
            "This is the current brain"
        } else if rl_core::nn::can_grow(&cur, &new) || !trained {
            if trained { "Grow brain (keeps what it learned)" } else { "Use this brain" }
        } else if self.confirm_resize {
            "Click again: this starts a fresh brain"
        } else {
            "Shrink brain (starts fresh)"
        }
    }

    fn apply_resize(&mut self) {
        let (new, cur) = (self.planned_hidden(), self.brain_hidden());
        if new == cur {
            return;
        }
        if !rl_core::nn::can_grow(&cur, &new) && !self.meta().is_null() && !self.confirm_resize {
            self.confirm_resize = true;
            return;
        }
        self.confirm_resize = false;
        self.stop_training(true);
        let seed = self.rng.integers(0, 1 << 30) as u64;
        self.resize_status = match rl_core::trainer::resize_brain(&self.brain, &new, seed) {
            Ok("grown") => "Grown. It flies almost exactly as before and learns from here.".into(),
            Ok("reset") => "New brain at that size. It needs training from the start.".into(),
            Ok(_) => String::new(),
            Err(e) => format!("Couldn't change the brain: {e}"),
        };
        self.reload_brain();
        self.brain_view = BrainView::rocket();
    }

    fn draw_brain(&mut self, ui: &mut Ui) {
        let area = ui.max_rect();
        let Some(f) = self.flyers.iter().find(|f| !f.rocket.done).or(self.flyers.first()) else { return };
        let obs32 = f.rocket.observe();
        let obs: Vec<f64> = obs32.iter().map(|&x| x as f64).collect();
        let value = self.policy.value(&obs32).map(|v| v as f64);
        let layers = brainview::from_tensors(&self.policy.weights);
        self.brain_view.show(ui, area, &self.t, &layers, &obs, value);
    }

    fn brain_panel(&mut self, ui: &mut Ui) {
        self.heading(ui, "The rocket's brain");
        let m = self.meta();
        let w = &self.policy.weights;
        let n_params: usize = w.iter().map(|t| t.data.len()).sum();
        let mut sizes = vec![w[0].rows()];
        sizes.extend(w.as_chunks::<2>().0.iter().map(|p| p[0].cols()));
        let join = |s: &[usize]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" > ");
        self.line(ui, &format!("Layers: {}", join(&sizes)));
        self.line(ui, &format!("Connections and biases: {}", commas(n_params as u64)));
        self.line(
            ui,
            &if m.is_null() {
                "Not trained yet".into()
            } else {
                format!("Trained for {} steps", commas(m["timesteps"].as_u64().unwrap_or(0)))
            },
        );
        ui.add_space(6.0);
        self.muted(
            ui,
            &format!("Left: the {} numbers it senses. Right: throttle, engine angle and side thrusters.", sizes[0]),
        );
        self.muted(
            ui,
            "Dots light up live as one rocket flies: orange positive, blue negative. With Live signal on, lines are the \
             connections carrying the most right now; off, the strongest weights. Hover a dot or line to see what it is. \
             Scroll to zoom in for every neuron and more lines. Click a dot to trace its strongest chain from inputs to \
             outputs. Confidence (top right) is the critic's live guess of how the flight will go.",
        );
        self.muted(ui, "The graph below shows one output against one input, with a polynomial that matches it. Click an input or output dot to change it.");
        let (n, width) = self.plan();
        let new = vec![width; n];
        let inputs = sizes[0];
        let chain = |h: &[usize]| -> Vec<usize> {
            std::iter::once(inputs).chain(h.iter().copied()).chain([rl_core::sim::ACT_DIM]).collect()
        };
        let work = |h: &[usize]| chain(h).windows(2).map(|x| x[0] * x[1]).sum::<usize>() as f64;
        let weights = chain(&new).windows(2).map(|x| x[0] * x[1] + x[1]).sum::<usize>();
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            let label = self.resize_label();
            if self.button(ui, label, false, 34.0) {
                self.apply_resize();
            }
            let d_w = self.plus_minus(ui, "Neurons per layer", &width.to_string());
            let d_n = self.plus_minus(ui, "Hidden layers", &n.to_string());
            if d_w != 0 || d_n != 0 {
                let i = WIDTHS.iter().position(|&x| x == width).unwrap_or(2) as i64;
                self.brain_plan = Some(((n as i64 + d_n).clamp(1, 4) as usize, WIDTHS[(i + d_w).clamp(0, 4) as usize]));
                self.confirm_resize = false;
            }
            self.muted(
                ui,
                &format!(
                    "Size: {} weights, about {:.1}x the work",
                    commas(weights as u64),
                    work(&new) / work(&rl_core::ppo::DEFAULT_HIDDEN)
                ),
            );
            ui.label(egui::RichText::new("Brain builder").font(font(17.0, "semibold")).color(self.t.ink));
            if !self.resize_status.is_empty() {
                ui.label(egui::RichText::new(self.resize_status.clone()).color(self.t.ok));
            }
        });
    }

    fn toggle_dark(&mut self) {
        self.cfg.flip("dark");
        self.t = theme::get(self.cfg.flag("dark"));
    }

    // ------------------------------------------------------------ frame
    pub fn frame(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        self.poll_training();
        self.creatures.poll();
        #[cfg(not(target_arch = "wasm32"))]
        self.swap_in_update();
        if self.styled != Some(self.t.dark) {
            crate::style::apply(&ctx, &self.t);
            self.styled = Some(self.t.dark);
        }
        let full = ctx.content_rect();
        self.view = View::fit(
            Rect::from_min_max(pos2(full.left(), full.top() + TOP_H), pos2(full.right() - PANEL_W, full.bottom())),
            &self.sim_cfg(),
        );
        // keyboard: Space relaunches in the Sandbox, F11 (or Esc in fullscreen) switches fullscreen
        let (space, f11, esc) = ui.input(|i| {
            (i.key_pressed(egui::Key::Space), i.key_pressed(egui::Key::F11), i.key_pressed(egui::Key::Escape))
        });
        if space && self.screen == Screen::Sandbox {
            self.launch();
        }
        if f11 || (esc && self.cfg.flag("fullscreen")) {
            self.cfg.flip("fullscreen");
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.cfg.flag("fullscreen")));
        }
        // the simulation runs at 30 steps a second (sped up in Settings), whatever the frame rate
        let speed = self.cfg.int("speed").clamp(1, 8) as f64;
        let speed = if self.screen == Screen::Replay { speed.max(2.0) } else { speed };
        self.pending_steps =
            (self.pending_steps + ui.input(|i| i.stable_dt).min(0.1) as f64 * 60.0 * speed).min(8.0 * speed);
        // a frame never spends more than STEP_BUDGET on the rockets: when they can't keep up (a big brain, a busy
        // computer) they slow down instead of the window, which would otherwise owe ever more steps each frame
        let t0 = web_time::Instant::now();
        while self.pending_steps >= 1.0 {
            self.update();
            self.pending_steps -= 1.0;
            if t0.elapsed() > STEP_BUDGET {
                self.pending_steps = 0.0;
                break;
            }
        }

        egui::Panel::top("tabs")
            .exact_size(TOP_H)
            .frame(egui::Frame::new().fill(self.t.topbar))
            .show(ui, |ui| self.top_bar(ui));
        egui::Panel::right("panel")
            .exact_size(PANEL_W)
            .resizable(false)
            .frame(egui::Frame::new().fill(self.t.panel).inner_margin(16.0).stroke(Stroke::new(1.0, self.t.line)))
            .show(ui, |ui| self.panel(ui));
        egui::CentralPanel::no_frame().frame(egui::Frame::new().fill(self.t.screen)).show(ui, |ui| match self.screen {
            Screen::Creatures => {
                let area = ui.max_rect();
                self.creatures.draw(ui, area, &self.cfg, &self.t);
            }
            Screen::Brain => self.draw_brain(ui),
            Screen::Sandbox => {
                self.sandbox_mouse(ui);
                self.draw_world(ui);
            }
            _ => self.draw_world(ui),
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.update_banner(&ctx);
        ctx.request_repaint();
    }

    // ------------------------------------------------------------ updates (computer only)
    /// Once at start (not in the selftest): tidy up after the last update and check for the next one.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn startup(&mut self, ctx: &egui::Context) {
        crate::updater::cleanup_old();
        if self.cfg.flag("check_updates_on_start") {
            self.updates.check(self.cfg.flag("auto_install_updates"), ctx);
        }
    }

    /// A downloaded update is ready: save everything, then swap it in and restart (this only returns if it failed).
    #[cfg(not(target_arch = "wasm32"))]
    fn swap_in_update(&mut self) {
        let Some(ready) = self.updates.lock().ready.take() else { return };
        self.shutdown();
        let msg = ready.run();
        let mut s = self.updates.lock();
        (s.status, s.busy) = (msg, false);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn update_banner(&mut self, ctx: &egui::Context) {
        let version = {
            let s = self.updates.lock();
            match &s.info {
                Some(i) if !s.dismissed && self.screen != Screen::Settings => i.version.clone(),
                _ => return,
            }
        };
        let full = ctx.content_rect();
        egui::Area::new(egui::Id::unique("update-banner"))
            .fixed_pos(pos2(full.left() + 16.0, full.bottom() - 96.0))
            .show(ctx, |ui| {
                egui::Frame::new().fill(self.t.panel).stroke(Stroke::new(1.0, self.t.line)).inner_margin(12.0).show(
                    ui,
                    |ui| {
                        ui.label(egui::RichText::new(format!("Update available: {version}")).color(self.t.ink));
                        ui.horizontal(|ui| {
                            if ui.add_sized([160.0, 30.0], egui::Button::new("Install and restart")).clicked() {
                                self.updates.install(ctx);
                            }
                            if ui.add_sized([80.0, 30.0], egui::Button::new("Later")).clicked() {
                                self.updates.lock().dismissed = true;
                            }
                        });
                    },
                );
            });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn updates_settings(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        self.toggle_row(ui, "check_updates_on_start", "Check for updates on open");
        self.toggle_row(ui, "auto_install_updates", "Install updates automatically");
        let (installable, status) = {
            let s = self.updates.lock();
            let status = match s.progress {
                Some(p) => format!("Downloading... {:.0}%", p * 100.0),
                None => s.status.clone(),
            };
            (s.info.as_ref().filter(|_| !s.busy).map(|i| i.version.clone()), status)
        };
        ui.horizontal(|ui| {
            if ui.add_sized([140.0, 30.0], egui::Button::new("Check for updates")).clicked() {
                self.updates.check(false, &ctx);
            }
            if let Some(v) = installable
                && ui.add_sized([150.0, 30.0], egui::Button::new(format!("Install {v}"))).clicked()
            {
                self.updates.install(&ctx);
            }
        });
        if !status.is_empty() {
            self.muted(ui, &status);
        }
        ui.horizontal(|ui| {
            if ui.add_sized([140.0, 30.0], egui::Button::new("Open error log")).clicked() {
                self.log_status = crate::updater::open_error_log();
            }
            if ui.add_sized([150.0, 30.0], egui::Button::new("Copy error log")).clicked() {
                let text = crate::updater::read_error_log();
                self.log_status = if text.trim().is_empty() {
                    "No errors logged. Nice.".into()
                } else {
                    let start = text.len().saturating_sub(60_000); // the latest errors are the useful ones
                    let start = (start..text.len()).find(|&i| text.is_char_boundary(i)).unwrap_or(0);
                    ctx.copy_text(text[start..].to_string());
                    "Copied the error log. Paste it into a message or issue.".into()
                };
            }
        });
        if !self.log_status.is_empty() {
            self.muted(ui, &self.log_status.clone());
        }
    }

    fn top_bar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let rect = ui.max_rect();
        ui.painter().line_segment([rect.left_bottom(), rect.right_bottom()], Stroke::new(1.0, self.t.line));
        let mut x = rect.left() + 12.0;
        for (s, label) in TABS {
            let w = ui.painter().layout_no_wrap(label.into(), font(17.0, "semibold"), self.t.ink).size().x + 28.0;
            let r = Rect::from_min_size(pos2(x, rect.top() + 8.0), vec2(w, 30.0));
            let resp = ui.interact(r, ui.scope_id().with(label), Sense::click());
            let on = self.screen == s;
            let col = if on || resp.hovered() { self.t.ink } else { self.t.muted };
            ui.painter().text(r.center(), Align2::CENTER_CENTER, label, font(14.0, "regular"), col);
            if on {
                ui.painter().rect_filled(
                    Rect::from_min_size(pos2(r.left() + 6.0, rect.top() + TOP_H - 3.0), vec2(w - 12.0, 3.0)),
                    0.0,
                    self.t.accent,
                );
            }
            if resp.clicked() {
                self.goto(s, &ctx);
            }
            x += w + 8.0;
        }
        let r = Rect::from_min_size(pos2(rect.right() - 112.0, rect.top() + 8.0), vec2(100.0, 30.0));
        let label = if self.t.dark { "Light mode" } else { "Dark mode" };
        if ui.put(r, egui::Button::new(label)).clicked() {
            self.toggle_dark();
        }
    }

    fn draw_world(&mut self, ui: &mut Ui) {
        let d = Drawer { p: ui.painter(), v: self.view, t: self.t, time: ui.input(|i| i.time) };
        let live = self.flyers.iter().find(|f| !f.rocket.done).map(|f| &f.rocket);
        d.world(live.map_or(&self.level, |r| &r.level), live, &self.stars);
        let race = self.screen == Screen::Race;
        if race {
            // each racer's trail in its lane colour, always on: the paths are half the show
            for (f, c) in self.flyers.iter().zip(self.racer_colors()) {
                let pts: Vec<Pos2> = f.trail.iter().step_by(2).map(|&(x, y)| self.view.w2s(x, y)).collect();
                d.p.add(egui::Shape::line(pts, Stroke::new(1.5, c.gamma_multiply(0.6))));
            }
        }
        d.flyers(&self.flyers, self.cfg.flag("trails") && !race, self.cfg.flag("show_rays") && !race);
        let m = self.meta();
        let n = |k: &str, m: &Value| commas(m[k].as_u64().unwrap_or(0));
        match self.screen {
            Screen::Brain | Screen::Creatures => {}
            Screen::Train | Screen::Settings => {
                let lv = self.train_view_level;
                d.counter(
                    &format!("#{}", n("episodes", &m)),
                    &format!("{} landings", n("landings", &m)),
                    &format!("AI Rocket learns Level {lv}: {}", LEVEL_NAMES[lv - 1]),
                );
            }
            Screen::Watch => {
                let lv = self.watch_level_n;
                d.counter(
                    &format!("#{}", commas(self.watch_attempts as u64)),
                    &format!("{} landings", commas(self.watch_landed as u64)),
                    &format!("Level {lv}: {}", LEVEL_NAMES[lv - 1]),
                );
            }
            Screen::Race => {
                for (i, (f, c)) in self.flyers.iter().zip(self.racer_colors()).enumerate() {
                    let at = self.view.w2s(f.rocket.x, f.rocket.y) - vec2(0.0, 2.2 * self.view.scale);
                    d.text(&(i + 1).to_string(), at, font(15.0, "semibold"), c, Align2::CENTER_BOTTOM);
                }
                let lv = self.race_level_n;
                d.counter(
                    &format!("Race {}", self.races + !self.all_done() as usize),
                    "First to land wins",
                    &format!("Level {lv}: {}", LEVEL_NAMES[lv - 1]),
                );
            }
            Screen::Replay => {
                let (rm, lv) = (self.replay_meta(), self.replay_level_n);
                d.counter(
                    &format!("#{}", n("episodes", &rm)),
                    &format!("{} landings during training", n("landings", &rm)),
                    &format!("AI Rocket learns Level {lv}: {}", LEVEL_NAMES[lv - 1]),
                );
            }
            Screen::Sandbox => {
                let lv = self.edit.as_ref().unwrap();
                d.p.circle_stroke(
                    self.view.w2s(lv.spawn.0, lv.spawn.1),
                    1.2 * self.view.scale,
                    Stroke::new(1.0, self.t.accent),
                );
                if let Some(Drag::Draw(x0, y0, x1, y1)) = self.drag {
                    let r = self.view.rect([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]);
                    d.p.rect_stroke(r, 0.0, Stroke::new(2.0, self.t.accent), egui::StrokeKind::Inside);
                }
            }
        }
    }

    // ------------------------------------------------------------ panel
    fn heading(&self, ui: &mut Ui, s: &str) {
        ui.label(egui::RichText::new(s).font(font(17.0, "semibold")).color(self.t.ink));
        ui.add_space(8.0);
    }
    fn muted(&self, ui: &mut Ui, s: &str) {
        ui.label(egui::RichText::new(s).color(self.t.muted));
    }
    fn line(&self, ui: &mut Ui, s: &str) {
        ui.label(egui::RichText::new(s).color(self.t.ink));
    }
    fn button(&self, ui: &mut Ui, label: &str, on: bool, h: f32) -> bool {
        let w = ui.available_width();
        ui.add_sized([w, h], btn(&self.t, label, on)).clicked()
    }
    /// A row with a label on the left and its control on the right.
    fn row(&self, ui: &mut Ui, label: &str, value: &str, add: impl FnOnce(&mut Ui)) {
        ui.horizontal(|ui| {
            ui.set_height(30.0);
            ui.label(egui::RichText::new(label).color(self.t.ink));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                add(ui);
                if !value.is_empty() {
                    ui.label(egui::RichText::new(value).color(self.t.ink));
                }
            });
        });
    }

    fn panel(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.spacing_mut().item_spacing.y = 6.0;
        match self.screen {
            Screen::Train => self.train_panel(ui, &ctx),
            Screen::Watch | Screen::Replay => self.levels_panel(ui, &ctx),
            Screen::Race => self.race_panel(ui),
            Screen::Sandbox => self.sandbox_panel(ui, &ctx),
            Screen::Settings => self.settings_panel(ui),
            Screen::Brain => self.brain_panel(ui),
            Screen::Creatures => self.creatures.panel(ui, &mut self.cfg, &self.t),
        }
    }

    fn train_panel(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        self.heading(ui, "Train the AI");
        let training = self.training();
        if self.button(ui, if training { "Stop training" } else { "Start training" }, training, 40.0) {
            if training { self.stop_training(false) } else { self.start_training(ctx) }
        }
        let mut status = self.train_status.clone();
        if training && self.train_sps > 0.0 {
            status += &format!(", {} steps/s", commas(self.train_sps as u64));
        }
        if training && self.focus_level > 0 {
            status += &format!(", drilling level {}", self.focus_level);
        }
        if training && self.sandbox_train.is_some() {
            status += ", drilling your Sandbox";
        }
        self.muted(ui, &status);
        ui.add_space(6.0);
        let m = self.meta();
        let lvl = self.train_level();
        let n = |k: &str| commas(m[k].as_u64().unwrap_or(0));
        for (label, val) in [
            ("Practice steps", n("timesteps")),
            ("Attempts", n("episodes")),
            ("Landings", n("landings")),
            ("Unlocked level", format!("{lvl}. {}", LEVEL_NAMES[lvl - 1])),
        ] {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(label).color(self.t.muted));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(val).color(self.t.ink))
                });
            });
        }
        ui.add_space(8.0);
        self.muted(ui, "Landing rate per level (red line = unlock)");
        for (i, name) in LEVEL_NAMES.iter().enumerate() {
            let lv = i + 1;
            let rate = m["rates"][lv.to_string()].as_f64();
            let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 16.0), Sense::hover());
            let p = ui.painter();
            let col = if lv <= lvl { self.t.ink } else { self.t.locked };
            p.text(rect.left_center(), Align2::LEFT_CENTER, format!("{lv}. {name}"), font(14.0, "regular"), col);
            let bar =
                Rect::from_min_size(pos2(rect.left() + 140.0, rect.center().y - 5.0), vec2(rect.width() - 190.0, 10.0));
            p.rect_filled(bar, 0.0, self.t.track);
            let need = PASS_RATE[i];
            if let Some(r) = rate {
                let fill = Rect::from_min_size(bar.min, vec2(bar.width() * r as f32, 10.0));
                p.rect_filled(fill, 0.0, if r >= need { self.t.ok } else { self.t.warn });
                p.text(
                    rect.right_center(),
                    Align2::RIGHT_CENTER,
                    format!("{:.0}%", r * 100.0),
                    font(14.0, "regular"),
                    self.t.ink,
                );
            }
            let mark = bar.left() + bar.width() * need as f32;
            p.line_segment(
                [pos2(mark, bar.top() - 2.0), pos2(mark, bar.bottom() + 2.0)],
                Stroke::new(1.0, self.t.fail),
            );
        }
        ui.add_space(8.0);
        for line in self.train_log.iter().rev().take(4).rev() {
            ui.label(egui::RichText::new(line).color(self.t.ok));
        }
        if m.is_null() {
            self.muted(ui, "The rocket hasn't learned anything yet. Press Start training and watch: it will crash a lot before it figures it out.");
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            let label = if self.confirm_reset { "Click again to wipe all progress" } else { "Reset brain" };
            if self.button(ui, label, false, 32.0) {
                self.reset_brain();
            }
        });
    }

    fn levels_panel(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        let watch = self.screen == Screen::Watch;
        if watch {
            self.heading(ui, "Watch the AI");
            self.line(ui, &format!("Level: {}. {}", self.watch_level_n, LEVEL_NAMES[self.watch_level_n - 1]));
            let rate = if self.watch_attempts > 0 {
                self.watch_landed as f64 / self.watch_attempts as f64 * 100.0
            } else {
                0.0
            };
            self.line(ui, &format!("Landed {} of {} ({rate:.0}%)", self.watch_landed, self.watch_attempts));
            if !self.level.twist.is_empty() {
                self.muted(ui, &self.level.twist.chars().take(44).collect::<String>());
            }
        } else {
            self.heading(ui, "Training Replay");
            let m = self.replay_meta();
            if self.focusing() {
                let rate = self.meta()["rates"][self.replay_level_n.to_string()].as_f64();
                self.line(ui, "Drilling this level with the latest brain");
                self.line(
                    ui,
                    &rate.map_or("Landing rate here: -".into(), |r| format!("Landing rate here: {:.0}%", r * 100.0)),
                );
                self.muted(ui, &self.train_status.chars().take(44).collect::<String>());
            } else if !self.ckpts.is_empty() {
                self.line(ui, &format!("Checkpoint {} of {}", self.replay_idx + 1, self.ckpts.len()));
                self.line(ui, &format!("Trained for {} steps", commas(m["timesteps"].as_u64().unwrap_or(0))));
                self.line(
                    ui,
                    &format!("Curriculum level reached: {}", m["level"].as_u64().map_or("?".into(), |l| l.to_string())),
                );
            } else {
                self.muted(ui, "No checkpoints yet. Train for a while and a snapshot is saved every 100,000 steps.");
            }
        }
        ui.add_space(10.0);
        self.muted(ui, if watch { "Pick a level:" } else { "Level to replay:" });
        let cur = if watch { self.watch_level_n } else { self.replay_level_n };
        if let Some(lv) = self.level_grid(ui, cur) {
            if watch {
                self.watch_level_n = lv;
                self.new_watch_round();
            } else {
                self.replay_level_n = lv;
                self.start_replay();
            }
        }
        ui.add_space(8.0);
        if watch {
            if self.button(ui, "New layout", false, 32.0) {
                self.new_watch_round();
            }
            return;
        }
        ui.columns(2, |c| {
            if c[0].add_sized([c[0].available_width(), 32.0], egui::Button::new("Restart")).clicked() {
                self.start_replay();
            }
            if c[1].add_sized([c[1].available_width(), 32.0], egui::Button::new("Skip ahead")).clicked() {
                self.replay_idx = (self.replay_idx + 5).min(self.ckpts.len().saturating_sub(1));
                self.new_replay_batch();
            }
        });
        let label =
            if self.focusing() { "Training on this level (click to stop)" } else { "Train the brain on this level" };
        if self.button(ui, label, self.focusing(), 32.0) {
            self.toggle_focus(ctx);
        }
    }

    /// Two columns of level buttons; returns the one clicked.
    fn level_grid(&self, ui: &mut Ui, cur: usize) -> Option<usize> {
        let mut picked = None;
        egui::Grid::new("levels").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            let w = (ui.available_width() - 8.0) / 2.0;
            for (i, name) in LEVEL_NAMES.iter().enumerate() {
                let lv = i + 1;
                if ui.add_sized([w, 32.0], btn(&self.t, format!("{lv}. {name}"), cur == lv)).clicked() {
                    picked = Some(lv);
                }
                if lv % 2 == 0 {
                    ui.end_row();
                }
            }
        });
        picked
    }

    fn race_panel(&mut self, ui: &mut Ui) {
        self.heading(ui, "Race");
        self.muted(ui, "Your brain now against snapshots from earlier in its training. Same level, same start.");
        ui.add_space(6.0);
        let colors = self.racer_colors();
        for (i, f) in self.flyers.iter().enumerate() {
            let r = &f.rocket;
            let (status, col) = match r.result {
                None => ("Flying".to_string(), self.t.muted),
                Some(Outcome::Landed) => (format!("Landed in {:.1} s", r.steps as f64 * DT), self.t.ok),
                Some(Outcome::Crashed) => ("Crashed".to_string(), self.t.fail),
                Some(Outcome::Timeout) => ("Ran out of time".to_string(), self.t.muted),
            };
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                ui.painter().rect_filled(dot, 2.0, colors[i]);
                ui.label(egui::RichText::new(format!("{}. {}", i + 1, self.racer_name(i))).color(self.t.ink));
            });
            ui.horizontal(|ui| {
                ui.add_space(20.0);
                ui.label(egui::RichText::new(status).color(col));
                let wins = self.race_wins.get(i).copied().unwrap_or(0);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format!("{wins} win{}", if wins == 1 { "" } else { "s" }))
                            .color(self.t.ink),
                    );
                });
            });
        }
        if self.ckpts.is_empty() {
            self.muted(ui, "No snapshots to race yet. Train for a while and one is saved every 100,000 steps.");
        } else {
            self.muted(ui, &format!("{} races so far. Ties count as a win for each.", self.races));
        }
        ui.add_space(6.0);
        let d = self.plus_minus(ui, "Racers", &self.race_size.to_string());
        if d != 0 {
            self.race_size = (self.race_size as i64 + d).clamp(2, 4) as usize;
            self.new_race();
        }
        ui.add_space(6.0);
        self.muted(ui, "Pick a level:");
        if let Some(lv) = self.level_grid(ui, self.race_level_n) {
            self.race_level_n = lv;
            self.race_lineup.clear(); // a new level starts a fresh scoreboard
            self.new_race();
        }
        ui.add_space(8.0);
        if self.button(ui, "Next race", false, 32.0) {
            self.new_race();
        }
    }

    fn sandbox_panel(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        self.heading(ui, "Sandbox");
        for l in [
            "Drag the pad to move it.",
            "Drag empty space to draw a block.",
            "Drag a block to move it.",
            "Right-click a block to delete it.",
            "Drag the circle to move the launch point.",
            "Space launches again.",
        ] {
            self.muted(ui, l);
        }
        let (ok, n) = self.sandbox_results;
        self.line(ui, &format!("Landed {ok} of {n}"));
        if let (true, Some(r)) = (self.sandbox_training(), self.meta()["rates"]["0"].as_f64()) {
            self.muted(ui, &format!("Training lands {:.0}% here", r * 100.0));
        }
        ui.add_space(6.0);
        if self.button(ui, "Launch rocket", false, 34.0) {
            self.launch();
        }
        if self.button(ui, "Auto relaunch", self.auto_relaunch, 32.0) {
            self.auto_relaunch = !self.auto_relaunch;
        }
        ui.add_space(6.0);
        self.muted(ui, "Presets");
        ui.columns(3, |c| {
            for (i, (label, kind)) in [("Gap", "gap"), ("Random", "random"), ("Clear", "clear")].into_iter().enumerate()
            {
                if c[i].add_sized([c[i].available_width(), 32.0], egui::Button::new(label)).clicked() {
                    self.sandbox_preset(kind);
                }
            }
        });
        ui.add_space(6.0);
        let lv = self.edit.clone().unwrap();
        let world =
            WORLDS.iter().find(|(_, g)| *g == lv.gravity).map_or(format!("{:.1}", lv.gravity), |(n, _)| n.to_string());
        let rows: [(&str, String, f64); 6] = [
            ("Wind", format!("{:+.1}", lv.wind), 0.5),
            ("Pad width", format!("{:.1} m", lv.pad_w), 0.2),
            ("Pad speed", format!("{:+.2} m/s", self.edit_pad_speed), 0.25),
            ("Wind swing", format!("{:.1}", lv.wind_amp), 0.5),
            ("Gravity", format!("{world} {}", lv.gravity), 1.0),
            ("Fuel", if lv.fuel != 0.0 { format!("{:.0} s", lv.fuel) } else { "No limit".into() }, 2.0),
        ];
        for (k, (label, val, step)) in rows.into_iter().enumerate() {
            let mut delta = 0.0;
            self.row(ui, &format!("{label}: {val}"), "", |ui| {
                if ui.add_sized([38.0, 30.0], egui::Button::new("+")).clicked() {
                    delta = step;
                }
                if ui.add_sized([38.0, 30.0], egui::Button::new("-")).clicked() {
                    delta = -step;
                }
            });
            if delta != 0.0 {
                self.sandbox_bump(k, delta);
            }
        }
        let sea = lv.bob_amp != 0.0;
        let mut flip = false;
        self.row(ui, "Sea barge", "", |ui| {
            flip = ui.add_sized([84.0, 30.0], btn(&self.t, if sea { "On" } else { "Off" }, sea)).clicked()
        });
        if flip {
            let lv = self.edit();
            lv.bob_amp = if sea { 0.0 } else { 0.35 };
            lv.pad_dy = 0.0;
            self.sandbox_dirty = true;
            self.launch();
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            let label = if !self.sandbox_training() {
                "Train the brain on this"
            } else if self.sandbox_dirty {
                "Train on my changes"
            } else {
                "Training on this (click to stop)"
            };
            if self.button(ui, label, self.sandbox_training(), 32.0) {
                self.toggle_sandbox_train(ctx);
            }
        });
    }

    fn sandbox_bump(&mut self, k: usize, d: f64) {
        let r1 = |x: f64| (x * 10.0).round() / 10.0;
        match k {
            0 => self.edit().wind = r1((self.edit.as_ref().unwrap().wind + d).clamp(-3.0, 3.0)),
            1 => self.edit().pad_w = r1((self.edit.as_ref().unwrap().pad_w + d).clamp(1.6, 6.0)),
            2 => {
                self.edit_pad_speed = ((self.edit_pad_speed + d).clamp(-2.0, 2.0) * 100.0).round() / 100.0;
                let s = self.edit_pad_speed;
                for f in &mut self.flyers {
                    f.rocket.level.pad_vx = s;
                }
            }
            3 => {
                let lv = self.edit();
                lv.wind_amp = r1((lv.wind_amp + d).clamp(0.0, 3.0));
                (lv.gust, lv.wind_period) = (0.3 * lv.wind_amp, 6.0);
            }
            4 => {
                let gs: Vec<f64> = WORLDS.iter().map(|w| w.1).collect();
                let lv = self.edit();
                let i = gs.iter().position(|&g| g == lv.gravity).unwrap_or(2) as i64;
                lv.gravity = gs[(i + d as i64).clamp(0, gs.len() as i64 - 1) as usize];
            }
            _ => {
                let lv = self.edit();
                lv.fuel = (lv.fuel + d).clamp(0.0, 20.0);
            }
        }
        self.level_changed();
    }

    fn settings_panel(&mut self, ui: &mut Ui) {
        self.heading(ui, "Settings");
        self.muted(ui, &format!("Version {}   F11: fullscreen", env!("CARGO_PKG_VERSION")));
        ui.add_space(6.0);
        for (key, label) in [("trails", "Show flight trails"), ("show_rays", "Show sensor rays")] {
            let on = self.cfg.flag(key);
            let mut click = false;
            self.row(ui, label, "", |ui| {
                click = ui.add_sized([70.0, 30.0], btn(&self.t, if on { "On" } else { "Off" }, on)).clicked()
            });
            if click {
                self.cfg.flip(key);
            }
        }
        for (key, label, lo, hi) in [
            ("rockets", "Rockets on screen", 1, 12),
            ("speed", "Simulation speed", 1, 8),
            ("train_workers", "Training CPU threads", 0, 32),
        ] {
            let v = self.cfg.int(key);
            let shown = match key {
                "speed" => format!("{v}x"),
                "train_workers" if v == 0 => "Auto".into(),
                _ => v.to_string(),
            };
            let d = self.plus_minus(ui, label, &shown);
            if d != 0 {
                self.cfg.set(key, (v + d).clamp(lo, hi));
            }
        }
        let method = self.cfg.text("train_method").to_string();
        let mut next = false;
        let label = match method.as_str() {
            "es" => "Evolution (slow, experimental)",
            "sac" => "SAC",
            _ => "PPO",
        };
        self.row(ui, "Method", "", |ui| next = ui.add_sized([200.0, 30.0], egui::Button::new(label)).clicked());
        if next {
            let order = ["ppo", "es", "sac"];
            let i = order.iter().position(|&m| m == method).unwrap_or(0);
            self.cfg.set("train_method", order[(i + 1) % 3]);
        }
        if cfg!(not(target_arch = "wasm32")) && method == "ppo" {
            let device = self.cfg.text("train_device").to_string();
            let label = match device.as_str() {
                "cpu" => "Processor",
                "gpu" => "Graphics card",
                _ => "Auto (picks the faster)",
            };
            let mut next = false;
            self.row(ui, "Learning on", "", |ui| {
                next = ui.add_sized([200.0, 30.0], egui::Button::new(label)).clicked()
            });
            if next {
                let order = ["auto", "gpu", "cpu"];
                let i = order.iter().position(|&m| m == device).unwrap_or(0);
                self.cfg.set("train_device", order[(i + 1) % 3]);
            }
        }
        let cfg = self.sim_cfg();
        let d = self.plus_minus(ui, "Flight time limit", &format!("{:.0} s", cfg.flight_steps() as f64 * DT));
        if d != 0 {
            let i = FLIGHT_STEPS.iter().position(|&s| s == cfg.max_steps).unwrap_or(1) as i64;
            self.cfg.set("max_steps", FLIGHT_STEPS[(i + d).clamp(0, 5) as usize]);
        }
        self.toggle_row(ui, "random_spawn", "Random start spots");
        let d = self.plus_minus(ui, "Map size", &format!("{:.0} x {:.0} m", cfg.w(), cfg.h()));
        if d != 0 {
            let i = MAP_SIZES.iter().position(|&m| m == cfg.map).unwrap_or(0) as i64;
            self.cfg.set("map_size", MAP_SIZES[(i + d).clamp(0, 3) as usize]);
            self.new_train_round();
        }
        self.toggle_row(ui, "engine_failures", "Engine failures");
        self.toggle_row(ui, "surprises", "Surprises on every level");
        ui.add_space(4.0);
        self.muted(ui, "Training changes take effect when you leave Settings.");
        #[cfg(not(target_arch = "wasm32"))]
        {
            ui.add_space(8.0);
            self.updates_settings(ui);
        }
    }

    fn toggle_row(&mut self, ui: &mut Ui, key: &str, label: &str) {
        let on = self.cfg.flag(key);
        let mut click = false;
        self.row(ui, label, "", |ui| {
            click = ui.add_sized([70.0, 30.0], btn(&self.t, if on { "On" } else { "Off" }, on)).clicked()
        });
        if click {
            self.cfg.flip(key);
        }
    }

    /// A row with - and + buttons; returns -1, 0 or 1.
    fn plus_minus(&self, ui: &mut Ui, label: &str, value: &str) -> i64 {
        let mut d = 0;
        self.row(ui, label, value, |ui| {
            if ui.add_sized([38.0, 30.0], egui::Button::new("+")).clicked() {
                d = 1;
            }
            if ui.add_sized([38.0, 30.0], egui::Button::new("-")).clicked() {
                d = -1;
            }
        });
        d
    }

    /// Selftest: show screen i of SELFTEST (the Sandbox and Settings in both themes).
    pub fn selftest_tab(&mut self, i: usize, ctx: &egui::Context) {
        let (s, dark) = SELFTEST[i];
        if self.t.dark != dark {
            self.t = theme::get(dark);
        }
        self.goto(s, ctx);
        if i == 0 {
            self.start_training(ctx); // the last shot (Train again) then shows it running
        }
        if i == 6 {
            self.creatures.selftest_evolve(&self.cfg, ctx);
        }
        self.creatures.show_brain = i == 9;
    }

    pub fn shutdown(&mut self) {
        self.creatures.stop();
        self.stop_training(true);
    }
}

/// A button in the Python app's style: when on, filled with the accent ink and its text in btn_on_text.
pub fn btn<'a>(t: &Theme, label: impl Into<String>, on: bool) -> egui::Button<'a> {
    let text = egui::RichText::new(label.into());
    if on { egui::Button::new(text.color(t.btn_on_text)).fill(t.btn_on) } else { egui::Button::new(text) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn race_lineup_spreads_snapshots_and_ends_with_now() {
        assert_eq!(App::lineup(4, 0), vec![None]);
        assert_eq!(App::lineup(4, 2), vec![Some(0), Some(1), None]);
        assert_eq!(App::lineup(4, 10), vec![Some(0), Some(3), Some(6), None]);
        assert_eq!(App::lineup(2, 10), vec![Some(0), None]);
    }

    #[test]
    fn fastest_landing_wins_and_ties_share() {
        assert_eq!(App::race_winners(&[(true, 200), (false, 90), (true, 150)]), vec![2]);
        assert_eq!(App::race_winners(&[(true, 150), (true, 150), (false, 10)]), vec![0, 1]);
        assert!(App::race_winners(&[(false, 1), (false, 2)]).is_empty());
    }

    #[test]
    fn spawns_inside_or_next_to_a_block_are_left_out() {
        let mut lv = Level::new(&Cfg::default());
        lv.obstacles = vec![[5.0, 10.0, 9.0, 11.0]];
        for (spawn, blocked) in [((7.0, 10.5), true), ((4.5, 12.0), true), ((3.5, 10.5), false), ((7.0, 13.0), false)] {
            lv.spawn = spawn;
            assert_eq!(App::spawn_blocked(&lv), blocked, "{spawn:?}");
        }
    }
}
