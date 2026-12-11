//! The Creatures tab (creatureview.py and evolver.py): build a creature from joints, bones, muscles and wings,
//! evolve a brain that moves it on a background thread, and keep the best ones in a gallery.

use crate::background::{Background, Job};
use crate::brainview::{self, BrainView};
use crate::settings::{self, Settings};
use crate::theme::Theme;
use crate::view::font;
use eframe::egui::{self, Align2, Color32, Pos2, Rect, Sense, Stroke, Ui, pos2, vec2};
use rl_core::creatures::{
    self as cr, BRAINS, Body, Brain, Evolution, MAX_JOINTS, MIN_LEN, MUSCLE_RANGE, PRESETS, TASK_KEYS, Task, WORLDS,
    World, input_names, interp, layer_sizes, make_world, n_genes, n_muscle, n_shape, random_genome,
};
use rl_core::files;
use rl_core::levels::Rng;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use web_time::Instant;

const BUILD_SCALE: f32 = 80.0; // points per metre in the editor
const EVOLVE_SCALE: f32 = 55.0;
const SNAP: f64 = 0.125;
const TOOLS: [(&str, &str); 6] = [
    ("joint", "Joint"),
    ("bone", "Bone"),
    ("muscle", "Muscle"),
    ("wing", "Wing"),
    ("move", "Move"),
    ("delete", "Delete"),
];
const POP_MIN: i64 = 20;
const POP_MAX: i64 = 5000;
const GALLERY_ROWS: usize = 14;

fn tool_help(tool: &str) -> &'static str {
    match tool {
        "joint" => "Click to add a joint. Drag a joint to move it.",
        "bone" => {
            "Click a joint, then another, to join them with a stiff bone. Click empty space to add a joint on the end."
        }
        "muscle" => "Click a joint, then another, to join them with a muscle the brain can stretch and shorten.",
        "wing" => "Like a bone, but air pushes on it when it moves sideways, so flapping can lift. Muscles flap it.",
        "move" => "Drag joints around.",
        _ => "Click a joint, bone or muscle to remove it.",
    }
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / (ab.length_sq() + 1e-9)).clamp(0.0, 1.0);
    (a + ab * t - p).length()
}

fn muscle_label(k: usize, v: f64) -> String {
    format!("Muscle {}: {:+.0}%", k + 1, v * MUSCLE_RANGE * 100.0)
}

// ---------------------------------------------------------------- files (evolver.py)
pub fn folder() -> PathBuf {
    let d = settings::app_dir().join("creatures");
    let _ = files::create_dir_all(&d);
    d
}

fn body_path(d: &Path) -> PathBuf {
    d.join("body.json")
}

/// One file per task, world and body settings. Earth with a fixed body keeps the pre-v0.8 name.
fn evo_path(d: &Path, task: &str, world: &str, shape: bool, (grow, muscle): (bool, bool)) -> PathBuf {
    let extra = format!(
        "{}{}{}{}",
        if world == "earth" { String::new() } else { format!("_{world}") },
        if shape { "_body" } else { "" },
        if grow { "_grow" } else { "" },
        if muscle { "_muscle" } else { "" }
    );
    d.join(format!("evolution_{task}{extra}.npz"))
}

fn progress_files(d: &Path) -> Vec<PathBuf> {
    files::list(d)
        .into_iter()
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("evolution_") && n.ends_with(".npz"))
        })
        .collect()
}

#[derive(Clone)]
struct Setup {
    body: Body,
    task: Task,
    pop: usize,
    hidden: Vec<usize>,
    world: String,
    shape: bool,
    grow: bool,
    muscle: bool,
}

impl Setup {
    fn path(&self, d: &Path) -> PathBuf {
        evo_path(d, self.task.key, &self.world, self.shape, (self.grow, self.muscle))
    }
}

fn load_evolution(d: &Path, s: &Setup) -> Option<Evolution> {
    Evolution::load(&s.path(d), s.body.clone(), s.task.clone(), s.pop, &s.hidden, &s.world, s.shape, (s.grow, s.muscle))
        .ok()
}

fn seed() -> u64 {
    web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(1, |t| t.as_nanos() as u64)
}

/// What the app needs to show progress and replay the latest generation.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Snapshot {
    gen_n: u64,
    history: Vec<(f64, f64)>,
    top: Vec<Vec<f32>>,
    top_fit: Vec<f64>,
    best_ever: f64,
    best_genome: Vec<f32>,
    pop: usize,
    body: Value,      // the body top belongs to: with grow on, no longer the one drawn
    best_body: Value, // the body best_genome belongs to
}

fn snapshot(e: &Evolution) -> Snapshot {
    Snapshot {
        gen_n: e.generation,
        history: e.history.clone(),
        top: e.top.clone(),
        top_fit: e.top_fit.clone(),
        best_ever: e.best_fit,
        best_genome: e.best_genome.clone(),
        pop: e.pop(),
        body: e.body.to_json(),
        best_body: e.best_body.to_json(),
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
enum Msg {
    Gen(Snapshot, f64),
    Stopped(Snapshot),
    Error(String),
}

/// Evolution in the background, so the app stays smooth while generations run (evolver.background).
struct Evolving {
    rx: Receiver<Msg>,
    bg: Background,
}

struct Run {
    evo: Evolution,
    path: PathBuf,
    tx: Sender<Msg>,
    last_save: Instant,
    repaint: Box<dyn Fn() + Send>,
}

impl Job for Run {
    fn step(&mut self) -> bool {
        let t0 = Instant::now();
        self.evo.step();
        let _ = self.tx.send(Msg::Gen(snapshot(&self.evo), t0.elapsed().as_secs_f64()));
        (self.repaint)();
        if self.last_save.elapsed().as_secs() > 10 {
            if let Err(e) = self.evo.save(&self.path) {
                let _ = self.tx.send(Msg::Error(format!("Couldn't save: {e}")));
            }
            self.last_save = Instant::now();
        }
        true
    }

    fn finish(self: Box<Self>) {
        if let Err(e) = self.evo.save(&self.path) {
            let _ = self.tx.send(Msg::Error(format!("Couldn't save: {e}")));
        }
        let _ = self.tx.send(Msg::Stopped(snapshot(&self.evo)));
        (self.repaint)();
    }
}

fn begin(d: &Path, s: &Setup, repaint: Box<dyn Fn() + Send>) -> (Receiver<Msg>, Run) {
    let (tx, rx) = channel();
    let evo = load_evolution(d, s).unwrap_or_else(|| {
        Evolution::new(s.body.clone(), s.task.clone(), s.pop, &s.hidden, seed(), &s.world, s.shape, (s.grow, s.muscle))
    });
    let path = s.path(d);
    (rx, Run { evo, path, tx, last_save: Instant::now(), repaint })
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn spec(d: &Path, s: &Setup) -> Value {
    json!({"dir": d, "body": s.body.to_json(), "task": s.task.key, "pop": s.pop, "hidden": s.hidden,
        "world": s.world, "shape": s.shape, "grow": s.grow, "muscle": s.muscle})
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn from_spec(v: &Value) -> Option<(PathBuf, Setup)> {
    let setup = Setup {
        body: Body::from_json(&v["body"]).ok()?,
        task: cr::task(v["task"].as_str()?)?,
        pop: v["pop"].as_u64()? as usize,
        hidden: v["hidden"].as_array()?.iter().map(|h| h.as_u64().map(|h| h as usize)).collect::<Option<_>>()?,
        world: v["world"].as_str()?.into(),
        shape: v["shape"].as_bool()?,
        grow: v["grow"].as_bool().unwrap_or(false),
        muscle: v["muscle"].as_bool().unwrap_or(false),
    };
    Some((PathBuf::from(v["dir"].as_str()?), setup))
}

/// The worker's side of the web page: start evolving from what Evolving::start sent.
#[cfg(target_arch = "wasm32")]
pub fn remote(v: &Value) -> crate::background::Remote {
    let Some((d, s)) = from_spec(v) else {
        let err = serde_json::to_value(Msg::Error("Couldn't read the evolution settings.".into())).unwrap();
        return (None, Box::new(move || vec![err.clone()]));
    };
    let (rx, run) = begin(&d, &s, Box::new(|| {}));
    let drain = move || rx.try_iter().filter_map(|m| serde_json::to_value(m).ok()).collect();
    (Some(Box::new(run) as Box<dyn Job>), Box::new(drain))
}

impl Evolving {
    #[cfg(not(target_arch = "wasm32"))]
    fn start(d: PathBuf, s: Setup, repaint: impl Fn() + Send + 'static) -> Evolving {
        let (rx, run) = begin(&d, &s, Box::new(repaint));
        Evolving { rx, bg: Background::start(run) }
    }

    /// In a browser, evolution runs in a worker so the page stays smooth.
    #[cfg(target_arch = "wasm32")]
    fn start(d: PathBuf, s: Setup, repaint: impl Fn() + Send + 'static) -> Evolving {
        let (tx, rx) = channel();
        let bg = Background::start_remote("evolve", spec(&d, &s), &d, move |v| {
            if let Ok(m) = serde_json::from_value(v.clone()) {
                let _ = tx.send(m);
            }
            repaint();
        });
        Evolving { rx, bg }
    }

    fn running(&self) -> bool {
        self.bg.running()
    }

    fn stop_and_wait(&mut self) {
        self.bg.stop_and_wait();
    }
}

struct GalleryEntry {
    name: String,
    body: Body,
    task: String,
    world: String,
    hidden: Vec<usize>,
    genome: Vec<f32>,
    muscle: bool,
    fitness: f64,
    gen_n: u64,
    path: PathBuf,
}

fn gallery(d: &Path) -> Vec<GalleryEntry> {
    let mut paths: Vec<PathBuf> =
        files::list(&d.join("gallery")).into_iter().filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    paths.sort();
    paths.reverse(); // newest first
    paths
        .into_iter()
        .filter_map(|path| {
            let e: Value = serde_json::from_str(&files::read_to_string(&path).ok()?).ok()?;
            let task = e["task"].as_str()?.to_string();
            let world = e["world"].as_str()?.to_string();
            if cr::task(&task).is_none() || !WORLDS.iter().any(|w| w.0 == world) {
                return None;
            }
            let body = Body::from_json(&e["body"]).ok()?;
            let hidden: Vec<usize> =
                e["hidden"].as_array()?.iter().map(|h| h.as_u64().map(|h| h as usize)).collect::<Option<_>>()?;
            let genome: Vec<f32> =
                e["genome"].as_array()?.iter().map(|g| g.as_f64().map(|g| g as f32)).collect::<Option<_>>()?;
            if genome.len() < n_genes(&layer_sizes(&body, &hidden)) {
                return None;
            }
            Some(GalleryEntry {
                name: e["name"].as_str().unwrap_or("Creature").into(),
                body,
                task,
                world,
                hidden,
                genome,
                muscle: e["muscle"].as_bool().unwrap_or(false),
                fitness: e["fitness"].as_f64()?,
                gen_n: e["gen"].as_u64().unwrap_or(0),
                path,
            })
        })
        .collect()
}

fn timestamp() -> (String, String) {
    // local time is not in std; UTC from the clock keeps the names sortable, like Python's local-time stamps
    let s = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (s.div_euclid(86400), s.rem_euclid(86400));
    let (h, m, sec) = (rem / 3600, rem % 3600 / 60, rem % 60);
    // civil date from days since 1970 (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (mo <= 2) as i64;
    (format!("{y:04}{mo:02}{d:02}-{h:02}{m:02}{sec:02}"), format!("{y:04}-{mo:02}-{d:02} {h:02}:{m:02}"))
}

// ---------------------------------------------------------------- the screen
struct Replay {
    world: World,
    brains: Vec<Brain>,
    fits: Option<Vec<f64>>,
    gen_n: u64,
    pause: u32,
    body: Body,
    task: Task,
    place: &'static str,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Build,
    Evolve,
    Gallery,
}

pub struct Creatures {
    dir: PathBuf,
    pub body: Body,
    pub mode: Mode,
    tool: &'static str,
    sel: Option<usize>,
    drag: Option<usize>,
    evolving: Option<Evolving>,
    status: String,
    note: String,
    confirm_reset: bool,
    confirm_delete: bool,
    area: Rect,
    rng: Rng,
    info: Option<Snapshot>,
    replay: Option<Replay>,
    cam: [f64; 2],
    items: Vec<GalleryEntry>,
    pick: Option<usize>, // index into items
    pub show_brain: bool,
    brain_view: BrainView,
}

impl Creatures {
    pub fn new(cfg: &Settings) -> Creatures {
        let dir = folder();
        let body = Body::load(&body_path(&dir)).unwrap_or_else(|_| Body::preset("Walker").unwrap());
        let mut c = Creatures {
            dir,
            body,
            mode: Mode::Build,
            tool: "bone",
            sel: None,
            drag: None,
            evolving: None,
            status: String::new(),
            note: String::new(),
            confirm_reset: false,
            confirm_delete: false,
            area: Rect::from_min_size(Pos2::ZERO, vec2(1.0, 1.0)),
            rng: Rng::new(seed()),
            info: None,
            replay: None,
            cam: [0.0, 1.0],
            items: vec![],
            pick: None,
            show_brain: false,
            brain_view: BrainView::new(vec![], vec![], true, muscle_label),
        };
        c.load_progress(cfg);
        c
    }

    // ------------------------------------------------------------ settings
    fn task_key(cfg: &Settings) -> &'static str {
        TASK_KEYS.iter().copied().find(|&k| k == cfg.text("creature_task")).unwrap_or("run")
    }
    fn pop(cfg: &Settings) -> usize {
        cfg.0.get("creature_pop").and_then(Value::as_i64).unwrap_or(200).clamp(POP_MIN, POP_MAX) as usize
    }
    fn hidden(cfg: &Settings) -> Vec<usize> {
        let h: Option<Vec<usize>> = cfg
            .0
            .get("creature_brain")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(|v| v.as_u64().map(|v| v as usize)).collect());
        h.filter(|h| BRAINS.contains(&h.as_slice())).unwrap_or(cr::HIDDEN.to_vec())
    }
    fn world(cfg: &Settings) -> &'static str {
        WORLDS.iter().map(|w| w.0).find(|&k| k == cfg.text("creature_world")).unwrap_or("earth")
    }
    fn shape(cfg: &Settings) -> bool {
        cfg.flag("creature_shape")
    }
    fn grow(cfg: &Settings) -> bool {
        cfg.flag("creature_grow")
    }
    fn muscle(cfg: &Settings) -> bool {
        cfg.flag("creature_muscle")
    }
    fn setup(&self, cfg: &Settings) -> Setup {
        Setup {
            body: self.body.clone(),
            task: cr::task(Self::task_key(cfg)).unwrap(),
            pop: Self::pop(cfg),
            hidden: Self::hidden(cfg),
            world: Self::world(cfg).into(),
            shape: Self::shape(cfg),
            grow: Self::grow(cfg),
            muscle: Self::muscle(cfg),
        }
    }

    // ------------------------------------------------------------ progress
    fn load_progress(&mut self, cfg: &Settings) {
        self.info = if self.body.problems().is_none() {
            load_evolution(&self.dir, &self.setup(cfg)).map(|e| snapshot(&e))
        } else {
            None
        };
        self.new_replay(cfg);
    }

    pub fn running(&self) -> bool {
        self.evolving.as_ref().is_some_and(Evolving::running)
    }

    fn start(&mut self, cfg: &Settings, ctx: &egui::Context) {
        if self.running() {
            return;
        }
        if let Some(p) = self.body.problems() {
            self.status = p.into();
            return;
        }
        let ctx = ctx.clone();
        self.evolving = Some(Evolving::start(self.dir.clone(), self.setup(cfg), move || ctx.request_repaint()));
        self.status = "Evolving on the CPU".into();
        self.note.clear();
    }

    pub fn selftest_evolve(&mut self, cfg: &Settings, ctx: &egui::Context) {
        self.set_mode(Mode::Evolve, cfg);
        self.start(cfg, ctx);
    }

    pub fn stop(&mut self) {
        if let Some(e) = &mut self.evolving {
            e.stop_and_wait();
        }
        self.poll();
        self.evolving = None;
        self.status = "Not evolving".into();
    }

    /// The Stop button: finish this generation and save, without making the app wait.
    fn request_stop(&mut self) {
        if let Some(e) = &self.evolving {
            e.bg.request_stop();
            self.status = "Stopping...".into();
        }
    }

    pub fn poll(&mut self) {
        let Some(e) = &self.evolving else { return };
        let (mut fresh, mut stopped) = (false, false);
        while let Ok(msg) = e.rx.try_recv() {
            match msg {
                Msg::Gen(s, secs) => {
                    self.status =
                        format!("Evolving: {secs:.1} s per generation of {}", rl_core::trainer::commas(s.pop as u64));
                    self.info = Some(s);
                    fresh = true;
                }
                Msg::Stopped(s) => {
                    self.info = Some(s);
                    stopped = true;
                }
                Msg::Error(err) => self.note = err,
            }
        }
        if stopped {
            self.evolving = None;
            self.status = "Not evolving".into();
        }
        if fresh && self.replay.as_ref().is_some_and(|r| r.fits.is_none()) {
            self.replay = None; // random brains were showing: show the first real generation now
        }
    }

    // ------------------------------------------------------------ replay
    pub fn new_replay(&mut self, cfg: &Settings) {
        self.replay = None;
        if self.mode == Mode::Gallery {
            if let Some(e) = self.pick.and_then(|i| self.items.get(i)) {
                let (body, task) = (e.body.clone(), cr::task(&e.task).unwrap());
                let (world, hidden, genome, fit, g) =
                    (e.world.clone(), e.hidden.clone(), e.genome.clone(), e.fitness, e.gen_n);
                let r = Self::make_replay(body, task, &world, &hidden, e.muscle, vec![genome], Some(vec![fit]), g);
                self.replay = Some(r);
            }
            return;
        }
        if self.body.problems().is_some() {
            return;
        }
        let mut s = self.setup(cfg);
        if let Some(b) = self.info.as_ref().and_then(|i| Body::from_json(&i.body).ok()) {
            s.body = b; // the body as evolution has grown it
        }
        let sizes = layer_sizes(&s.body, &s.hidden);
        let width = n_genes(&sizes) + n_shape(&s.body, s.shape) + n_muscle(&s.body, s.muscle);
        let (genomes, fits, g) = match &self.info {
            Some(i) if i.top.first().is_some_and(|g| g.len() == width) => {
                (i.top.clone(), Some(i.top_fit.clone()), i.gen_n)
            }
            _ => {
                let gs = (0..6)
                    .map(|_| {
                        let mut g = random_genome(&sizes, &mut self.rng);
                        g.resize(width, 0.0);
                        g
                    })
                    .collect();
                (gs, None, 0)
            }
        };
        self.replay = Some(Self::make_replay(s.body, s.task, &s.world, &s.hidden, s.muscle, genomes, fits, g));
    }

    #[allow(clippy::too_many_arguments)]
    fn make_replay(
        body: Body,
        task: Task,
        world: &str,
        hidden: &[usize],
        muscle: bool,
        genomes: Vec<Vec<f32>>,
        fits: Option<Vec<f64>>,
        gen_n: u64,
    ) -> Replay {
        let sizes = layer_sizes(&body, hidden);
        let (w, brains) = make_world(&body, &task, &genomes, &sizes, cr::world_gravity(world), muscle);
        let place = WORLDS.iter().find(|x| x.0 == world).map_or("Earth", |x| x.1);
        Replay { world: w, brains, fits, gen_n, pause: 0, body, task, place }
    }

    /// One 60 Hz frame.
    pub fn update(&mut self, cfg: &Settings) {
        self.poll();
        if self.mode == Mode::Build {
            return;
        }
        if self.replay.is_none() {
            self.new_replay(cfg);
        }
        let Some(r) = &mut self.replay else { return };
        if !r.world.finished() {
            r.world.think_and_tick(&r.brains);
        } else {
            r.pause += 1;
            if r.pause > 45 {
                self.new_replay(cfg);
            }
        }
    }

    // ------------------------------------------------------------ editor
    fn b2s(&self, x: f64, y: f64) -> Pos2 {
        pos2(self.area.left() + 150.0 + x as f32 * BUILD_SCALE, self.area.bottom() - 90.0 - y as f32 * BUILD_SCALE)
    }

    fn s2b(&self, p: Pos2) -> [f64; 2] {
        let x = ((p.x - self.area.left() - 150.0) / BUILD_SCALE) as f64;
        let y = ((self.area.bottom() - 90.0 - p.y) / BUILD_SCALE) as f64;
        [(x / SNAP).round_ties_even() * SNAP, ((y / SNAP).round_ties_even() * SNAP).max(0.0)]
    }

    fn joint_at(&self, p: Pos2) -> Option<usize> {
        let mut best = (12.0, None);
        for (i, j) in self.body.joints.iter().enumerate() {
            let d = self.b2s(j[0], j[1]).distance(p);
            if d < best.0 {
                best = (d, Some(i));
            }
        }
        best.1
    }

    fn link_at(&self, p: Pos2) -> Option<(&'static str, usize)> {
        let b = &self.body;
        for (kind, list) in [("muscles", &b.muscles), ("wings", &b.wings), ("bones", &b.bones)] {
            for (i, &[x, y]) in list.iter().enumerate() {
                let (ja, jb) = (b.joints[x], b.joints[y]);
                if seg_dist(p, self.b2s(ja[0], ja[1]), self.b2s(jb[0], jb[1])) < 6.0 {
                    return Some((kind, i));
                }
            }
        }
        None
    }

    fn list(&mut self, kind: &str) -> &mut Vec<[usize; 2]> {
        match kind {
            "muscles" | "muscle" => &mut self.body.muscles,
            "wings" | "wing" => &mut self.body.wings,
            _ => &mut self.body.bones,
        }
    }

    fn editable(&mut self) -> bool {
        if self.running() {
            self.status = "Stop evolving to change the body.".into();
            return false;
        }
        true
    }

    fn changed(&mut self, cfg: &Settings) {
        let _ = self.body.save(&body_path(&self.dir));
        let old = progress_files(&self.dir);
        if !old.is_empty() {
            for f in old {
                let _ = files::remove_file(&f);
            }
            self.note = "The body changed, so evolution starts over.".into();
        }
        self.info = None;
        self.new_replay(cfg);
    }

    fn add_joint(&mut self, p: [f64; 2]) -> Option<usize> {
        if self.body.joints.len() >= MAX_JOINTS {
            self.status = format!("That's the most joints a creature can have ({MAX_JOINTS}).");
            return None;
        }
        if self.body.joints.iter().any(|j| (p[0] - j[0]).hypot(p[1] - j[1]) < 0.1) {
            return None;
        }
        self.body.joints.push(p);
        Some(self.body.joints.len() - 1)
    }

    fn add_link(&mut self, kind: &str, a: usize, b: usize) -> bool {
        if a == b {
            return false;
        }
        if self.body.links().iter().any(|&l| l == [a, b] || l == [b, a]) {
            self.status = "Those joints are already joined.".into();
            return false;
        }
        if self.body.length(a, b) < MIN_LEN {
            self.status = "Too short: pull the joints further apart.".into();
            return false;
        }
        self.list(kind).push([a, b]);
        self.status.clear();
        true
    }

    fn delete_joint(&mut self, i: usize) {
        self.body.joints.remove(i);
        let fix = |ls: &mut Vec<[usize; 2]>| {
            ls.retain(|l| !l.contains(&i));
            for l in ls.iter_mut() {
                l.iter_mut().for_each(|x| *x -= (*x > i) as usize);
            }
        };
        fix(&mut self.body.bones);
        fix(&mut self.body.muscles);
        fix(&mut self.body.wings);
    }

    fn delete_at(&mut self, p: Pos2) -> bool {
        if let Some(j) = self.joint_at(p) {
            self.delete_joint(j);
            return true;
        }
        if let Some((kind, i)) = self.link_at(p) {
            self.list(kind).remove(i);
            return true;
        }
        false
    }

    fn mouse(&mut self, ui: &Ui, cfg: &Settings) {
        let (pos, pressed, right, released, down) = ui.input(|i| {
            (
                i.pointer.interact_pos(),
                i.pointer.primary_pressed(),
                i.pointer.secondary_pressed(),
                i.pointer.primary_released(),
                i.pointer.primary_down(),
            )
        });
        let Some(pos) = pos else { return };
        if (pressed || right) && self.area.contains(pos) && self.editable() {
            if right || self.tool == "delete" {
                if self.delete_at(pos) {
                    self.sel = None;
                    self.changed(cfg);
                }
                return;
            }
            let j = self.joint_at(pos);
            if self.tool == "joint" || self.tool == "move" {
                if j.is_some() {
                    self.drag = j;
                } else if self.tool == "joint" && self.add_joint(self.s2b(pos)).is_some() {
                    self.changed(cfg);
                }
                return;
            }
            let kind = self.tool;
            match (j, self.sel) {
                (None, sel) => {
                    let Some(new) = self.add_joint(self.s2b(pos)) else { return };
                    if let Some(s) = sel
                        && !self.add_link(kind, s, new)
                    {
                        self.delete_joint(new);
                        return;
                    }
                    self.sel = Some(new);
                    self.changed(cfg);
                }
                (Some(j), None) => self.sel = Some(j),
                (Some(j), Some(s)) if s == j => self.sel = None,
                (Some(j), Some(s)) => {
                    if self.add_link(kind, s, j) {
                        self.changed(cfg);
                    }
                    self.sel = Some(j);
                }
            }
        } else if down && let Some(d) = self.drag {
            self.body.joints[d] = self.s2b(pos);
        }
        if released && self.drag.take().is_some() {
            self.changed(cfg);
        }
    }

    fn preset(&mut self, name: &str, cfg: &Settings) {
        if self.editable() {
            self.body = Body::preset(name).unwrap();
            self.sel = None;
            self.changed(cfg);
        }
    }

    // ------------------------------------------------------------ evolve settings
    fn set_mode(&mut self, m: Mode, cfg: &Settings) {
        self.mode = m;
        self.sel = None;
        self.confirm_delete = false;
        if m == Mode::Gallery {
            let picked = self.pick.and_then(|i| self.items.get(i)).map(|e| e.path.clone());
            self.items = gallery(&self.dir);
            self.pick = picked
                .and_then(|p| self.items.iter().position(|e| e.path == p))
                .or((!self.items.is_empty()).then_some(0));
        }
        if m != Mode::Build {
            self.new_replay(cfg);
        }
    }

    /// Switch task, world, body setting or brain size. Each keeps its own progress, except the world: the creatures
    /// come along to the new world (what that world had is kept beside as a .bak file). A running evolution moves over.
    fn change(&mut self, cfg: &mut Settings, key: &str, value: Value, ctx: &egui::Context) {
        let was = self.running();
        self.stop();
        let moved =
            if key == "creature_world" { self.move_world(cfg, value.as_str().unwrap_or("earth")) } else { None };
        cfg.set(key, value);
        self.load_progress(cfg);
        if was {
            self.start(cfg, ctx);
        }
        if let Some(note) = moved {
            self.note = note;
        }
    }

    /// Carry this evolution over to another world, so it keeps going there under the new gravity.
    fn move_world(&self, cfg: &Settings, world: &str) -> Option<String> {
        let from = self.setup(cfg);
        let mut e = load_evolution(&self.dir, &from)?;
        let to = Setup { world: world.into(), ..from };
        let path = to.path(&self.dir);
        if files::exists(&path) {
            let _ = files::rename(&path, &path.with_extension("npz.bak"));
        }
        e.world = world.into();
        let place = WORLDS.iter().find(|w| w.0 == world).map_or(world, |w| w.1);
        Some(match e.save(&path) {
            Ok(()) => format!("Your creatures came along to {place}."),
            Err(err) => format!("Couldn't bring the creatures along: {err}"),
        })
    }

    fn save_best(&mut self, cfg: &Settings) {
        let Some(info) = self.info.as_ref().filter(|i| !i.history.is_empty()) else {
            self.note = "Evolve for at least one generation first.".into();
            return;
        };
        let g = self.dir.join("gallery");
        let _ = files::create_dir_all(&g);
        let (stamp, saved) = timestamp();
        let mut path = g.join(format!("{stamp}.json"));
        let mut i = 1;
        while path.exists() {
            path = g.join(format!("{stamp}-{i}.json"));
            i += 1;
        }
        let s = self.setup(cfg);
        let entry = json!({
            "name": self.body.name, "body": info.best_body, "task": s.task.key, "world": s.world,
            "hidden": s.hidden, "genome": info.best_genome, "muscle": s.muscle, "fitness": info.best_ever, "gen": info.gen_n, "saved": saved,
        });
        self.note = match rl_core::brain::save_json(&path, &entry) {
            Ok(()) => "Saved the best creature so far to the gallery.".into(),
            Err(e) => format!("Couldn't save it: {e}"),
        };
    }

    fn delete_pick(&mut self, cfg: &Settings) {
        let Some(i) = self.pick else { return };
        if !self.confirm_delete {
            self.confirm_delete = true;
            return;
        }
        if let Err(e) = files::remove_file(&self.items[i].path) {
            self.note = format!("Couldn't delete it: {e}");
        }
        self.pick = None;
        self.set_mode(Mode::Gallery, cfg);
    }

    fn reset(&mut self, cfg: &Settings) {
        if !self.confirm_reset {
            self.confirm_reset = true;
            return;
        }
        self.confirm_reset = false;
        self.stop();
        let s = self.setup(cfg);
        let _ = files::remove_file(&s.path(&self.dir));
        self.load_progress(cfg);
    }

    // ------------------------------------------------------------ panel
    pub fn panel(&mut self, ui: &mut Ui, cfg: &mut Settings, t: &Theme) {
        let ctx = ui.ctx().clone();
        let muted = |ui: &mut Ui, s: &str| {
            ui.label(egui::RichText::new(s).color(t.muted));
        };
        ui.label(egui::RichText::new("Creatures").font(font(17.0, "semibold")).color(t.ink));
        ui.add_space(4.0);
        ui.columns(3, |c| {
            for (i, (m, label)) in
                [(Mode::Build, "Build"), (Mode::Evolve, "Evolve"), (Mode::Gallery, "Gallery")].into_iter().enumerate()
            {
                if c[i].add_sized([c[i].available_width(), 32.0], crate::app::btn(t, label, self.mode == m)).clicked() {
                    self.set_mode(m, cfg);
                }
            }
        });
        ui.add_space(8.0);
        match self.mode {
            Mode::Build => self.build_panel(ui, cfg, t),
            Mode::Gallery => {
                muted(ui, "Saved creatures. Click one to replay it.");
                if self.items.is_empty() {
                    muted(ui, "Nothing saved yet. In Evolve, press Save best to gallery to keep a creature you like.");
                }
                let w = ui.available_width();
                let mut show = None;
                for (i, e) in self.items.iter().take(GALLERY_ROWS).enumerate() {
                    let label = format!(
                        "{}: {} on {}, {:.2}",
                        e.name,
                        cr::task(&e.task).map_or("?", |x| x.name),
                        WORLDS.iter().find(|x| x.0 == e.world).map_or("?", |x| x.1),
                        e.fitness
                    );
                    if ui.add_sized([w, 30.0], crate::app::btn(t, label, self.pick == Some(i))).clicked() {
                        show = Some(i);
                    }
                }
                if let Some(i) = show {
                    self.pick = Some(i);
                    self.confirm_delete = false;
                    self.new_replay(cfg);
                }
                if self.items.len() > GALLERY_ROWS {
                    muted(ui, &format!("Showing the newest {GALLERY_ROWS} of {}.", self.items.len()));
                }
                if !self.note.is_empty() {
                    muted(ui, &self.note.clone());
                }
                if self.pick.is_some() {
                    ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                        let label =
                            if self.confirm_delete { "Click again to delete it" } else { "Delete this creature" };
                        if ui.add_sized([w, 32.0], egui::Button::new(label)).clicked() {
                            self.delete_pick(cfg);
                        }
                    });
                }
            }
            Mode::Evolve => self.evolve_panel(ui, cfg, t, &ctx),
        }
    }

    fn build_panel(&mut self, ui: &mut Ui, cfg: &Settings, t: &Theme) {
        let muted = |ui: &mut Ui, s: &str| {
            ui.label(egui::RichText::new(s).color(t.muted));
        };
        muted(ui, "Tools (right-click deletes)");
        for row in TOOLS.chunks(3) {
            ui.columns(3, |c| {
                for (i, &(key, label)) in row.iter().enumerate() {
                    if c[i]
                        .add_sized([c[i].available_width(), 30.0], crate::app::btn(t, label, self.tool == key))
                        .clicked()
                    {
                        self.tool = key;
                        self.sel = None;
                    }
                }
            });
        }
        muted(ui, tool_help(self.tool));
        ui.add_space(6.0);
        muted(ui, "Start from");
        for row in PRESETS.chunks(3) {
            ui.columns(3, |c| {
                for (i, name) in row.iter().enumerate() {
                    if c[i].add_sized([c[i].available_width(), 30.0], egui::Button::new(*name)).clicked() {
                        self.preset(name, cfg);
                    }
                }
            });
        }
        let w = ui.available_width();
        if ui.add_sized([w, 30.0], egui::Button::new("Clear")).clicked() && self.editable() {
            self.body = Body::empty();
            self.sel = None;
            self.changed(cfg);
        }
        ui.add_space(6.0);
        let b = &self.body;
        ui.label(
            egui::RichText::new(format!(
                "{} joints, {} bones, {} wings, {} muscles",
                b.joints.len(),
                b.bones.len(),
                b.wings.len(),
                b.muscles.len()
            ))
            .color(t.ink),
        );
        for m in [&self.status, &self.note] {
            if !m.is_empty() {
                muted(ui, m);
            }
        }
        muted(
            ui,
            "Bones keep their length. Muscles are what the brain controls: it stretches and shortens each one by up to \
             35%. Wings are bones the air pushes on. A creature needs joints touching the ground to push off. Changing \
             the body starts evolution over.",
        );
    }

    fn evolve_panel(&mut self, ui: &mut Ui, cfg: &mut Settings, t: &Theme, ctx: &egui::Context) {
        let muted = |ui: &mut Ui, s: &str| {
            ui.label(egui::RichText::new(s).color(t.muted));
        };
        let w = ui.available_width();
        let running = self.running();
        if ui
            .add_sized([w, 40.0], crate::app::btn(t, if running { "Stop evolving" } else { "Start evolving" }, running))
            .clicked()
        {
            if running { self.request_stop() } else { self.start(cfg, ctx) }
        }
        muted(ui, if self.status.is_empty() { "Not evolving" } else { &self.status });
        ui.add_space(4.0);
        muted(ui, "Task");
        let cur = Self::task_key(cfg);
        for row in TASK_KEYS.chunks(3) {
            let mut clicked = None;
            ui.columns(3, |c| {
                for (i, &key) in row.iter().enumerate() {
                    let name = cr::task(key).unwrap().name;
                    if c[i].add_sized([c[i].available_width(), 30.0], crate::app::btn(t, name, cur == key)).clicked() {
                        clicked = Some(key);
                    }
                }
            });
            if let Some(k) = clicked.filter(|&k| k != cur) {
                self.change(cfg, "creature_task", json!(k), ctx);
            }
        }
        let task = cr::task(Self::task_key(cfg)).unwrap();
        muted(ui, task.goal);
        ui.add_space(4.0);
        let world = Self::world(cfg);
        let wi = WORLDS.iter().position(|x| x.0 == world).unwrap_or(2) as i64;
        let pop = Self::pop(cfg) as i64;
        let hidden = Self::hidden(cfg);
        let bi = BRAINS.iter().position(|b| *b == hidden.as_slice()).unwrap_or(2) as i64;
        let brain_label =
            if hidden.is_empty() { "No hidden layer".into() } else { format!("{} x {}", hidden.len(), hidden[0]) };
        let rows = [
            ("World", format!("{}, {} m/s²", WORLDS[wi as usize].1, WORLDS[wi as usize].2)),
            ("Population", rl_core::trainer::commas(pop as u64)),
            ("Brain", brain_label),
        ];
        for (k, (label, val)) in rows.into_iter().enumerate() {
            let d = plus_minus(ui, t, label, &val);
            if d == 0 {
                continue;
            }
            match k {
                0 => {
                    let i = (wi + d).clamp(0, 3) as usize;
                    if i as i64 != wi {
                        self.change(cfg, "creature_world", json!(WORLDS[i].0), ctx);
                    }
                }
                1 => {
                    let step = if pop < 500 || (pop == 500 && d < 0) { 50 } else { 250 };
                    cfg.set("creature_pop", (pop + d * step).clamp(POP_MIN, POP_MAX)); // used from the next start
                }
                _ => {
                    // a different size needs a new brain, so this task's evolution starts over
                    let i = (bi + d).clamp(0, BRAINS.len() as i64 - 1) as usize;
                    if i as i64 != bi {
                        self.change(cfg, "creature_brain", json!(BRAINS[i]), ctx);
                    }
                }
            }
        }
        let shape = Self::shape(cfg);
        let mut flip = false;
        ui.horizontal(|ui| {
            ui.set_height(30.0);
            ui.label(egui::RichText::new("Body shape").color(t.ink));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                flip = ui
                    .add_sized([82.0, 28.0], crate::app::btn(t, if shape { "Evolves" } else { "Fixed" }, shape))
                    .clicked();
            });
        });
        if flip {
            self.change(cfg, "creature_shape", json!(!shape), ctx);
        }
        let grow = Self::grow(cfg);
        let mut flip = false;
        ui.horizontal(|ui| {
            ui.set_height(30.0);
            ui.label(egui::RichText::new("Bones and muscles").color(t.ink));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                flip = ui
                    .add_sized([82.0, 28.0], crate::app::btn(t, if grow { "Evolve" } else { "Fixed" }, grow))
                    .clicked();
            });
        });
        if flip {
            self.change(cfg, "creature_grow", json!(!grow), ctx);
        }
        let muscle = Self::muscle(cfg);
        let mut flip = false;
        ui.horizontal(|ui| {
            ui.set_height(30.0);
            ui.label(egui::RichText::new("Muscle strength and speed").color(t.ink));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                flip = ui
                    .add_sized([82.0, 28.0], crate::app::btn(t, if muscle { "Evolve" } else { "Fixed" }, muscle))
                    .clicked();
            });
        });
        if flip {
            self.change(cfg, "creature_muscle", json!(!muscle), ctx);
        }
        ui.add_space(6.0);
        let info = self.info.clone();
        let hist = info.as_ref().map_or(&[][..], |i| &i.history[..]);
        let stat = |ui: &mut Ui, label: &str, val: String| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(label).color(t.muted));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(val).color(t.ink))
                });
            });
        };
        stat(ui, "Generations", rl_core::trainer::commas(info.as_ref().map_or(0, |i| i.gen_n)));
        stat(
            ui,
            "Best ever",
            info.as_ref()
                .filter(|_| !hist.is_empty())
                .map_or("-".into(), |i| format!("{:.2} {}", i.best_ever, task.score)),
        );
        stat(ui, "Latest best / average", hist.last().map_or("-".into(), |h| format!("{:.2} / {:.2}", h.0, h.1)));
        if grow && let Some(b) = info.as_ref().and_then(|i| Body::from_json(&i.body).ok()) {
            stat(ui, "Body now", format!("{} bones, {} muscles", b.bones.len() + b.wings.len(), b.muscles.len()));
        }
        let traits = info.as_ref().filter(|_| muscle && !hist.is_empty()).and_then(|i| {
            let b = Body::from_json(&i.best_body).ok()?;
            cr::muscle_traits(&i.best_genome, &layer_sizes(&b, &Self::hidden(cfg)), true)
        });
        if let Some(tr) = traits.filter(|tr| !tr.is_empty()) {
            let avg = |k: usize| tr.iter().map(|x| x[k]).sum::<f64>() / tr.len() as f64;
            stat(ui, "Best's muscles", format!("{:.1}x strength, {:.1}x speed", avg(0), avg(1)));
        }
        let (rect, _) = ui.allocate_exact_size(vec2(w, 70.0), Sense::hover());
        chart(ui.painter(), rect, hist, t);
        if !self.note.is_empty() {
            muted(ui, &self.note.clone());
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            let label = if self.confirm_reset { "Click again to wipe this task's progress" } else { "Reset evolution" };
            if ui.add_sized([w, 32.0], egui::Button::new(label)).clicked() {
                self.reset(cfg);
            }
            if ui.add_sized([w, 32.0], egui::Button::new("Save best to gallery")).clicked() {
                self.save_best(cfg);
            }
        });
    }

    // ------------------------------------------------------------ drawing
    pub fn draw(&mut self, ui: &mut Ui, area: Rect, cfg: &Settings, t: &Theme) {
        self.area = area;
        let p = ui.painter().clone();
        p.rect_filled(area, 0.0, t.world);
        if self.mode == Mode::Build {
            self.mouse(ui, cfg);
            self.draw_build(&p, ui, t);
            return;
        }
        let b = Rect::from_min_size(pos2(area.right() - 140.0, area.top() + 10.0), vec2(130.0, 30.0));
        if self.show_brain
            && let Some(r) = &self.replay
        {
            let layers = brainview::from_brain(&r.brains[0]);
            self.brain_view.inputs = input_names(&r.body);
            self.brain_view.outputs = (1..=r.body.muscles.len()).map(|i| format!("Muscle {i}")).collect();
            let obs = r.world.observe(0);
            self.brain_view.show(ui, area, t, &layers, &obs, None);
        } else {
            self.draw_evolve(&p, t);
        }
        if ui
            .put(b, crate::app::btn(t, if self.show_brain { "Show creature" } else { "Show brain" }, self.show_brain))
            .clicked()
        {
            self.show_brain = !self.show_brain;
        }
    }

    /// strength: each muscle's evolved strength (1 when muscles don't evolve), drawn as its thickness.
    #[allow(clippy::too_many_arguments)]
    fn draw_body(
        &self,
        p: &egui::Painter,
        pts: &[Pos2],
        body: &Body,
        act: Option<&[f64]>,
        strength: Option<&[f64]>,
        ghost: bool,
        t: &Theme,
    ) {
        for (i, &[a, c]) in body.muscles.iter().enumerate() {
            let col = if ghost {
                t.ghost
            } else {
                let k = act.map_or(0.5, |a| 0.5 - 0.5 * a[i]) as f32; // brighter red when contracting
                Color32::from_rgb((235.0 - 40.0 * k) as u8, (150.0 - 110.0 * k) as u8, (150.0 - 110.0 * k) as u8)
            };
            let thick = 4.0 * strength.map_or(1.0, |s| s[i]) as f32;
            p.line_segment([pts[a], pts[c]], Stroke::new(if ghost { 2.0 } else { thick }, col));
        }
        for &[a, c] in &body.bones {
            p.line_segment(
                [pts[a], pts[c]],
                Stroke::new(if ghost { 2.0 } else { 5.0 }, if ghost { t.ghost } else { t.bone }),
            );
        }
        for &[a, c] in &body.wings {
            p.line_segment(
                [pts[a], pts[c]],
                Stroke::new(if ghost { 3.0 } else { 8.0 }, if ghost { t.ghost } else { t.wing }),
            );
        }
        if !ghost {
            for (i, &q) in pts.iter().enumerate() {
                let r = if ghost { 3.0 } else { 6.0 };
                p.circle_filled(q, r, t.joint);
                let edge = if ghost {
                    t.ghost
                } else if Some(i) == self.sel {
                    t.accent
                } else {
                    t.ink
                };
                p.circle_stroke(q, r, Stroke::new(2.0, edge));
            }
        }
    }

    fn draw_build(&self, p: &egui::Painter, ui: &Ui, t: &Theme) {
        let a = self.area;
        let gy0 = self.b2s(0.0, 0.0).y;
        for i in -2..40 {
            let x = self.b2s(i as f64 * 0.5, 0.0).x;
            if a.left() <= x && x <= a.right() {
                p.line_segment([pos2(x, a.top()), pos2(x, gy0)], Stroke::new(1.0, t.grid));
            }
        }
        for i in 0..20 {
            let y = self.b2s(0.0, i as f64 * 0.5).y;
            if y > a.top() {
                p.line_segment([pos2(a.left(), y), pos2(a.right(), y)], Stroke::new(1.0, t.grid));
            }
        }
        p.rect_filled(Rect::from_min_max(pos2(a.left(), gy0), a.max), 0.0, t.ground);
        p.line_segment([pos2(a.left(), gy0), pos2(a.right(), gy0)], Stroke::new(2.0, t.muted));
        let pts: Vec<Pos2> = self.body.joints.iter().map(|j| self.b2s(j[0], j[1])).collect();
        let mouse = ui.input(|i| i.pointer.hover_pos());
        if let (Some(s), true, Some(m)) = (self.sel, matches!(self.tool, "bone" | "muscle" | "wing"), mouse)
            && a.contains(m)
        {
            let q = self.s2b(m);
            p.line_segment([pts[s], self.b2s(q[0], q[1])], Stroke::new(1.0, t.accent));
        }
        self.draw_body(p, &pts, &self.body, None, None, false, t);
        let small = font(14.0, "regular");
        p.text(
            a.min + vec2(16.0, 14.0),
            Align2::LEFT_TOP,
            "Build your creature. Ground is the grey strip; it will be dropped onto it.",
            small.clone(),
            t.muted,
        );
        let (msg, col) = match self.body.problems() {
            Some(pr) => (pr, t.fail),
            None => ("Ready. Switch to Evolve to start.", t.ok),
        };
        p.text(pos2(a.left() + 16.0, a.bottom() - 34.0), Align2::LEFT_TOP, msg, small, col);
    }

    fn draw_evolve(&mut self, p: &egui::Painter, t: &Theme) {
        let a = self.area;
        let small = font(14.0, "regular");
        let Some(r) = &self.replay else {
            let msg = if self.mode == Mode::Evolve {
                self.body.problems().unwrap_or("")
            } else {
                "Pick a saved creature on the right."
            };
            p.text(
                a.min + vec2(16.0, 14.0),
                Align2::LEFT_TOP,
                msg,
                small,
                if self.mode == Mode::Evolve { t.fail } else { t.muted },
            );
            return;
        };
        let (task, w) = (&r.task, &r.world);
        let com = w.com(0);
        self.cam[0] += (com[0] - self.cam[0]) * 0.15;
        self.cam[1] += (com[1] - self.cam[1]) * 0.08;
        let cam = self.cam;
        let s = |x: f64, y: f64| {
            pos2(
                a.left() + a.width() * 0.4 + (x - cam[0]) as f32 * EVOLVE_SCALE,
                a.top() + a.height() * 0.62 - (y - cam[1]) as f32 * EVOLVE_SCALE,
            )
        };
        let x_lo = cam[0] - (a.width() * 0.4 / EVOLVE_SCALE) as f64 - 1.0;
        let x_hi = x_lo + (a.width() / EVOLVE_SCALE) as f64 + 2.0;
        let mut gxs = vec![x_lo];
        gxs.extend(task.xs.iter().copied().filter(|&x| x > x_lo && x < x_hi));
        gxs.push(x_hi);
        let poly: Vec<Pos2> = gxs.iter().map(|&x| s(x, interp(x, &task.xs, &task.ys))).collect();
        let clip = p.with_clip_rect(a);
        if task.water != 0.0 {
            let top = a.top().max(s(0.0, task.water).y);
            clip.rect_filled(Rect::from_min_max(pos2(a.left(), top), a.max), 0.0, t.sea);
        }
        for q in poly.windows(2) {
            // the ground in strips, each a convex shape
            let pts = vec![q[0], q[1], pos2(q[1].x, a.bottom()), pos2(q[0].x, a.bottom())];
            clip.add(egui::Shape::convex_polygon(pts, t.ground, Stroke::NONE));
        }
        clip.line(poly, Stroke::new(2.0, t.muted));
        for m in (x_lo.ceil() as i64)..=(x_hi as i64) {
            let g = s(m as f64, interp(m as f64, &task.xs, &task.ys));
            let big = m % 5 == 0;
            clip.line_segment([g, g + vec2(0.0, if big { 10.0 } else { 5.0 })], Stroke::new(1.0, t.muted));
            if big {
                clip.text(g + vec2(0.0, 12.0), Align2::CENTER_TOP, format!("{m} m"), small.clone(), t.muted);
            }
        }
        let start = s(0.0, 0.0);
        clip.line_segment([start - vec2(0.0, 200.0), start], Stroke::new(1.0, t.accent));
        for i in (0..w.n).rev() {
            let pts: Vec<Pos2> = w.p[i * w.j..(i + 1) * w.j].iter().map(|q| s(q[0], q[1])).collect();
            let (act, strength) = (&w.act[i * w.m..(i + 1) * w.m], &w.strength[i * w.m..(i + 1) * w.m]);
            self.draw_body(&clip, &pts, &r.body, Some(act), Some(strength), i > 0, t);
        }
        let title = match (&r.fits, self.mode) {
            (Some(f), Mode::Gallery) => {
                format!("{}, generation {}: scored {:.2} {}", r.body.name, r.gen_n, f[0], task.score)
            }
            (None, _) => "Random brains (generation 0). Press Start evolving.".into(),
            (Some(f), _) => {
                format!("Generation {}: the top {} creatures. Best scored {:.2} {}", r.gen_n, w.n, f[0], task.score)
            }
        };
        p.text(a.min + vec2(16.0, 14.0), Align2::LEFT_TOP, title, font(17.0, "semibold"), t.ink);
        let (label, now) = match task.key {
            "jump" => ("height", w.best_low[0]),
            "fly" => ("average height", w.sum_low[0] / w.steps.max(1) as f64),
            _ => ("distance", w.com(0)[0] - w.com0[0][0]),
        };
        p.text(
            a.min + vec2(16.0, 42.0),
            Align2::LEFT_TOP,
            format!("{} on {}  {:4.1} / {:.0} s   leader {label} {now:.2} m", task.name, r.place, w.t, task.seconds),
            small,
            t.muted,
        );
    }
}

fn plus_minus(ui: &mut Ui, t: &Theme, label: &str, value: &str) -> i64 {
    let mut d = 0;
    ui.horizontal(|ui| {
        ui.set_height(30.0);
        ui.label(egui::RichText::new(label).color(t.ink));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.add_sized([38.0, 28.0], egui::Button::new("+")).clicked() {
                d = 1;
            }
            if ui.add_sized([38.0, 28.0], egui::Button::new("-")).clicked() {
                d = -1;
            }
            ui.label(egui::RichText::new(value).color(t.ink));
        });
    });
    d
}

fn chart(p: &egui::Painter, rect: Rect, hist: &[(f64, f64)], t: &Theme) {
    p.rect(rect, 0.0, t.world, Stroke::new(1.0, t.line), egui::StrokeKind::Inside);
    let small = font(13.0, "regular");
    if hist.len() < 2 {
        p.text(rect.min + vec2(8.0, 8.0), Align2::LEFT_TOP, "Best (green) and average (grey)", small, t.muted);
        return;
    }
    let h = &hist[hist.len().saturating_sub(400)..];
    let lo = h.iter().fold(0.0f64, |m, x| m.min(x.0).min(x.1));
    let hi = h.iter().fold(0.1f64, |m, x| m.max(x.0).max(x.1));
    for (col, pick) in [(t.ghost, 1), (t.ok, 0)] {
        let pts: Vec<Pos2> = h
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let v = if pick == 0 { x.0 } else { x.1 };
                pos2(
                    rect.left() + 4.0 + i as f32 * (rect.width() - 8.0) / (h.len() - 1) as f32,
                    rect.bottom() - 4.0 - ((v - lo) / (hi - lo)) as f32 * (rect.height() - 8.0),
                )
            })
            .collect();
        p.line(pts, Stroke::new(2.0, col));
    }
    p.text(rect.min + vec2(6.0, 4.0), Align2::LEFT_TOP, format!("{hi:.1}"), small, t.muted);
}
