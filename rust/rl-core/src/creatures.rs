//! Creatures (creatures.py): bodies of joints, bones, muscles and wings, the tasks they try, the spring physics
//! that moves them, and the genetic algorithm that evolves their brains (and, optionally, their bodies).
//!
//! Every creature in a World has the same body and is stepped on its own, so a population is split over
//! threads. The maths follows the numpy version line by line; sums may round in a different order.

use crate::levels::Rng;
use crate::npz::{self, Array, Npz};
use serde_json::{Value, json};
use std::path::Path;

pub const G: f64 = 9.81;
pub const TICK: f64 = 1.0 / 60.0; // the brain decides 60 times a second
pub const SUBSTEPS: usize = 8; // physics steps per brain decision
pub const BONE_K: f64 = 3000.0;
pub const BONE_C: f64 = 30.0;
pub const MUSCLE_K: f64 = 900.0;
pub const MUSCLE_C: f64 = 12.0;
pub const MUSCLE_RANGE: f64 = 0.35; // muscles stretch or shorten by up to 35%
pub const MUSCLE_SPEED: f64 = 12.0; // how quickly a muscle follows the brain (per second)
pub const FRICTION: f64 = 1.0;
pub const AIR_DRAG: f64 = 0.05;
pub const MIN_LEN: f64 = 0.25; // shortest bone or muscle, metres
pub const MAX_JOINTS: usize = 24;
pub const HIDDEN: [usize; 1] = [12];
/// Brain sizes offered in the Evolve panel.
pub const BRAINS: [&[usize]; 9] = [&[], &[8], &[12], &[16], &[24], &[32], &[16, 16], &[24, 24], &[32, 32]];
pub const CLOCK_HZ: f64 = 1.0;
/// key, name, gravity
pub const WORLDS: [(&str, &str, f64); 4] =
    [("moon", "Moon", 1.62), ("mars", "Mars", 3.71), ("earth", "Earth", 9.81), ("heavy", "Heavy", 15.0)];
pub const WING_DRAG: f64 = 3.0; // air push on a wing, per metre of wing, per (m/s)^2
pub const WATER_DRAG: f64 = 30.0; // water push on any link, the same way
pub const BUOYANCY: f64 = 0.95; // under water a joint feels only 5% of gravity
pub const SHAPE_RANGE: f64 = 0.4; // an evolving body can move each joint up to this far, metres
// Evolving muscles: each muscle has a strength gene (stiffer, and a higher most it can pull or push) and a twitch
// gene (follows the brain faster and drags less), each from half to double. Energy runs down two ways: every
// muscle's upkeep, bigger for strong and fast ones, and effort, how close each muscle works to its limit (so a
// weak muscle holding up a heavy body tires fast). A creature out of energy is down to TIRED of its strength.
pub const MUSCLE_MAX: f64 = 300.0; // most force an average evolving muscle can give
pub const ENERGY: f64 = 6.0; // seconds of an average muscle straining flat out
pub const UPKEEP: f64 = 0.3; // energy per second an average muscle costs just by being there
pub const TIRED: f64 = 0.3;

pub fn world_gravity(key: &str) -> f64 {
    WORLDS.iter().find(|w| w.0 == key).map_or(G, |w| w.2)
}

// ---------------------------------------------------------------- bodies
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub joints: Vec<[f64; 2]>,
    pub bones: Vec<[usize; 2]>,
    pub muscles: Vec<[usize; 2]>,
    pub name: String,
    pub wings: Vec<[usize; 2]>, // bones with a surface the air pushes on
}

impl Body {
    pub fn empty() -> Body {
        Body { joints: vec![], bones: vec![], muscles: vec![], name: "Creature".into(), wings: vec![] }
    }

    /// Stiff links first (bones, then wings), muscles last: World relies on this order.
    pub fn links(&self) -> Vec<[usize; 2]> {
        self.bones.iter().chain(&self.wings).chain(&self.muscles).copied().collect()
    }

    pub fn length(&self, a: usize, b: usize) -> f64 {
        let ([x0, y0], [x1, y1]) = (self.joints[a], self.joints[b]);
        (x1 - x0).hypot(y1 - y0)
    }

    /// Why this body can't be evolved yet, or None if it can.
    pub fn problems(&self) -> Option<&'static str> {
        if self.joints.len() < 2 {
            return Some("Add at least two joints.");
        }
        if self.muscles.is_empty() {
            return Some("Add at least one muscle, so the brain has something to move.");
        }
        if self.links().iter().any(|&[a, b]| self.length(a, b) < MIN_LEN) {
            return Some("A bone or muscle is too short. Pull its joints further apart.");
        }
        let mut parent: Vec<usize> = (0..self.joints.len()).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for [a, b] in self.links() {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            parent[ra] = rb;
        }
        let r0 = root(&mut parent, 0);
        if (1..self.joints.len()).any(|i| root(&mut parent, i) != r0) {
            return Some("Every joint needs to be connected to the rest of the body.");
        }
        None
    }

    /// Joints (plus any evolved offsets, J per creature) moved so each body stands just above the ground,
    /// starting at x = 0. One entry per creature (one without offsets).
    pub fn start_positions(&self, offsets: Option<&[Vec<[f64; 2]>]>) -> Vec<Vec<[f64; 2]>> {
        let place = |off: Option<&Vec<[f64; 2]>>| {
            let mut p: Vec<[f64; 2]> = self.joints.clone();
            if let Some(o) = off {
                for (q, d) in p.iter_mut().zip(o) {
                    q[0] += d[0];
                    q[1] += d[1];
                }
            }
            let mx = p.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min);
            let my = p.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min) - 0.02;
            for q in &mut p {
                q[0] -= mx;
                q[1] -= my;
            }
            p
        };
        match offsets {
            Some(o) => o.iter().map(|x| place(Some(x))).collect(),
            None => vec![place(None)],
        }
    }

    pub fn to_json(&self) -> Value {
        let pairs = |l: &[[usize; 2]]| l.iter().map(|p| json!([p[0], p[1]])).collect::<Vec<_>>();
        let mut d = json!({
            "name": self.name,
            "joints": self.joints.iter().map(|j| json!([j[0], j[1]])).collect::<Vec<_>>(),
            "bones": pairs(&self.bones),
            "muscles": pairs(&self.muscles),
        });
        if !self.wings.is_empty() {
            d["wings"] = json!(pairs(&self.wings)); // left out when empty, so bodies saved before wings still match
        }
        d
    }

    pub fn from_json(d: &Value) -> Result<Body, String> {
        let bad = || "not a creature body".to_string();
        let nums = |v: &Value| -> Result<Vec<f64>, String> {
            v.as_array().ok_or_else(bad)?.iter().map(|x| x.as_f64().ok_or_else(bad)).collect()
        };
        let joints = d["joints"]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|j| nums(j).and_then(|v| if v.len() == 2 { Ok([v[0], v[1]]) } else { Err(bad()) }))
            .collect::<Result<Vec<_>, _>>()?;
        let n = joints.len();
        let pairs = |k: &str, need: bool| -> Result<Vec<[usize; 2]>, String> {
            let Some(a) = d[k].as_array() else { return if need { Err(bad()) } else { Ok(vec![]) } };
            a.iter()
                .map(|p| {
                    let v = nums(p)?;
                    match v[..] {
                        [a, b] if a >= 0.0 && b >= 0.0 && (a as usize) < n && (b as usize) < n => {
                            Ok([a as usize, b as usize])
                        }
                        _ => Err(bad()),
                    }
                })
                .collect()
        };
        Ok(Body {
            joints,
            bones: pairs("bones", true)?,
            muscles: pairs("muscles", true)?,
            name: d["name"].as_str().unwrap_or("Creature").to_string(),
            wings: pairs("wings", false)?,
        })
    }

    pub fn load(path: &Path) -> Result<Body, String> {
        let text = crate::files::read_to_string(path).map_err(|e| e.to_string())?;
        Body::from_json(&serde_json::from_str(&text).map_err(|e| e.to_string())?)
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        crate::files::write(path, serde_json::to_string_pretty(&self.to_json()).unwrap_or_default().as_bytes())
    }

    pub fn preset(name: &str) -> Option<Body> {
        let b = |j: Vec<[f64; 2]>, bones: Vec<[usize; 2]>, muscles: Vec<[usize; 2]>, wings: Vec<[usize; 2]>| Body {
            joints: j,
            bones,
            muscles,
            name: name.into(),
            wings,
        };
        Some(match name {
            // torso, hip, two knees, two feet. Muscles swing the thighs and bend the knees.
            "Walker" => b(
                vec![[0.6, 1.6], [0.6, 1.0], [0.35, 0.5], [0.85, 0.5], [0.25, 0.0], [0.95, 0.0]],
                vec![[0, 1], [1, 2], [1, 3], [2, 4], [3, 5]],
                vec![[0, 2], [0, 3], [1, 4], [1, 5]],
                vec![],
            ),
            // a rigid box body on four two-part legs
            "Crawler" => b(
                vec![[0.0, 0.9], [1.6, 0.9], [1.6, 0.6], [0.0, 0.6], [-0.1, 0.3], [-0.3, 0.0], [1.7, 0.3], [1.9, 0.0]],
                vec![[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [3, 4], [4, 5], [2, 6], [6, 7]],
                vec![[0, 4], [3, 5], [1, 6], [2, 7]],
                vec![],
            ),
            // a ladder of five segments; the diagonals are muscles, so it inches along
            "Worm" => {
                let mut j: Vec<[f64; 2]> = (0..5).map(|i| [i as f64 * 0.6, 0.5]).collect();
                j.extend((0..5).map(|i| [i as f64 * 0.6, 0.0]));
                let mut bones: Vec<[usize; 2]> = (0..4).map(|i| [i, i + 1]).collect();
                bones.extend((0..4).map(|i| [5 + i, 6 + i]));
                bones.extend((0..5).map(|i| [i, 5 + i]));
                let mut muscles: Vec<[usize; 2]> = (0..4).map(|i| [i, 6 + i]).collect();
                muscles.extend((0..4).map(|i| [i + 1, 5 + i]));
                b(j, bones, muscles, vec![])
            }
            // a triangle body on one springy leg
            "Hopper" => b(
                vec![[0.0, 1.4], [1.0, 1.4], [0.5, 0.9], [0.5, 0.45], [0.2, 0.0], [0.8, 0.0]],
                vec![[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [3, 5], [4, 5]],
                vec![[0, 3], [1, 3], [0, 4], [1, 5]],
                vec![],
            ),
            // seen from the front: a body with two-part wings. Shoulder muscles flap, tip muscles fold.
            "Bird" => b(
                vec![[1.0, 0.6], [1.0, 0.0], [0.4, 0.75], [-0.2, 0.6], [1.6, 0.75], [2.2, 0.6]],
                vec![[0, 1]],
                vec![[1, 2], [1, 4], [0, 3], [0, 5]],
                vec![[0, 2], [2, 3], [0, 4], [4, 5]],
            ),
            _ => return None,
        })
    }
}

pub const PRESETS: [&str; 5] = ["Walker", "Crawler", "Worm", "Hopper", "Bird"];

// ---------------------------------------------------------------- tasks
#[derive(Clone, Debug)]
pub struct Task {
    pub key: &'static str,
    pub name: &'static str,
    pub seconds: f64,
    pub xs: Vec<f64>, // ground outline: heights ys at positions xs
    pub ys: Vec<f64>,
    pub score: &'static str, // what the fitness number means
    pub goal: &'static str,
    pub water: f64,   // height of the water surface; 0 means no water
    pub start_y: f64, // creatures start this high above the ground
}

pub const TASK_KEYS: [&str; 6] = ["run", "jump", "climb", "obstacles", "fly", "swim"];

fn flat() -> (Vec<f64>, Vec<f64>) {
    (vec![-60.0, 600.0], vec![0.0, 0.0])
}

fn hills() -> (Vec<f64>, Vec<f64>) {
    let (mut xs, mut ys, mut x, mut h) = (vec![-60.0, 2.0], vec![0.0, 0.0], 2.0, 0.0);
    for (slope, run) in
        [(0.15, 6.0), (0.0, 2.0), (0.25, 6.0), (0.0, 2.0), (0.35, 6.0), (0.0, 2.0), (0.45, 8.0), (0.55, 400.0)]
    {
        x += run;
        h += slope * run;
        xs.push(x);
        ys.push(h);
    }
    (xs, ys)
}

fn hurdles() -> (Vec<f64>, Vec<f64>) {
    let (mut xs, mut ys) = (vec![-60.0], vec![0.0]);
    for k in 0..60 {
        let x = 4.0 + 4.0 * k as f64;
        let height = (0.2 + 0.06 * k as f64).min(0.9);
        xs.extend([x - 0.5, x, x + 0.5]);
        ys.extend([0.0, height, 0.0]);
    }
    xs.push(600.0);
    ys.push(0.0);
    (xs, ys)
}

pub fn task(key: &str) -> Option<Task> {
    let t = |key, name, seconds, (xs, ys): (Vec<f64>, Vec<f64>), score, goal| Task {
        key,
        name,
        seconds,
        xs,
        ys,
        score,
        goal,
        water: 0.0,
        start_y: 0.0,
    };
    Some(match key {
        "run" => t("run", "Run", 10.0, flat(), "metres", "Get as far right as possible in 10 seconds."),
        "jump" => t("jump", "Jump", 6.0, flat(), "metres up", "Get every joint as high off the ground as possible."),
        "climb" => t(
            "climb",
            "Climb",
            15.0,
            hills(),
            "metres climbed",
            "Climb the hill: slopes get steeper the higher you go.",
        ),
        "obstacles" => {
            t("obstacles", "Obstacles", 12.0, hurdles(), "metres", "Run right over bumps that keep getting taller.")
        }
        "fly" => t(
            "fly",
            "Fly",
            10.0,
            flat(),
            "metres up on average",
            "Stay as high as you can for all 10 seconds. Moving right while in the air adds a little.",
        ),
        "swim" => Task {
            water: 8.0,
            start_y: 3.0,
            ..t(
                "swim",
                "Swim",
                12.0,
                flat(),
                "metres",
                "Swim right through deep water. Every link pushes on the water.",
            )
        },
        _ => return None,
    })
}

/// np.interp, including its edge cases (outside the outline: the end heights; exactly on a point: that height).
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    if x < xs[0] {
        return ys[0];
    }
    let j = xs.partition_point(|&v| v <= x) - 1; // xs[j] <= x < xs[j + 1]
    if xs[j] == x {
        return ys[j];
    }
    let slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
    slope * (x - xs[j]) + ys[j]
}

// ---------------------------------------------------------------- brains
pub fn layer_sizes(body: &Body, hidden: &[usize]) -> Vec<usize> {
    let mut s = vec![5 * body.joints.len() + body.muscles.len() + 5];
    s.extend_from_slice(hidden);
    s.push(body.muscles.len());
    s
}

/// What each brain input means, in the order World::observe builds them.
pub fn input_names(body: &Body) -> Vec<String> {
    let (j, m) = (body.joints.len(), body.muscles.len());
    let mut out = vec![];
    for i in 1..=j {
        out.extend([format!("Joint {i} across"), format!("Joint {i} height")]); // measured from the middle
    }
    for i in 1..=j {
        out.extend([format!("Joint {i} speed across"), format!("Joint {i} speed up")]);
    }
    out.extend((1..=j).map(|i| format!("Joint {i} on ground")));
    out.extend((1..=m).map(|i| format!("Muscle {i} stretch")));
    out.extend(
        ["Clock (sin)", "Clock (cos)", "Height above ground", "Speed across", "Speed up/down"].map(String::from),
    );
    out
}

pub fn n_genes(sizes: &[usize]) -> usize {
    sizes.windows(2).map(|w| w[0] * w[1] + w[1]).sum()
}

/// Genes on the end of each genome for an evolving body: an (x, y) offset per joint.
pub fn n_shape(body: &Body, shape: bool) -> usize {
    if shape { 2 * body.joints.len() } else { 0 }
}

/// Genes after those for evolving muscles: strength and twitch per muscle.
pub fn n_muscle(body: &Body, muscle: bool) -> usize {
    if muscle { 2 * body.muscles.len() } else { 0 }
}

pub fn random_genome(sizes: &[usize], rng: &mut Rng) -> Vec<f32> {
    let mut g = Vec::with_capacity(n_genes(sizes));
    for w in sizes.windows(2) {
        let s = 1.0 / (w[0] as f64).sqrt();
        g.extend((0..w[0] * w[1]).map(|_| (rng.normal() * s) as f32));
        g.extend((0..w[1]).map(|_| (rng.normal() * 0.3) as f32));
    }
    g
}

/// One creature's brain: per layer a row-major (inputs x outputs) weight matrix and a bias, in float64.
#[derive(Clone, Debug)]
pub struct Brain {
    pub layers: Vec<(Vec<f64>, Vec<f64>)>,
    pub sizes: Vec<usize>,
}

impl Brain {
    pub fn from_genome(genome: &[f32], sizes: &[usize]) -> Brain {
        let mut i = 0;
        let mut layers = vec![];
        for w in sizes.windows(2) {
            let (a, b) = (w[0], w[1]);
            let wt = genome[i..i + a * b].iter().map(|&v| v as f64).collect();
            i += a * b;
            layers.push((wt, genome[i..i + b].iter().map(|&v| v as f64).collect()));
            i += b;
        }
        Brain { layers, sizes: sizes.to_vec() }
    }

    /// Every layer's values for this input (the input first), each through tanh.
    pub fn forward(&self, obs: &[f64]) -> Vec<Vec<f64>> {
        let mut acts = vec![obs.to_vec()];
        for (li, (w, b)) in self.layers.iter().enumerate() {
            let (a, n) = (self.sizes[li], self.sizes[li + 1]);
            let x = acts.last().unwrap();
            let mut y = vec![0.0; n];
            for (i, &xi) in x.iter().enumerate().take(a) {
                let row = &w[i * n..(i + 1) * n];
                for (o, &wv) in y.iter_mut().zip(row) {
                    *o += xi * wv;
                }
            }
            for (o, &bv) in y.iter_mut().zip(b) {
                *o = (*o + bv).tanh();
            }
            acts.push(y);
        }
        acts
    }

    pub fn act(&self, obs: &[f64]) -> Vec<f64> {
        self.forward(obs).pop().unwrap()
    }
}

/// The evolved joint offsets in metres for one genome, or None if the body doesn't evolve.
pub fn offsets(genome: &[f32], sizes: &[usize], muscle: bool) -> Option<Vec<[f64; 2]>> {
    let m = if muscle { 2 * sizes[sizes.len() - 1] } else { 0 };
    let g = &genome[n_genes(sizes)..genome.len() - m];
    (!g.is_empty()).then(|| {
        g.as_chunks::<2>()
            .0
            .iter()
            .map(|c| [SHAPE_RANGE * (c[0] as f64).tanh(), SHAPE_RANGE * (c[1] as f64).tanh()])
            .collect()
    })
}

/// Each muscle's (strength, twitch), each 0.5..2 times the usual, or None if muscles don't evolve.
pub fn muscle_traits(genome: &[f32], sizes: &[usize], muscle: bool) -> Option<Vec<[f64; 2]>> {
    let g = &genome[genome.len() - if muscle { 2 * sizes[sizes.len() - 1] } else { 0 }..];
    muscle.then(|| g.as_chunks::<2>().0.iter().map(|c| c.map(|x| 2f64.powf((x as f64).tanh()))).collect())
}

// ---------------------------------------------------------------- the world
/// n creatures with the same body. Positions and speeds are per creature, per joint.
#[derive(Clone, Debug)]
pub struct World {
    pub n: usize,
    pub j: usize,
    pub m: usize,
    pub nb: usize, // stiff links (bones and wings); muscles follow
    pub ia: Vec<usize>,
    pub ib: Vec<usize>,
    pub task: Task,
    pub gravity: f64,
    pub p0: Vec<[f64; 2]>,
    pub rest0: Vec<f64>, // n x links
    k: Vec<f64>,
    c: Vec<f64>,
    air_k: Vec<f64>,
    water_k: Vec<f64>,
    fluid: bool,
    gslope: Vec<f64>,
    pub strength: Vec<f64>, // n x M, 1 when muscles don't evolve
    twitch: Vec<f64>,       // n x M
    tires: bool,            // muscles evolve, so they use energy
    pub energy: Vec<f64>,   // n, from ENERGY down to 0
    pub p: Vec<[f64; 2]>,   // n x J
    pub v: Vec<[f64; 2]>,
    pub act: Vec<f64>,     // n x M
    pub contact: Vec<f64>, // n x J
    pub t: f64,
    pub steps: u64,
    pub dead: Vec<bool>,
    pub com0: Vec<[f64; 2]>,
    pub best_low: Vec<f64>,
    pub best_rise: Vec<f64>,
    pub sum_low: Vec<f64>,
    pub air_dx: Vec<f64>,
}

impl World {
    /// shapes: evolved joint offsets per creature, or None for n copies of the body as drawn. traits: evolved
    /// (strength, twitch) per muscle per creature, or None for muscles that don't evolve.
    pub fn new(
        body: &Body,
        task: &Task,
        n: usize,
        gravity: f64,
        shapes: Option<&[Vec<[f64; 2]>]>,
        traits: Option<&[Vec<[f64; 2]>]>,
    ) -> World {
        let starts = body.start_positions(shapes);
        let links = body.links();
        let (j, m, nb, s) = (body.joints.len(), body.muscles.len(), body.bones.len() + body.wings.len(), links.len());
        let mut p0 = Vec::with_capacity(n * j);
        let mut rest0 = Vec::with_capacity(n * s);
        for i in 0..n {
            let st = &starts[if starts.len() == 1 { 0 } else { i }];
            p0.extend(st.iter().map(|q| [q[0], q[1] + task.start_y]));
            let base = &p0[i * j..];
            rest0.extend(links.iter().map(|&[a, b]| {
                let (dx, dy) = (base[b][0] - base[a][0], base[b][1] - base[a][1]);
                dx.hypot(dy).max(MIN_LEN / 2.0)
            }));
        }
        let wing: Vec<f64> = (0..s).map(|l| if l >= body.bones.len() && l < nb { 1.0 } else { 0.0 }).collect();
        let mut w = World {
            n,
            j,
            m,
            nb,
            ia: links.iter().map(|l| l[0]).collect(),
            ib: links.iter().map(|l| l[1]).collect(),
            fluid: wing.iter().any(|&x| x != 0.0) || task.water != 0.0,
            air_k: wing.iter().map(|x| WING_DRAG * x).collect(),
            water_k: wing.iter().map(|x| WATER_DRAG * (1.0 + x)).collect(),
            k: (0..s).map(|l| if l < nb { BONE_K } else { MUSCLE_K }).collect(),
            c: (0..s).map(|l| if l < nb { BONE_C } else { MUSCLE_C }).collect(),
            gslope: task.xs.windows(2).zip(task.ys.windows(2)).map(|(x, y)| (y[1] - y[0]) / (x[1] - x[0])).collect(),
            strength: traits.map_or(vec![1.0; n * m], |t| t.iter().flatten().map(|x| x[0]).collect()),
            twitch: traits.map_or(vec![1.0; n * m], |t| t.iter().flatten().map(|x| x[1]).collect()),
            tires: traits.is_some(),
            energy: vec![],
            task: task.clone(),
            gravity,
            p0,
            rest0,
            p: vec![],
            v: vec![],
            act: vec![],
            contact: vec![],
            t: 0.0,
            steps: 0,
            dead: vec![],
            com0: vec![],
            best_low: vec![],
            best_rise: vec![],
            sum_low: vec![],
            air_dx: vec![],
        };
        w.reset();
        w
    }

    pub fn reset(&mut self) {
        let n = self.n;
        self.p = self.p0.clone();
        self.v = vec![[0.0; 2]; n * self.j];
        self.act = vec![0.0; n * self.m];
        self.contact = vec![0.0; n * self.j];
        self.t = 0.0;
        self.steps = 0;
        self.dead = vec![false; n];
        self.com0 = (0..n).map(|i| self.com(i)).collect();
        self.best_low = vec![0.0; n];
        self.best_rise = vec![0.0; n];
        self.sum_low = vec![0.0; n];
        self.air_dx = vec![0.0; n];
        self.energy = vec![ENERGY; n];
    }

    /// Ground height and slope under x (the slope of the segment that ends at x when x is on a corner).
    pub fn ground(&self, x: f64) -> (f64, f64) {
        let xs = &self.task.xs;
        let h = interp(x, xs, &self.task.ys);
        let seg = (xs.partition_point(|&v| v < x) as i64 - 1).clamp(0, xs.len() as i64 - 2) as usize;
        (h, self.gslope[seg])
    }

    pub fn com(&self, i: usize) -> [f64; 2] {
        let pts = &self.p[i * self.j..(i + 1) * self.j];
        let (mut x, mut y) = (0.0, 0.0);
        for q in pts {
            x += q[0];
            y += q[1];
        }
        [x / self.j as f64, y / self.j as f64]
    }

    pub fn observe(&self, i: usize) -> Vec<f64> {
        let (j, m) = (self.j, self.m);
        let com = self.com(i);
        let p = &self.p[i * j..(i + 1) * j];
        let v = &self.v[i * j..(i + 1) * j];
        let mut out = Vec::with_capacity(5 * j + m + 5);
        for q in p {
            out.extend([q[0] - com[0], q[1] - com[1]]);
        }
        let (mut vx, mut vy) = (0.0, 0.0);
        for q in v {
            let (a, b) = (q[0] * 0.2, q[1] * 0.2);
            out.extend([a, b]);
            vx += a;
            vy += b;
        }
        out.extend_from_slice(&self.contact[i * j..(i + 1) * j]);
        let s = self.ia.len();
        for l in self.nb..s {
            let (a, b) = (p[self.ia[l]], p[self.ib[l]]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            out.push(((dx * dx + dy * dy).sqrt() / self.rest0[i * s + l] - 1.0) * 3.0);
        }
        let ph = 2.0 * std::f64::consts::PI * CLOCK_HZ * self.t;
        out.extend([ph.sin(), ph.cos(), com[1] - self.ground(com[0]).0, vx / j as f64, vy / j as f64]);
        out
    }

    /// Advance one brain decision (1/60 s). targets: n x M muscle settings in -1..1.
    pub fn tick(&mut self, targets: &[f64]) {
        let h = TICK / SUBSTEPS as f64;
        let (j, m, nb, s) = (self.j, self.m, self.nb, self.ia.len());
        let mut d = vec![[0.0; 2]; s];
        let mut ln = vec![0.0; s];
        let mut acc = vec![[0.0; 2]; j];
        let mut bad_any = false;
        for i in 0..self.n {
            let p = &mut self.p[i * j..(i + 1) * j];
            let v = &mut self.v[i * j..(i + 1) * j];
            let act = &mut self.act[i * m..(i + 1) * m];
            let tg = &targets[i * m..(i + 1) * m];
            let rest0 = &self.rest0[i * s..(i + 1) * s];
            let (strength, twitch) = (&self.strength[i * m..(i + 1) * m], &self.twitch[i * m..(i + 1) * m]);
            for _ in 0..SUBSTEPS {
                for ((a, &t), &tw) in act.iter_mut().zip(tg).zip(twitch) {
                    *a += (t - *a) * (MUSCLE_SPEED * tw * h).min(1.0);
                }
                // evolving muscles: the most each can pull, less as energy runs out (unlimited otherwise)
                let (mut most, mut effort) = (f64::INFINITY, 0.0);
                if self.tires {
                    most = MUSCLE_MAX * (TIRED + (1.0 - TIRED) * (self.energy[i] / ENERGY).max(0.0));
                    effort = UPKEEP * strength.iter().zip(twitch).map(|(s, t)| s * t).sum::<f64>();
                }
                acc.iter_mut().for_each(|x| *x = [0.0; 2]);
                for l in 0..s {
                    let rest = if l < nb { rest0[l] } else { rest0[l] * (1.0 + MUSCLE_RANGE * act[l - nb]) };
                    let (a, b) = (self.ia[l], self.ib[l]);
                    let dd = [p[b][0] - p[a][0], p[b][1] - p[a][1]];
                    let len = (dd[0] * dd[0] + dd[1] * dd[1]).sqrt() + 1e-9;
                    let u = [dd[0] / len, dd[1] / len];
                    let vrel = (v[b][0] - v[a][0]) * u[0] + (v[b][1] - v[a][1]) * u[1];
                    let (mut f, mut c) = (self.k[l] * (len - rest), self.c[l]);
                    if l >= nb {
                        let cap = most * strength[l - nb];
                        f = (f * strength[l - nb]).clamp(-cap, cap); // strong muscles are stiffer too
                        c /= twitch[l - nb]; // fast muscles drag less against quick moves
                        if self.tires {
                            effort += f.abs() / (MUSCLE_MAX * strength[l - nb]);
                        }
                    }
                    let f = f + c * vrel;
                    let fu = [f * u[0], f * u[1]];
                    acc[a][0] += fu[0];
                    acc[a][1] += fu[1];
                    acc[b][0] -= fu[0];
                    acc[b][1] -= fu[1];
                    d[l] = u;
                    ln[l] = len;
                }
                for (q, a) in v.iter_mut().zip(&acc) {
                    q[0] += h * a[0];
                    q[1] += h * a[1];
                }
                self.energy[i] -= h * effort / m as f64;
                if self.fluid {
                    // air or water pushes back on each link moving sideways (a flat plate: force ~ speed^2), half
                    // on each end joint; written so the push can slow a link to a stop but never reverse it
                    acc.iter_mut().for_each(|x| *x = [0.0; 2]);
                    for l in 0..s {
                        let (a, b, u) = (self.ia[l], self.ib[l], d[l]);
                        let nrm = [-u[1], u[0]];
                        let vm = [0.5 * (v[a][0] + v[b][0]), 0.5 * (v[a][1] + v[b][1])];
                        let vn = vm[0] * nrm[0] + vm[1] * nrm[1];
                        let wet = self.task.water != 0.0 && 0.5 * (p[a][1] + p[b][1]) < self.task.water;
                        let k = if wet { self.water_k[l] } else { self.air_k[l] };
                        let c = 0.5 * k * ln[l] * h * vn.abs();
                        let dv = -vn * c / (1.0 + c);
                        for e in [a, b] {
                            acc[e][0] += dv * nrm[0];
                            acc[e][1] += dv * nrm[1];
                        }
                    }
                    for (q, a) in v.iter_mut().zip(&acc) {
                        q[0] += a[0];
                        q[1] += a[1];
                    }
                }
                for (q, pp) in v.iter_mut().zip(p.iter()) {
                    let wet = self.task.water != 0.0 && pp[1] < self.task.water;
                    q[1] -= if wet { (1.0 - BUOYANCY) * self.gravity } else { self.gravity } * h;
                    q[0] *= 1.0 - AIR_DRAG * h;
                    q[1] *= 1.0 - AIR_DRAG * h;
                }
                for (pp, q) in p.iter_mut().zip(v.iter_mut()) {
                    pp[0] += h * q[0];
                    pp[1] += h * q[1];
                    // ground
                    let (gh, sl) = ground_at(&self.task, &self.gslope, pp[0]);
                    let touch = pp[1] < gh;
                    let nl = 1.0 / (1.0 + sl * sl).sqrt();
                    let (nx, ny) = (-sl * nl, nl);
                    let vn = q[0] * nx + q[1] * ny;
                    let push = if touch && vn < 0.0 { vn } else { 0.0 };
                    q[0] -= push * nx;
                    q[1] -= push * ny;
                    let (tx, ty) = (nl, sl * nl);
                    let vt = q[0] * tx + q[1] * ty;
                    let vt_new = np_sign(vt) * (vt.abs() + FRICTION * push).max(0.0);
                    let dv = if touch { vt - vt_new } else { 0.0 };
                    q[0] -= dv * tx;
                    q[1] -= dv * ty;
                    if touch {
                        pp[1] = gh;
                    }
                }
            }
            for (c, pp) in self.contact[i * j..(i + 1) * j].iter_mut().zip(p.iter()) {
                *c = if pp[1] <= ground_at(&self.task, &self.gslope, pp[0]).0 + 0.01 { 1.0 } else { 0.0 };
            }
            let bad = p.iter().any(|q| !q[0].is_finite() || !q[1].is_finite() || q[0].abs() > 1e4 || q[1].abs() > 1e4);
            if bad {
                self.dead[i] = true;
                p.copy_from_slice(&self.p0[i * j..(i + 1) * j]);
                v.iter_mut().for_each(|q| *q = [0.0; 2]);
                act.iter_mut().for_each(|a| *a = 0.0);
                bad_any = true;
            }
        }
        self.t += TICK;
        self.steps += 1;
        if bad_any {
            for i in (0..self.n).filter(|&i| self.dead[i]) {
                self.v[i * j..(i + 1) * j].iter_mut().for_each(|q| *q = [0.0; 2]);
            }
        }
        self.track();
    }

    fn track(&mut self) {
        let j = self.j;
        for i in 0..self.n {
            let p = &self.p[i * j..(i + 1) * j];
            let low = p.iter().map(|q| q[1] - self.ground(q[0]).0).fold(f64::INFINITY, f64::min);
            self.best_low[i] = self.best_low[i].max(low);
            self.best_rise[i] = self.best_rise[i].max(self.com(i)[1] - self.com0[i][1]);
            self.sum_low[i] += low;
            if low > 0.2 {
                let vx: f64 = self.v[i * j..(i + 1) * j].iter().map(|q| q[0]).sum();
                self.air_dx[i] += vx / j as f64 * TICK;
            }
        }
    }

    pub fn fitness(&self, i: usize) -> f64 {
        if self.dead[i] {
            return -1.0;
        }
        let com = self.com(i);
        let dx = com[0] - self.com0[i][0];
        match self.task.key {
            "jump" => self.best_low[i] + 0.25 * self.best_rise[i],
            "climb" => self.ground(com[0]).0 + 0.1 * dx,
            "fly" => self.sum_low[i] / self.steps.max(1) as f64 + 0.1 * self.air_dx[i],
            _ => dx,
        }
    }

    /// One tick with each creature's brain choosing its muscles.
    pub fn think_and_tick(&mut self, brains: &[Brain]) {
        let targets: Vec<f64> = (0..self.n).flat_map(|i| brains[i].act(&self.observe(i))).collect();
        self.tick(&targets);
    }

    pub fn ticks(&self) -> usize {
        (self.task.seconds / TICK).round_ties_even() as usize
    }

    pub fn finished(&self) -> bool {
        self.steps as usize >= self.ticks()
    }
}

fn ground_at(task: &Task, gslope: &[f64], x: f64) -> (f64, f64) {
    let xs = &task.xs;
    let seg = (xs.partition_point(|&v| v < x) as i64 - 1).clamp(0, xs.len() as i64 - 2) as usize;
    (interp(x, xs, &task.ys), gslope[seg])
}

fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x // 0 (keeping its sign) or NaN, like np.sign
    }
}

/// A World for these genomes (brain genes, then any body genes) and the brains to drive it.
pub fn make_world(
    body: &Body,
    task: &Task,
    genomes: &[Vec<f32>],
    sizes: &[usize],
    gravity: f64,
    muscle: bool,
) -> (World, Vec<Brain>) {
    let shapes: Option<Vec<_>> = genomes.iter().map(|g| offsets(g, sizes, muscle)).collect();
    let traits: Option<Vec<_>> = genomes.iter().map(|g| muscle_traits(g, sizes, muscle)).collect();
    let w = World::new(body, task, genomes.len(), gravity, shapes.as_deref(), traits.as_deref());
    (w, genomes.iter().map(|g| Brain::from_genome(g, sizes)).collect())
}

/// Run every genome's creature through the task, split over threads; fitness per creature.
pub fn evaluate(
    body: &Body,
    task: &Task,
    genomes: &[Vec<f32>],
    sizes: &[usize],
    gravity: f64,
    muscle: bool,
) -> Vec<f64> {
    let run = |gs: &[Vec<f32>]| {
        let (mut w, brains) = make_world(body, task, gs, sizes, gravity, muscle);
        while !w.finished() {
            w.think_and_tick(&brains);
        }
        (0..w.n).map(|i| w.fitness(i)).collect::<Vec<_>>()
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(genomes.len().max(1));
    let chunk = genomes.len().div_ceil(threads).max(1);
    let run = &run;
    let jobs: Vec<Box<dyn FnOnce() -> Vec<f64> + Send>> =
        genomes.chunks(chunk).map(|c| Box::new(move || run(c)) as Box<dyn FnOnce() -> Vec<f64> + Send>).collect();
    crate::run_all(jobs).into_iter().flatten().collect()
}

// ---------------------------------------------------------------- growing bodies
pub const MAX_MUSCLES: usize = 24;
pub const MAX_LINK: f64 = 2.5; // longest bone or muscle a body may grow, metres
pub const MAX_JOINT_LINKS: usize = 6; // links meeting at one joint, so no joint gets too stiff for the physics step
pub const TRIAL_GENS: u64 = 8; // generations a changed body gets to prove itself against the current one
/// The muscle placer: weights over placer_features, fitted by examples/train_placer.rs.
pub const PLACER: [f64; 8] = [-1.836, 1.737, -0.092, 0.058, -1.029, -0.136, 0.028, 0.241];

/// A changed body, and for each of its joints and muscles the one it came from (None if new).
#[derive(Clone, Debug)]
pub struct Grown {
    pub body: Body,
    pub joints: Vec<Option<usize>>,
    pub muscles: Vec<Option<usize>>,
}

impl Body {
    /// Joints tied to j by a bone or wing.
    fn neighbours(&self, j: usize) -> Vec<usize> {
        let stiff = self.bones.iter().chain(&self.wings);
        stiff
            .filter_map(|&[a, b]| {
                if a == j {
                    Some(b)
                } else if b == j {
                    Some(a)
                } else {
                    None
                }
            })
            .collect()
    }

    fn linked(&self, a: usize, b: usize) -> bool {
        self.links().iter().any(|&l| l == [a, b] || l == [b, a])
    }

    /// Where a new muscle could bend something: both ends tied by bones to one shared joint (a hinge), not
    /// linked already, and a sensible length.
    pub fn muscle_spots(&self) -> Vec<[usize; 2]> {
        let mut out = vec![];
        for h in 0..self.joints.len() {
            let nb = self.neighbours(h);
            for (i, &u) in nb.iter().enumerate() {
                for &v in &nb[i + 1..] {
                    let s = [u.min(v), u.max(v)];
                    let len = self.length(u, v);
                    if u != v && !self.linked(u, v) && (MIN_LEN..=MAX_LINK).contains(&len) && !out.contains(&s) {
                        out.push(s);
                    }
                }
            }
        }
        out
    }

    /// Valid to evolve and inside the limits that keep the physics stable.
    pub fn fits(&self) -> bool {
        let links = self.links();
        let n = self.joints.len();
        self.problems().is_none()
            && n <= MAX_JOINTS
            && self.muscles.len() <= MAX_MUSCLES
            && links.iter().all(|&[a, b]| a != b && self.length(a, b) <= MAX_LINK)
            && (0..n).all(|j| links.iter().filter(|l| l.contains(&j)).count() <= MAX_JOINT_LINKS)
            && (0..n).all(|a| (a + 1..n).all(|b| self.length(a, b) >= 0.1))
    }

    /// One random change to the skeleton: a new limb with a muscle to swing it, a new muscle, one muscle or
    /// limb taken away, or a bone made longer or shorter. None if no change it tried stayed valid.
    pub fn grow(&self, rng: &mut Rng) -> Option<Grown> {
        for _ in 0..20 {
            let mut b = self.clone();
            let (n, m) = (b.joints.len(), b.muscles.len());
            let mut joints: Vec<Option<usize>> = (0..n).map(Some).collect();
            let mut muscles: Vec<Option<usize>> = (0..m).map(Some).collect();
            match rng.integers(0, 5) {
                0 => {
                    let a = rng.integers(0, n as i64) as usize;
                    let (ang, len) = (rng.uniform(0.0, std::f64::consts::TAU), rng.uniform(0.4, 0.9));
                    b.joints.push([b.joints[a][0] + len * ang.cos(), b.joints[a][1] + len * ang.sin()]);
                    b.bones.push([a, n]);
                    joints.push(None);
                    let spots: Vec<_> = b.muscle_spots().into_iter().filter(|s| s.contains(&n)).collect();
                    let Some(s) = pick_spot(&b, &spots, rng) else { continue };
                    b.muscles.push(s);
                    muscles.push(None);
                }
                1 => {
                    let Some(s) = pick_spot(&b, &b.muscle_spots(), rng) else { continue };
                    b.muscles.push(s);
                    muscles.push(None);
                }
                2 => {
                    let i = rng.integers(0, m as i64) as usize;
                    b.muscles.remove(i);
                    muscles.remove(i);
                }
                3 => {
                    let leaves: Vec<usize> = (0..n).filter(|&j| self.neighbours(j).len() == 1).collect();
                    if leaves.is_empty() {
                        continue;
                    }
                    let l = rng.choose(&leaves);
                    let keep = |p: &[usize; 2]| !p.contains(&l);
                    let shift = |p: [usize; 2]| p.map(|x| x - (x > l) as usize);
                    muscles = (0..m).filter(|&i| keep(&b.muscles[i])).map(Some).collect();
                    for list in [&mut b.bones, &mut b.wings, &mut b.muscles] {
                        *list = list.iter().filter(|p| keep(p)).map(|&p| shift(p)).collect();
                    }
                    b.joints.remove(l);
                    joints.remove(l);
                }
                _ => {
                    let stiff: Vec<[usize; 2]> = b.bones.iter().chain(&b.wings).copied().collect();
                    if stiff.is_empty() {
                        continue;
                    }
                    let [a, c] = rng.choose(&stiff);
                    let k = rng.uniform(0.75, 1.33);
                    let (pa, pc) = (b.joints[a], b.joints[c]);
                    b.joints[c] = [pa[0] + (pc[0] - pa[0]) * k, pa[1] + (pc[1] - pa[1]) * k];
                }
            }
            if b.fits() {
                return Some(Grown { body: b, joints, muscles });
            }
        }
        None
    }
}

/// What the muscle placer looks at for a muscle between joints u and v: a constant, its length, how upright
/// it is, how high it sits and how low its lower end is (0 at the body's bottom, 1 at its top), how bent the
/// hinge it crosses is, whether it reaches a limb's tip, and how many hinges it crosses.
pub fn placer_features(b: &Body, [u, v]: [usize; 2]) -> [f64; 8] {
    let (pu, pv) = (b.joints[u], b.joints[v]);
    let len = b.length(u, v).max(1e-9);
    let ys = b.joints.iter().map(|j| j[1]);
    let lo = ys.clone().fold(f64::INFINITY, f64::min);
    let span = (ys.fold(f64::NEG_INFINITY, f64::max) - lo).max(0.1);
    let (nu, nv) = (b.neighbours(u), b.neighbours(v));
    let hinges: Vec<usize> = nu.iter().copied().filter(|h| nv.contains(h)).collect();
    let bend = hinges.first().map_or(0.0, |&h| {
        let ph = b.joints[h];
        let (a, c) = ([pu[0] - ph[0], pu[1] - ph[1]], [pv[0] - ph[0], pv[1] - ph[1]]);
        (a[0] * c[1] - a[1] * c[0]).abs() / (a[0].hypot(a[1]) * c[0].hypot(c[1])).max(1e-9)
    });
    [
        1.0,
        len,
        (pv[1] - pu[1]).abs() / len,
        (0.5 * (pu[1] + pv[1]) - lo) / span,
        (pu[1].min(pv[1]) - lo) / span,
        bend,
        (nu.len() == 1 || nv.len() == 1) as u8 as f64,
        hinges.len() as f64,
    ]
}

/// One of these muscle spots, more likely the higher the placer scores it.
pub fn pick_spot(b: &Body, spots: &[[usize; 2]], rng: &mut Rng) -> Option<[usize; 2]> {
    let score = |s| placer_features(b, s).iter().zip(PLACER).map(|(f, w)| f * w).sum::<f64>();
    let w: Vec<f64> = spots.iter().map(|&s| score(s).clamp(-20.0, 20.0).exp()).collect();
    let mut r = rng.random() * w.iter().sum::<f64>();
    for (&s, &wi) in spots.iter().zip(&w) {
        r -= wi;
        if r <= 0.0 {
            return Some(s);
        }
    }
    spots.last().copied()
}

/// A genome for the grown body from one for the body it grew from: inputs and muscles that carried over keep
/// their weights, new inputs start ignored and new muscles start with random weights (in tests this found
/// more than starting them still). Body and muscle genes carry over too; new ones start at the usual.
pub fn regrow_genome(
    g: &[f32],
    from: &Body,
    grown: &Grown,
    hidden: &[usize],
    (shape, muscle): (bool, bool),
    rng: &mut Rng,
) -> Vec<f32> {
    let (old, new) = (layer_sizes(from, hidden), layer_sizes(&grown.body, hidden));
    let (j0, m0, j) = (from.joints.len(), from.muscles.len(), grown.body.joints.len());
    // inputs in World::observe order: (x, y) per joint, (vx, vy) per joint, contact per joint, muscles, 5 more
    let mut inputs: Vec<Option<usize>> = vec![];
    for block in 0..2 {
        for k in 0..2 * j {
            inputs.push(grown.joints[k / 2].map(|o| block * 2 * j0 + 2 * o + k % 2));
        }
    }
    inputs.extend(grown.joints.iter().map(|o| o.map(|o| 4 * j0 + o)));
    inputs.extend(grown.muscles.iter().map(|o| o.map(|o| 5 * j0 + o)));
    inputs.extend((0..5).map(|i| Some(5 * j0 + m0 + i)));
    let last = new.len() - 2;
    let width = n_genes(&new) + n_shape(&grown.body, shape) + n_muscle(&grown.body, muscle);
    let mut out = Vec::with_capacity(width);
    let mut at = 0;
    for li in 0..=last {
        let ((a0, b0), (a, b)) = ((old[li], old[li + 1]), (new[li], new[li + 1]));
        let rows: Vec<Option<usize>> = if li == 0 { inputs.clone() } else { (0..a).map(Some).collect() };
        let cols: Vec<Option<usize>> = if li == last { grown.muscles.clone() } else { (0..b).map(Some).collect() };
        let s = 1.0 / (a as f64).sqrt();
        for r in &rows {
            for c in &cols {
                out.push(match (r, c) {
                    (_, None) => (rng.normal() * s) as f32,
                    (None, _) => 0.0,
                    (Some(r), Some(c)) => g[at + r * b0 + c],
                });
            }
        }
        out.extend(cols.iter().map(|c| c.map_or((rng.normal() * 0.3) as f32, |c| g[at + a0 * b0 + c])));
        at += a0 * b0 + b0;
    }
    if shape {
        for o in &grown.joints {
            out.extend(o.map_or([0.0; 2], |o| [g[at + 2 * o], g[at + 2 * o + 1]]));
        }
    }
    if muscle {
        let at = at + n_shape(from, shape);
        for o in &grown.muscles {
            out.extend(o.map_or([0.0; 2], |o| [g[at + 2 * o], g[at + 2 * o + 1]]));
        }
    }
    debug_assert_eq!(out.len(), width);
    out
}

// ---------------------------------------------------------------- evolution
pub const TOP: usize = 10; // how many of each generation are kept for watching

/// One population evolving one body at one task.
pub struct Evolution {
    pub body: Body,       // as it is now: with grow on, it changes as evolution goes
    pub start_body: Body, // as drawn
    pub best_body: Body,  // the body best_genome belongs to
    pub task: Task,
    pub hidden: Vec<usize>,
    pub world: String,
    pub shape: bool,
    pub grow: bool,   // bones and muscles can be added, taken away or resized
    pub muscle: bool, // each muscle evolves its strength and twitch
    pub sizes: Vec<usize>,
    pub genomes: Vec<Vec<f32>>,
    pub generation: u64,
    pub history: Vec<(f64, f64)>, // (best, mean) per generation
    pub best_fit: f64,
    pub best_genome: Vec<f32>,
    pub top: Vec<Vec<f32>>,
    pub top_fit: Vec<f64>,
    pub mut_rate: f64,
    pub sigma: f64,
    rng: Rng,
    trial: Option<Trial>,
}

/// Part of the population trying a changed body for TRIAL_GENS generations.
struct Trial {
    grown: Grown,
    sizes: Vec<usize>,
    genomes: Vec<Vec<f32>>,
    gens: u64,
}

fn ranked(fit: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..fit.len()).collect();
    order.sort_by(|&a, &b| fit[b].total_cmp(&fit[a]));
    order
}

pub struct GenInfo {
    pub generation: u64,
    pub best: f64,
    pub mean: f64,
    pub best_ever: f64,
}

impl Evolution {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        body: Body,
        task: Task,
        pop: usize,
        hidden: &[usize],
        seed: u64,
        world: &str,
        shape: bool,
        (grow, muscle): (bool, bool),
    ) -> Evolution {
        let sizes = layer_sizes(&body, hidden);
        let mut rng = Rng::new(seed);
        let extra = n_shape(&body, shape) + n_muscle(&body, muscle);
        let genomes: Vec<Vec<f32>> = (0..pop.max(1))
            .map(|_| {
                let mut g = random_genome(&sizes, &mut rng);
                g.resize(g.len() + extra, 0.0);
                g
            })
            .collect();
        Evolution {
            best_genome: genomes[0].clone(),
            top: genomes.iter().take(TOP).cloned().collect(),
            top_fit: vec![0.0; genomes.len().min(TOP)],
            start_body: body.clone(),
            best_body: body.clone(),
            body,
            task,
            hidden: hidden.to_vec(),
            world: world.into(),
            shape,
            grow,
            muscle,
            sizes,
            genomes,
            generation: 0,
            history: vec![],
            best_fit: f64::NEG_INFINITY,
            mut_rate: 0.1,
            sigma: 0.25,
            rng,
            trial: None,
        }
    }

    pub fn pop(&self) -> usize {
        self.genomes.len() + self.trial.as_ref().map_or(0, |t| t.genomes.len())
    }

    pub fn resize(&mut self, pop: usize) {
        self.end_trial(); // its creatures are bred back into the old body first
        let n = self.pop();
        if pop < n {
            self.genomes.truncate(pop.max(1));
        } else if pop > n {
            for _ in n..pop {
                let mut g = self.genomes[self.rng.integers(0, n as i64) as usize].clone();
                self.mutate(&mut g);
                self.genomes.push(g);
            }
        }
    }

    fn mutate(&mut self, g: &mut [f32]) {
        for x in g.iter_mut() {
            let hit = self.rng.random() < self.mut_rate;
            let step = (self.rng.normal() * self.sigma) as f32;
            if hit {
                *x += step;
            }
        }
    }

    pub fn step(&mut self) -> GenInfo {
        let gravity = world_gravity(&self.world);
        if self.grow && self.trial.is_none() && self.genomes.len() >= 6 {
            self.start_trial();
        }
        let fit = evaluate(&self.body, &self.task, &self.genomes, &self.sizes, gravity, self.muscle);
        let order = ranked(&fit);
        let (mut best, mut total, mut count) = (fit[order[0]], fit.iter().sum::<f64>(), fit.len());
        self.top = order.iter().take(TOP).map(|&i| self.genomes[i].clone()).collect();
        self.top_fit = order.iter().take(TOP).map(|&i| fit[i]).collect();
        if best > self.best_fit {
            self.best_fit = best;
            self.best_genome = self.genomes[order[0]].clone();
            self.best_body = self.body.clone();
        }
        let genomes = std::mem::take(&mut self.genomes);
        let mut next = self.breed(&genomes, &order, genomes.len());
        if let Some(mut t) = self.trial.take() {
            let tf = evaluate(&t.grown.body, &self.task, &t.genomes, &t.sizes, gravity, self.muscle);
            let to = ranked(&tf);
            (best, total, count) = (best.max(tf[to[0]]), total + tf.iter().sum::<f64>(), count + tf.len());
            if tf[to[0]] > self.best_fit {
                self.best_fit = tf[to[0]];
                self.best_genome = t.genomes[to[0]].clone();
                self.best_body = t.grown.body.clone();
            }
            t.gens += 1;
            let bred = self.breed(&t.genomes, &to, t.genomes.len());
            if t.gens < TRIAL_GENS {
                t.genomes = bred;
                self.trial = Some(t);
            } else if tf[to[0]] > fit[order[0]] {
                // the changed body beat the current one: everyone moves over to it
                self.top = to.iter().take(TOP).map(|&i| t.genomes[i].clone()).collect();
                self.top_fit = to.iter().take(TOP).map(|&i| tf[i]).collect();
                let old = std::mem::replace(&mut self.body, t.grown.body.clone());
                let moved: Vec<Vec<f32>> = next
                    .iter()
                    .map(|g| regrow_genome(g, &old, &t.grown, &self.hidden, (self.shape, self.muscle), &mut self.rng))
                    .collect();
                next = bred.into_iter().chain(moved).collect();
                self.sizes = t.sizes;
            } else {
                next = self.breed(&genomes, &order, genomes.len() + t.genomes.len());
            }
        }
        self.genomes = next;
        self.history.push((best, total / count as f64));
        self.generation += 1;
        GenInfo { generation: self.generation, best, mean: total / count as f64, best_ever: self.best_fit }
    }

    /// A third of the population (from the current body's creatures) tries one random change to the body.
    fn start_trial(&mut self) {
        let Some(grown) = self.body.grow(&mut self.rng) else { return };
        let n = self.genomes.len() / 3;
        let taken: Vec<Vec<f32>> = self.genomes.split_off(self.genomes.len() - n);
        let genomes = taken
            .iter()
            .map(|g| regrow_genome(g, &self.body, &grown, &self.hidden, (self.shape, self.muscle), &mut self.rng))
            .collect();
        self.trial = Some(Trial { sizes: layer_sizes(&grown.body, &self.hidden), grown, genomes, gens: 0 });
    }

    /// Give a trial's places back to the current body, as mutated copies of its creatures.
    fn end_trial(&mut self) {
        if let Some(t) = self.trial.take() {
            for _ in 0..t.genomes.len() {
                let mut g = self.genomes[self.rng.integers(0, self.genomes.len() as i64) as usize].clone();
                self.mutate(&mut g);
                self.genomes.push(g);
            }
        }
    }

    /// n children of these genomes, ranked best first by order.
    fn breed(&mut self, genomes: &[Vec<f32>], order: &[usize], n: usize) -> Vec<Vec<f32>> {
        let k = order.len();
        let n_elite = (n / 20).max(1).min(k);
        let pool = &order[..(k / 2).max(2).min(k)];
        let mut out: Vec<Vec<f32>> = order[..n_elite.min(n)].iter().map(|&i| genomes[i].clone()).collect();
        // tournament of 3 from the better half: the lowest rank wins
        let pick = |rng: &mut Rng| {
            let r = (0..3).map(|_| rng.integers(0, pool.len() as i64) as usize).min().unwrap();
            pool[r]
        };
        for _ in out.len()..n {
            let (a, b) = (pick(&mut self.rng), pick(&mut self.rng));
            let cross = self.rng.random() < 0.5;
            let mut child = genomes[a].clone();
            for (c, &gb) in child.iter_mut().zip(&genomes[b]) {
                if self.rng.random() < 0.5 && cross {
                    *c = gb;
                }
            }
            self.mutate(&mut child);
            out.push(child);
        }
        out
    }

    // ---------------------------------------------------------------- saving (the same file as Python)
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mat = |rows: &[Vec<f32>]| {
            Array::F32(vec![rows.len(), rows.first().map_or(0, Vec::len)], rows.iter().flatten().copied().collect())
        };
        let mut d = Npz::new();
        d.insert("genomes".into(), mat(&self.genomes));
        d.insert("gen".into(), Array::I64(vec![], vec![self.generation as i64]));
        d.insert(
            "history".into(),
            Array::F32(
                vec![self.history.len(), 2],
                self.history.iter().flat_map(|&(a, b)| [a as f32, b as f32]).collect(),
            ),
        );
        d.insert("best_fit".into(), Array::F32(vec![], vec![self.best_fit as f32]));
        d.insert("best_genome".into(), Array::F32(vec![self.best_genome.len()], self.best_genome.clone()));
        d.insert("top".into(), mat(&self.top));
        d.insert(
            "top_fit".into(),
            Array::F32(vec![self.top_fit.len()], self.top_fit.iter().map(|&f| f as f32).collect()),
        );
        d.insert("sizes".into(), Array::I64(vec![self.sizes.len()], self.sizes.iter().map(|&s| s as i64).collect()));
        d.insert("task".into(), Array::Str(self.task.key.into()));
        d.insert("world".into(), Array::Str(self.world.clone()));
        d.insert("shape".into(), Array::I64(vec![], vec![self.shape as i64]));
        d.insert("body".into(), Array::Str(self.start_body.to_json().to_string()));
        if self.grow {
            // only in grow saves (their own file), so saves from before growing read the same
            d.insert("grow".into(), Array::I64(vec![], vec![1]));
            d.insert("grown_body".into(), Array::Str(self.body.to_json().to_string()));
            d.insert("best_body".into(), Array::Str(self.best_body.to_json().to_string()));
        }
        if self.muscle {
            d.insert("muscle".into(), Array::I64(vec![], vec![1])); // likewise only in muscle saves
        }
        npz::write(path, &d)
    }

    /// Carry on from a save, if it is for this body, task, world, body settings and brain size.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        path: &Path,
        body: Body,
        task: Task,
        pop: usize,
        hidden: &[usize],
        world: &str,
        shape: bool,
        (grow, muscle): (bool, bool),
    ) -> Result<Evolution, String> {
        let d = npz::read(path).map_err(|e| e.to_string())?;
        let text = |k: &str| match d.get(k) {
            Some(Array::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let saved_body: Value = serde_json::from_str(&text("body").ok_or("no body")?).map_err(|e| e.to_string())?;
        if Body::from_json(&saved_body)? != body || text("task").as_deref() != Some(task.key) {
            return Err("saved evolution is for a different body or task".into());
        }
        let saved_world = text("world").unwrap_or("earth".into()); // saves from before v0.8
        let saved_shape = d.get("shape").and_then(Array::int).unwrap_or(0) != 0;
        let saved_grow = d.get("grow").and_then(Array::int).unwrap_or(0) != 0;
        let saved_muscle = d.get("muscle").and_then(Array::int).unwrap_or(0) != 0;
        if saved_world != world || saved_shape != shape || saved_grow != grow || saved_muscle != muscle {
            return Err("saved evolution is for a different world or body setting".into());
        }
        let sizes: Vec<usize> = match d.get("sizes") {
            Some(Array::I64(_, v)) => v.iter().map(|&s| s as usize).collect(),
            _ => vec![],
        };
        let saved = |k: &str| -> Result<Body, String> {
            match text(k) {
                Some(t) => Body::from_json(&serde_json::from_str(&t).map_err(|e| e.to_string())?),
                None => Ok(body.clone()),
            }
        };
        let (now, best_body) = (saved("grown_body")?, saved("best_body")?);
        if sizes != layer_sizes(&now, hidden) {
            return Err("saved evolution has a different brain size".into());
        }
        let width = n_genes(&sizes) + n_shape(&now, shape) + n_muscle(&now, muscle);
        let best_width =
            n_genes(&layer_sizes(&best_body, hidden)) + n_shape(&best_body, shape) + n_muscle(&best_body, muscle);
        let rows = |k: &str| -> Result<Vec<Vec<f32>>, String> {
            let (s, v) = d.get(k).and_then(Array::f32).ok_or(format!("no {k}"))?;
            if s.len() != 2 || s[1] != width {
                return Err(format!("{k} has the wrong shape"));
            }
            Ok(v.chunks_exact(width).map(<[f32]>::to_vec).collect())
        };
        let floats =
            |k: &str| d.get(k).and_then(Array::f32).map(|(_, v)| v.iter().map(|&x| x as f64).collect::<Vec<_>>());
        let seed = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(1, |t| t.as_nanos() as u64);
        let mut e = Evolution::new(body, task, 1, hidden, seed, world, shape, (grow, muscle));
        (e.body, e.best_body, e.sizes) = (now, best_body, sizes);
        e.genomes = rows("genomes")?;
        if e.genomes.is_empty() {
            return Err("saved evolution has no creatures".into());
        }
        e.generation = d.get("gen").and_then(Array::int).unwrap_or(0) as u64;
        e.history = floats("history").unwrap_or_default().as_chunks::<2>().0.iter().map(|c| (c[0], c[1])).collect();
        e.best_fit = floats("best_fit").and_then(|v| v.first().copied()).unwrap_or(f64::NEG_INFINITY);
        e.best_genome = floats("best_genome").map(|v| v.iter().map(|&x| x as f32).collect()).unwrap_or_default();
        if e.best_genome.len() != best_width {
            return Err("best creature has the wrong shape".into());
        }
        e.top = rows("top")?;
        e.top_fit = floats("top_fit").unwrap_or_default();
        e.top_fit.resize(e.top.len(), 0.0);
        e.resize(pop);
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_matches_numpy_edges() {
        let (xs, ys) = (vec![0.0, 1.0, 3.0], vec![0.0, 2.0, 0.0]);
        assert_eq!(interp(-1.0, &xs, &ys), 0.0);
        assert_eq!(interp(1.0, &xs, &ys), 2.0);
        assert_eq!(interp(2.0, &xs, &ys), 1.0);
        assert_eq!(interp(5.0, &xs, &ys), 0.0);
    }

    #[test]
    fn presets_are_valid_and_problems_are_caught() {
        for name in PRESETS {
            assert_eq!(Body::preset(name).unwrap().problems(), None, "{name}");
        }
        let mut b = Body::preset("Walker").unwrap();
        b.joints.push([5.0, 5.0]);
        assert_eq!(b.problems(), Some("Every joint needs to be connected to the rest of the body."));
    }

    #[test]
    fn evolution_improves_and_round_trips() {
        let dir = std::env::temp_dir().join(format!("rl_evo_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let body = Body::preset("Walker").unwrap();
        let mut e = Evolution::new(body.clone(), task("run").unwrap(), 40, &HIDDEN, 3, "earth", true, (false, false));
        for _ in 0..4 {
            e.step();
        }
        assert!(e.best_fit > e.history[0].1, "best {} vs first mean {}", e.best_fit, e.history[0].1);
        let path = dir.join("evolution_run_body.npz");
        e.save(&path).unwrap();
        let back =
            Evolution::load(&path, body.clone(), task("run").unwrap(), 50, &HIDDEN, "earth", true, (false, false))
                .unwrap();
        assert_eq!((back.generation, back.pop(), back.genomes[0].clone()), (4, 50, e.genomes[0].clone()));
        assert!(Evolution::load(&path, body, task("run").unwrap(), 50, &HIDDEN, "moon", true, (false, false)).is_err());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn muscle_genes_decode_and_round_trip() {
        let body = Body::preset("Hopper").unwrap();
        let sizes = layer_sizes(&body, &HIDDEN);
        let mut g = random_genome(&sizes, &mut Rng::new(1));
        g.extend([0.0, 0.0, 9.0, -9.0, 0.0, 0.0, 0.0, 0.0]);
        let tr = muscle_traits(&g, &sizes, true).unwrap();
        assert_eq!(tr[0], [1.0, 1.0]);
        assert!((tr[1][0] - 2.0).abs() < 1e-6 && (tr[1][1] - 0.5).abs() < 1e-6);
        assert_eq!(offsets(&g, &sizes, true), None);
        // a creature with stronger muscles uses its energy sooner
        let weak = g.clone();
        let mut strong = g;
        let n = strong.len();
        strong[n - 8..].fill(3.0);
        let (mut w, brains) = make_world(&body, &task("jump").unwrap(), &[weak, strong], &sizes, 15.0, true);
        for _ in 0..60 {
            w.think_and_tick(&brains);
        }
        assert!(w.energy[1] < w.energy[0], "{:?}", w.energy);

        let dir = std::env::temp_dir().join(format!("rl_muscle_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t = task("jump").unwrap();
        let mut e = Evolution::new(body.clone(), t.clone(), 12, &HIDDEN, 2, "heavy", true, (false, true));
        e.step();
        assert_eq!(e.genomes[0].len(), n_genes(&sizes) + 12 + 8);
        let path = dir.join("evolution_jump_heavy_body_muscle.npz");
        e.save(&path).unwrap();
        let back = Evolution::load(&path, body.clone(), t.clone(), 12, &HIDDEN, "heavy", true, (false, true)).unwrap();
        assert_eq!(back.genomes[0], e.genomes[0]);
        assert!(Evolution::load(&path, body, t, 12, &HIDDEN, "heavy", true, (false, false)).is_err());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn grown_bodies_stay_valid_and_brains_carry_over() {
        let mut rng = Rng::new(7);
        for name in PRESETS {
            let mut b = Body::preset(name).unwrap();
            for _ in 0..60 {
                let Some(g) = b.grow(&mut rng) else { continue };
                assert!(g.body.fits(), "{name}: {:?}", g.body);
                assert_eq!((g.joints.len(), g.muscles.len()), (g.body.joints.len(), g.body.muscles.len()));
                let genome = random_genome(&layer_sizes(&b, &HIDDEN), &mut rng);
                let mut genome = genome;
                genome.resize(genome.len() + n_shape(&b, true), 0.1);
                let out = regrow_genome(&genome, &b, &g, &HIDDEN, (true, false), &mut rng);
                assert_eq!(out.len(), n_genes(&layer_sizes(&g.body, &HIDDEN)) + n_shape(&g.body, true));
                b = g.body;
            }
        }
        // an unchanged body maps every gene to itself
        let b = Body::preset("Walker").unwrap();
        let same = Grown { body: b.clone(), joints: (0..6).map(Some).collect(), muscles: (0..4).map(Some).collect() };
        let mut g = random_genome(&layer_sizes(&b, &[8, 8]), &mut rng);
        g.extend([0.5; 12 + 8]);
        assert_eq!(regrow_genome(&g, &b, &same, &[8, 8], (true, true), &mut rng), g);
    }

    #[test]
    fn growing_evolution_changes_body_and_round_trips() {
        let dir = std::env::temp_dir().join(format!("rl_grow_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let body = Body::preset("Walker").unwrap();
        let mut e = Evolution::new(body.clone(), task("run").unwrap(), 30, &HIDDEN, 5, "earth", false, (true, false));
        for _ in 0..3 * TRIAL_GENS {
            e.step();
            assert_eq!(e.pop(), 30);
            assert_eq!(e.top[0].len(), n_genes(&layer_sizes(&e.body, &HIDDEN)));
        }
        let path = dir.join("evolution_run_grow.npz");
        e.save(&path).unwrap();
        let back =
            Evolution::load(&path, body.clone(), task("run").unwrap(), 30, &HIDDEN, "earth", false, (true, false))
                .unwrap();
        assert_eq!((back.body.clone(), back.best_body.clone(), back.pop()), (e.body.clone(), e.best_body.clone(), 30));
        assert!(
            Evolution::load(&path, body, task("run").unwrap(), 30, &HIDDEN, "earth", false, (false, false)).is_err()
        );
        std::fs::remove_dir_all(dir).ok();
    }
}
