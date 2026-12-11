//! Creature physics and brains against Python, one tick at a time from Python's own state
//! (rust/fixtures/creatures.npz, written by legacy/tools/record_parity.py), and a Python-saved evolution carried on.

use rl_core::creatures::{self, Body, Evolution, HIDDEN, TICK, make_world, task, world_gravity};
use rl_core::npz;
use std::path::PathBuf;

const CASES: [(&str, &str, &str); 6] = [
    ("Walker", "run", "earth"),
    ("Crawler", "climb", "mars"),
    ("Worm", "obstacles", "earth"),
    ("Hopper", "jump", "moon"),
    ("Bird", "fly", "earth"),
    ("Bird", "swim", "heavy"),
];

fn fixtures() -> PathBuf {
    std::env::var("RL_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures"))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 * (1.0 + b.abs())
}

#[test]
fn every_tick_matches_python() {
    let path = fixtures().join("creatures.npz");
    let Ok(d) = npz::read_f64(&path) else {
        panic!("{path:?} missing: run python legacy/tools/record_parity.py first");
    };
    for (c, (name, key, world)) in CASES.iter().enumerate() {
        let get = |k: &str| &d[&format!("c{c}_{k}")];
        let body = Body::preset(name).unwrap();
        let t = task(key).unwrap();
        let (gs, gv) = get("genomes");
        let genomes: Vec<Vec<f32>> = gv.chunks_exact(gs[1]).map(|r| r.iter().map(|&x| x as f32).collect()).collect();
        let sizes = creatures::layer_sizes(&body, &HIDDEN);
        let (mut w, brains) = make_world(&body, &t, &genomes, &sizes, world_gravity(world), false);
        let (n, j, m) = (w.n, w.j, w.m);
        assert!(w.rest0.iter().zip(&get("rest0").1).all(|(&a, &b)| close(a, b)), "case {c}: rest lengths");
        assert!(w.p.iter().flatten().zip(&get("p").1).all(|(&a, &b)| close(a, b)), "case {c}: start positions");
        let ticks = w.ticks();
        assert_eq!(get("targets").0[0], ticks, "case {c}: task length");
        let (mut worst, mut t_now) = (0.0f64, 0.0);
        let mut diff = |a: f64, b: f64| {
            worst = worst.max((a - b).abs() / (1.0 + b.abs()));
        };
        for k in 0..ticks {
            let at = |name: &str, per: usize| &get(name).1[k * n * per..(k + 1) * n * per];
            let at_next = |name: &str, per: usize| &get(name).1[(k + 1) * n * per..(k + 2) * n * per];
            // load Python's state
            for (q, xy) in w.p.iter_mut().zip(at("p", 2 * j).as_chunks::<2>().0.iter()) {
                *q = [xy[0], xy[1]];
            }
            for (q, xy) in w.v.iter_mut().zip(at("v", 2 * j).as_chunks::<2>().0.iter()) {
                *q = [xy[0], xy[1]];
            }
            w.act.copy_from_slice(at("act", m));
            w.contact.copy_from_slice(at("contact", j));
            w.best_low.copy_from_slice(at("best_low", 1));
            w.best_rise.copy_from_slice(at("best_rise", 1));
            w.sum_low.copy_from_slice(at("sum_low", 1));
            w.air_dx.copy_from_slice(at("air_dx", 1));
            for (dd, &x) in w.dead.iter_mut().zip(at("dead", 1)) {
                *dd = x != 0.0;
            }
            (w.t, w.steps) = (t_now, k as u64);
            // brain inputs and outputs
            let obs_w = get("obs").0[2];
            let targets = at("targets", m).to_vec();
            for i in 0..n {
                let obs = w.observe(i);
                for (a, b) in obs.iter().zip(&at("obs", obs_w)[i * obs_w..(i + 1) * obs_w]) {
                    diff(*a, *b);
                }
                for (a, b) in brains[i].act(&obs).iter().zip(&targets[i * m..(i + 1) * m]) {
                    diff(*a, *b);
                }
            }
            w.tick(&targets);
            t_now = w.t;
            for (a, b) in w.p.iter().flatten().zip(at_next("p", 2 * j)) {
                diff(*a, *b);
            }
            for (a, b) in w.v.iter().flatten().zip(at_next("v", 2 * j)) {
                diff(*a, *b);
            }
            for name in ["act", "contact"] {
                let per = if name == "act" { m } else { j };
                let ours = if name == "act" { &w.act } else { &w.contact };
                for (a, b) in ours.iter().zip(at_next(name, per)) {
                    diff(*a, *b);
                }
            }
            for (ours, name) in
                [(&w.best_low, "best_low"), (&w.best_rise, "best_rise"), (&w.sum_low, "sum_low"), (&w.air_dx, "air_dx")]
            {
                for (a, b) in ours.iter().zip(at_next(name, 1)) {
                    diff(*a, *b);
                }
            }
        }
        for (i, &f) in get("fitness").1.iter().enumerate() {
            diff(w.fitness(i), f);
        }
        println!("case {c} ({name} {key} on {world}): {ticks} ticks, worst relative difference {worst:.1e}");
        assert!(worst < 1e-8, "case {c}: worst relative difference {worst:e}");
    }
}

#[test]
fn carries_on_a_python_evolution() {
    let dir = fixtures().join("creatures");
    let body = Body::load(&dir.join("body.json")).expect("run python legacy/tools/record_parity.py first");
    let path = dir.join("evolution_jump_moon_body.npz");
    let mut e =
        Evolution::load(&path, body.clone(), task("jump").unwrap(), 30, &HIDDEN, "moon", true, (false, false)).unwrap();
    assert_eq!((e.generation, e.history.len(), e.pop()), (2, 2, 30));
    assert!(e.best_fit.is_finite());
    e.step();
    assert_eq!(e.generation, 3);
    // a different setup refuses it, so the app starts fresh rather than mixing brains
    assert!(
        Evolution::load(&path, body.clone(), task("jump").unwrap(), 30, &HIDDEN, "moon", false, (false, false))
            .is_err()
    );
    assert!(Evolution::load(&path, body, task("run").unwrap(), 30, &HIDDEN, "moon", true, (false, false)).is_err());
    let _ = TICK;
}
