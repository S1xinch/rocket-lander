//! Parity with the Python simulator, from fixtures written by tools/record_parity.py.
//! Run `python tools/record_parity.py` from the repo root first (CI does).

use rl_core::levels::{Rng, TOP_LEVEL, make_level};
use rl_core::route::RouteMap;
use rl_core::sim::{Cfg, LAND_HEIGHT, Level, MAX_THRUST, OBS_DIM, Outcome, Rocket};
use serde_json::Value;
use std::path::PathBuf;

const ROW: usize = 20 + OBS_DIM + 3 + 3; // state, level state, sensors, action, reward, done, result

fn fixtures() -> PathBuf {
    let dir = std::env::var("RL_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures"));
    assert!(
        dir.join("flights.json").exists(),
        "no fixtures in {dir:?}: run `python tools/record_parity.py` from the repo root"
    );
    dir
}

fn json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(name)).unwrap()).unwrap()
}

fn floats<T: Copy>(name: &str, from: fn([u8; 8]) -> T, size: usize) -> Vec<T> {
    let bytes = std::fs::read(fixtures().join(name)).unwrap();
    bytes
        .chunks_exact(size)
        .map(|c| {
            let mut b = [0u8; 8];
            b[..size].copy_from_slice(c);
            from(b)
        })
        .collect()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn pair(v: &Value) -> (f64, f64) {
    (f(&v[0]), f(&v[1]))
}
fn rect(v: &Value) -> [f64; 4] {
    [f(&v[0]), f(&v[1]), f(&v[2]), f(&v[3])]
}

fn level(v: &Value, cfg: &Cfg) -> Level {
    let mut lv = Level::new(cfg);
    lv.pad_x = f(&v["pad_x"]);
    lv.pad_top = f(&v["pad_top"]);
    lv.pad_w = f(&v["pad_w"]);
    lv.pad_vx = f(&v["pad_vx"]);
    lv.pad_range = pair(&v["pad_range"]);
    lv.obstacles = v["obstacles"].as_array().unwrap().iter().map(rect).collect();
    lv.wind = f(&v["wind"]);
    lv.wind_amp = f(&v["wind_amp"]);
    lv.wind_period = f(&v["wind_period"]);
    lv.wind_phase = f(&v["wind_phase"]);
    lv.gust = f(&v["gust"]);
    lv.gravity = f(&v["gravity"]);
    lv.fuel = f(&v["fuel"]);
    lv.bob_amp = f(&v["bob_amp"]);
    lv.bob_period = f(&v["bob_period"]);
    lv.bob_phase = f(&v["bob_phase"]);
    lv.pad_dy = f(&v["pad_dy"]);
    lv.spawn = pair(&v["spawn"]);
    lv.spawn_v = pair(&v["spawn_v"]);
    lv.spawn_angle = f(&v["spawn_angle"]);
    lv.checkpoint = v["checkpoint"].as_array().map(|_| pair(&v["checkpoint"]));
    lv.moon = v["moon"].as_array().map(|_| rect(&v["moon"]));
    lv.time_mult = f(&v["time_mult"]);
    lv.fail_at = f(&v["fail_at"]);
    lv.fail_for = f(&v["fail_for"]);
    lv.fail_part = v["fail_part"].as_i64().unwrap();
    lv.thrust = f(&v["thrust"]);
    lv.leak = f(&v["leak"]);
    lv.spawn_w = f(&v["spawn_w"]);
    lv.tumble = v["tumble"].as_bool().unwrap();
    lv.switch_at = f(&v["switch_at"]);
    lv.switch_kind = v["switch_kind"].as_i64().unwrap();
    lv.switch_x = f(&v["switch_x"]);
    lv.switch_y = f(&v["switch_y"]);
    lv.twist = v["twist"].as_str().unwrap().to_string();
    lv.name = v["name"].as_str().unwrap().to_string();
    lv
}

fn setups() -> Vec<Cfg> {
    json("flights.json")["meta"]["setups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Cfg {
            map: f(&s[0]),
            max_steps: s[1].as_u64().unwrap() as u32,
            surprises: s[2].as_bool().unwrap(),
            failures: s[3].as_bool().unwrap(),
            random_spawn: s[4].as_bool().unwrap(),
        })
        .collect()
}

fn splitmix(z: u64) -> u64 {
    let z = z.wrapping_add(0x9E3779B97F4A7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn noise(flight: u64, step: i64, k: u64) -> f64 {
    (splitmix(flight * 1000003 + step as u64 * 7 + k) >> 11) as f64 * 2f64.powi(-53) * 2.0 - 1.0
}

fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

/// tools/record_parity.py parity_action, the same formula in the same order.
fn parity_action(r: &Rocket, flight: u64) -> [f64; 3] {
    let (mode, s) = (flight % 4, r.steps);
    if mode == 0 {
        return [noise(flight, s, 0), noise(flight, s, 1), noise(flight, s, 2)];
    }
    let lv = &r.level;
    let dx = lv.pad_x - r.x;
    let dy = r.y - (lv.pad_top + lv.pad_dy + LAND_HEIGHT);
    let ax = (clip(dx * 0.5, -3.0, 3.0) - r.vx) * 1.0;
    let turn = clip(-0.1 * ax, -0.4, 0.4) - r.a;
    let vy_goal = if mode == 3 && dy < 3.0 { 0.0 } else { -clip(0.5 * dy, 0.8, 6.0) };
    let thr = clip(((vy_goal - r.vy) * 1.5 + lv.gravity) / MAX_THRUST / r.a.cos().max(0.2), 0.0, 1.0);
    let mut act = [thr * 2.0 - 1.0, clip(-3.0 * turn + 1.5 * r.w, -1.0, 1.0), clip(-2.0 * turn + r.w, -1.0, 1.0)];
    if mode == 2 {
        for (k, a) in act.iter_mut().enumerate() {
            *a += 0.6 * noise(flight, s, k as u64);
        }
    }
    act
}

fn state(r: &Rocket) -> [f64; 20] {
    let lv = &r.level;
    [
        r.x,
        r.y,
        r.vx,
        r.vy,
        r.a,
        r.w,
        r.throttle,
        r.gimbal,
        r.rcs,
        r.fuel_used,
        r.phi,
        r.route_d,
        r.steps as f64,
        r.cp_left as f64,
        lv.pad_x,
        lv.pad_vx,
        lv.pad_top,
        lv.pad_dy,
        lv.gravity,
        lv.wind,
    ]
}

fn set_state(r: &mut Rocket, s: &[f64]) {
    [r.x, r.y, r.vx, r.vy, r.a, r.w, r.throttle, r.gimbal, r.rcs, r.fuel_used, r.phi, r.route_d] =
        s[..12].try_into().unwrap();
    r.steps = s[12] as i64;
    let lv = &mut r.level;
    let moved = (lv.pad_x, lv.pad_top) != (s[14], s[16]) || r.cp_left != s[13] as i64;
    r.cp_left = s[13] as i64;
    [lv.pad_x, lv.pad_vx, lv.pad_top, lv.pad_dy, lv.gravity, lv.wind] = s[14..20].try_into().unwrap();
    if moved {
        r.refresh_level();
    }
}

const NAMES: [&str; 20] = [
    "x",
    "y",
    "vx",
    "vy",
    "a",
    "w",
    "throttle",
    "gimbal",
    "rcs",
    "fuel_used",
    "phi",
    "route_d",
    "steps",
    "cp_left",
    "pad_x",
    "pad_vx",
    "pad_top",
    "pad_dy",
    "gravity",
    "wind",
];

fn result_code(r: &Rocket) -> f64 {
    r.result.map_or(0.0, |o| o as i64 as f64)
}

struct Flight {
    id: u64,
    cfg: Cfg,
    level: Level,
    rows: Vec<[f64; ROW]>,
    final_state: Vec<f64>,
}

fn flights() -> Vec<Flight> {
    let cfgs = setups();
    let blob = floats("steps.bin", f64::from_le_bytes, 8);
    json("flights.json")["flights"]
        .as_array()
        .unwrap()
        .iter()
        .map(|fl| {
            let cfg = cfgs[fl["setup"].as_u64().unwrap() as usize];
            let (off, n) = (fl["offset"].as_u64().unwrap() as usize, fl["steps"].as_u64().unwrap() as usize);
            Flight {
                id: fl["flight"].as_u64().unwrap(),
                cfg,
                level: level(&fl["level"], &cfg),
                rows: (0..n).map(|t| blob[off + t * ROW..off + (t + 1) * ROW].try_into().unwrap()).collect(),
                final_state: fl["final"].as_array().unwrap().iter().map(f).collect(),
            }
        })
        .collect()
}

/// Layer 1: load Python's state before every step, step once, compare everything.
#[test]
fn single_steps_match_python() {
    let (mut checked, mut errors) = (0, vec![]);
    for fl in flights() {
        let mut r = Rocket::new(fl.level.clone(), fl.cfg);
        for (t, row) in fl.rows.iter().enumerate() {
            set_state(&mut r, &row[..20]);
            let obs = r.observe();
            for (k, (&o, &p)) in obs.iter().zip(&row[20..20 + OBS_DIM]).enumerate() {
                if (o as f64 - p).abs() > 1e-5 {
                    errors.push(format!("flight {} step {t}: sensor {k} rust {o} python {p}", fl.id));
                }
            }
            let act: [f64; 3] = row[20 + OBS_DIM..23 + OBS_DIM].try_into().unwrap();
            let reward = r.step(act);
            let [p_reward, p_done, p_result] = row[23 + OBS_DIM..].try_into().unwrap();
            if (reward - p_reward).abs() > 1e-7 * (1.0 + p_reward.abs()) {
                errors.push(format!("flight {} step {t}: reward rust {reward} python {p_reward}", fl.id));
            }
            if r.done as i64 as f64 != p_done || result_code(&r) != p_result {
                errors.push(format!("flight {} step {t}: ending rust {:?} python {p_result}", fl.id, r.result));
            }
            let next = fl.rows.get(t + 1).map_or(&fl.final_state[..], |n| &n[..20]);
            for (k, (&a, &b)) in state(&r).iter().zip(next).enumerate() {
                if (a - b).abs() > 1e-9 * (1.0 + b.abs()) {
                    errors.push(format!("flight {} step {t}: {} rust {a} python {b}", fl.id, NAMES[k]));
                }
            }
            checked += 1;
        }
    }
    println!("{checked} steps checked, {} differences", errors.len());
    assert!(
        errors.is_empty(),
        "{} differences, first ones:\n{}",
        errors.len(),
        errors[..errors.len().min(25)].join("\n")
    );
}

/// Layer 2: fly each recorded flight from the start with its recorded actions, no corrections.
#[test]
fn whole_flights_match_python() {
    let all = flights();
    let (mut same_end, mut early_split) = (0, vec![]);
    for fl in &all {
        let mut r = Rocket::new(fl.level.clone(), fl.cfg);
        let mut split = None;
        for (t, row) in fl.rows.iter().enumerate() {
            if split.is_none() && state(&r).iter().zip(&row[..20]).any(|(a, b)| (a - b).abs() > 1e-6) {
                split = Some(t);
            }
            r.step(row[20 + OBS_DIM..23 + OBS_DIM].try_into().unwrap());
        }
        let p_result = fl.rows.last().unwrap()[ROW - 1];
        same_end += (result_code(&r) == p_result && r.steps as usize == fl.rows.len()) as usize;
        if let Some(t) = split.filter(|&t| t < 100) {
            early_split.push(format!("flight {} split from Python at step {t}", fl.id));
        }
    }
    println!("{same_end} of {} flights end the same way", all.len());
    assert!(early_split.is_empty(), "{}", early_split.join("\n"));
    assert!(same_end as f64 >= 0.995 * all.len() as f64, "only {same_end} of {} flights end the same", all.len());
}

/// Layer 2b: thousands of closed-loop flights (actions from parity_action, so a tiny difference can grow).
#[test]
fn flight_endings_match_python() {
    let cfgs = setups();
    let names = ["", "landed", "crashed", "timeout"];
    let summary = json("summary.json");
    let all = summary.as_array().unwrap();
    let mut differ = vec![];
    for fl in all {
        let cfg = cfgs[fl["setup"].as_u64().unwrap() as usize];
        let id = fl["flight"].as_u64().unwrap();
        let mut r = Rocket::new(level(&fl["level"], &cfg), cfg);
        let mut total = 0.0;
        while !r.done {
            total += r.step(parity_action(&r, id));
        }
        let p = fl["result"].as_u64().unwrap() as usize;
        if result_code(&r) as usize != p || r.steps != fl["steps"].as_i64().unwrap() {
            differ.push(format!(
                "flight {id}: rust {} at step {}, python {} at step {} (reward {total:.3} vs {:.3})",
                names[result_code(&r) as usize],
                r.steps,
                names[p],
                fl["steps"],
                f(&fl["reward"])
            ));
        }
    }
    let ends: Vec<usize> = (1..4).map(|k| all.iter().filter(|fl| fl["result"] == k).count()).collect();
    println!(
        "{} of {} flights end the same (python: {ends:?} landed/crashed/timeout)",
        all.len() - differ.len(),
        all.len()
    );
    for d in &differ {
        println!("{d}");
    }
    assert!(ends.iter().all(|&n| n > 0), "fixtures should hold every kind of ending");
    assert!(
        differ.len() as f64 <= 0.005 * all.len() as f64,
        "{} of {} flights end differently",
        differ.len(),
        all.len()
    );
}

/// Layer 3: route-map distance and arrow grids.
#[test]
fn route_maps_match_python() {
    let cfgs = setups();
    let blob = floats("routes.bin", |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 4);
    let index = json("routes.json");
    let (mut maps, mut bad) = (0, vec![]);
    for e in index.as_array().unwrap() {
        let cfg = cfgs[e["setup"].as_u64().unwrap() as usize];
        let lv = level(&e["level"], &cfg);
        let goal = e["goal"].as_array().map(|_| pair(&e["goal"]));
        let mut solids = lv.obstacles.clone();
        solids.push(lv.pad_rect());
        let mut route = RouteMap::new(&cfg);
        route.build(&lv, &solids, goal);
        let (ny, nx, off) = (
            e["ny"].as_u64().unwrap() as usize,
            e["nx"].as_u64().unwrap() as usize,
            e["offset"].as_u64().unwrap() as usize,
        );
        assert_eq!((route.ny, route.nx), (ny, nx));
        let (p_dist, p_dir) = (&blob[off..off + ny * nx], &blob[off + ny * nx..off + 3 * ny * nx]);
        let dist_bad = route.dist.iter().zip(p_dist).filter(|(a, b)| (**a - **b).abs() > 1e-4).count();
        let dir_bad = route.dir.iter().zip(p_dir).filter(|(a, b)| a != b).count();
        if dist_bad + dir_bad > 0 {
            bad.push(format!(
                "{} map {} goal {goal:?}: {dist_bad} distances, {dir_bad} arrow parts differ",
                lv.name, cfg.map
            ));
        }
        maps += 1;
    }
    println!("{maps} route maps checked");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

const STAT_FIELDS: usize = 24;

fn stat_values(lv: &Level) -> [f64; STAT_FIELDS] {
    [
        lv.pad_x,
        lv.pad_top,
        lv.pad_w,
        lv.pad_vx.abs(),
        lv.wind.abs(),
        lv.wind_amp,
        lv.gust,
        lv.gravity,
        lv.fuel,
        lv.bob_amp,
        lv.spawn.0,
        lv.spawn.1,
        lv.spawn_v.0,
        lv.spawn_v.1,
        lv.spawn_angle,
        lv.spawn_w.abs(),
        lv.obstacles.len() as f64,
        lv.fail_for,
        lv.fail_at,
        lv.thrust,
        lv.leak,
        lv.switch_at,
        lv.switch_kind as f64,
        lv.checkpoint.is_some() as i64 as f64,
    ]
}

/// Level generators: Rust can't draw numpy's random numbers, so compare what they produce on average.
#[test]
fn level_generators_match_python_on_average() {
    let cfgs = setups();
    let stats = json("level_stats.json");
    let fields: Vec<&str> = stats["fields"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(fields.len(), STAT_FIELDS);
    let mut off = vec![];
    for row in stats["rows"].as_array().unwrap() {
        let (si, n_level) = (row["setup"].as_u64().unwrap() as usize, row["level"].as_u64().unwrap() as usize);
        let n = row["n"].as_u64().unwrap() as usize;
        assert!(n_level <= TOP_LEVEL);
        let mut rng = Rng::new(9000 + 100 * si as u64 + n_level as u64);
        let vals: Vec<[f64; STAT_FIELDS]> =
            (0..n).map(|_| stat_values(&make_level(n_level, &mut rng, &cfgs[si]))).collect();
        for k in 0..STAT_FIELDS {
            let mean = vals.iter().map(|v| v[k]).sum::<f64>() / n as f64;
            let sd = (vals.iter().map(|v| (v[k] - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            let (p_mean, p_sd) = (f(&row["mean"][k]), f(&row["std"][k]));
            let se = ((p_sd * p_sd + sd * sd) / n as f64).sqrt();
            // 5 standard errors: about 1 false alarm in 1,700,000 comparisons; a wrong formula is far outside
            if (mean - p_mean).abs() > 5.0 * se + 1e-9 || (sd - p_sd).abs() > 0.1 * p_sd.max(sd) + 5.0 * se + 1e-9 {
                off.push(format!(
                    "setup {si} level {n_level} {}: rust mean {mean:.4} sd {sd:.4}, python {p_mean:.4} sd {p_sd:.4}",
                    fields[k]
                ));
            }
        }
    }
    assert!(off.is_empty(), "{}", off.join("\n"));
}

#[test]
fn outcome_codes_match_recorder() {
    assert_eq!([Outcome::Landed as i64, Outcome::Crashed as i64, Outcome::Timeout as i64], [1, 2, 3]);
}
