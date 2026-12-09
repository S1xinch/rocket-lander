//! Train from the command line, like train.py (PPO, ES or SAC on the CPU). Same brain folder format as the app.
//!
//!     rl-train --brain mybrain --workers 6 --steps 2000000 --map-size 2 --seed 1 --method ppo --device auto --reset
//!     rl-train --brain big --hidden 512,512,512 --max-steps 500 --random-spawn --reset

use rl_core::levels::LEVEL_NAMES;
use rl_core::trainer::{Options, Trainer, commas};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let (mut brain, mut workers, mut steps, mut reset, mut map, mut seed) =
        (PathBuf::from("brain"), None, 0u64, false, 1.0, None);
    let mut method = "ppo".to_string();
    let mut device = "auto".to_string();
    let (mut max_steps, mut random_spawn, mut hidden) = (0u64, false, None::<Vec<usize>>);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| exit(&format!("{a} needs a value")));
        match a.as_str() {
            "--brain" => brain = val().into(),
            "--workers" => workers = Some(val().parse().unwrap_or_else(|_| exit("--workers takes a number"))),
            "--steps" => steps = val().parse().unwrap_or_else(|_| exit("--steps takes a number")),
            "--map-size" => map = val().parse().unwrap_or_else(|_| exit("--map-size takes 1, 1.5, 2 or 3")),
            "--seed" => seed = Some(val().parse().unwrap_or_else(|_| exit("--seed takes a number"))),
            "--method" => method = val(),
            "--device" => device = val(),
            "--reset" => reset = true,
            "--max-steps" => max_steps = val().parse().unwrap_or_else(|_| exit("--max-steps takes a number")),
            "--random-spawn" => random_spawn = true,
            "--hidden" => {
                let v = val().split(',').map(|n| n.parse().ok().filter(|&n| n > 0)).collect::<Option<Vec<usize>>>();
                hidden = Some(v.unwrap_or_else(|| exit("--hidden takes layer sizes like 512,512,512")));
            }
            _ => exit(&format!("unknown option {a}")),
        }
    }
    if !["ppo", "es", "sac"].contains(&method.as_str()) {
        exit("--method takes ppo, es or sac");
    }
    if ![1.0, 1.5, 2.0, 3.0].contains(&map) {
        exit("--map-size takes 1, 1.5, 2 or 3");
    }
    if reset {
        rl_core::brain::reset_brain(&brain);
    }
    if let Some(h) = &hidden {
        std::fs::create_dir_all(&brain).unwrap_or_else(|e| exit(&e.to_string()));
        rl_core::trainer::resize_brain(&brain, h, seed.unwrap_or(0)).unwrap_or_else(|e| exit(&e.to_string()));
    }
    let opts = Options::from_json(&serde_json::json!({ "map_size": map, "method": method, "train_device": device,
        "max_steps": max_steps, "random_spawn": random_spawn }))
    .unwrap();
    let mut tr = Trainer::new(&brain, workers, seed, opts, Box::new(|m| println!("{m}")))
        .unwrap_or_else(|e| exit(&e.to_string()));
    tr.start_workers().unwrap_or_else(|e| exit(&e));
    println!("Brain: {}  training on: {} CPU threads  method: {method}", brain.display(), tr.n_workers);
    let t0 = Instant::now();
    while steps == 0 || tr.progress["timesteps"].as_u64().unwrap_or(0) < steps {
        tr.iterate().unwrap_or_else(|e| exit(&e.to_string()));
        let m = tr.meta();
        if m["updates"].as_u64().unwrap_or(0).is_multiple_of(5) {
            let n = |k: &str| commas(m[k].as_u64().unwrap_or(0));
            let level = tr.level();
            println!(
                "{:>10} steps  {:>7} attempts  {:>7} landed  level {level} {:<16} rates {}  {} steps/s  {:.0}s",
                n("timesteps"),
                n("episodes"),
                n("landings"),
                LEVEL_NAMES[level - 1],
                m["rates"],
                commas(tr.sps as u64),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    tr.save().unwrap_or_else(|e| exit(&e.to_string()));
    tr.stop_workers();
    println!("Saved.");
}

fn exit(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}
