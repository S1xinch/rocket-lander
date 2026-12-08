//! Speed check: rocket steps per second (step + observe, random actions, all 14 levels) and route-map build time.
//! The same loops as the Python numbers in the port plan, so the two can be compared.
//!     cargo run --release --bin rl-bench [seconds]

use rl_core::levels::{Rng, TOP_LEVEL, make_level};
use rl_core::route::RouteMap;
use rl_core::sim::{Cfg, Rocket};
use std::time::Instant;

/// Fly rockets on levels 1..14 for about `secs` seconds; returns steps flown.
fn fly(seed: u64, secs: f64) -> u64 {
    let cfg = Cfg::default();
    let mut rng = Rng::new(seed);
    let mut rockets: Vec<Rocket> =
        (0..64).map(|i| Rocket::new(make_level(1 + i % TOP_LEVEL, &mut rng, &cfg), cfg)).collect();
    let (start, mut steps) = (Instant::now(), 0u64);
    while start.elapsed().as_secs_f64() < secs {
        for r in rockets.iter_mut() {
            if r.done {
                r.reset();
            }
            r.step([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]);
            std::hint::black_box(r.observe());
            steps += 1;
        }
    }
    steps
}

fn route_ms(map: f64) -> f64 {
    let cfg = Cfg { map, ..Cfg::default() };
    let mut rng = Rng::new(1);
    let levels: Vec<_> = (0..40).map(|i| make_level(1 + i % TOP_LEVEL, &mut rng, &cfg)).collect();
    let start = Instant::now();
    for lv in &levels {
        let mut solids = lv.obstacles.clone();
        solids.push(lv.pad_rect());
        RouteMap::new(&cfg).build(lv, &solids, lv.checkpoint);
    }
    start.elapsed().as_secs_f64() * 1000.0 / levels.len() as f64
}

fn main() {
    let secs: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(3.0);
    let one = fly(0, secs) as f64 / secs;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let all: u64 = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| s.spawn(move || fly(t as u64 + 1, secs))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    println!("steps/s, 1 thread:      {one:>12.0}");
    println!("steps/s, {threads} threads:    {:>12.0}", all as f64 / secs);
    println!("route map build, 1x:    {:>9.2} ms", route_ms(1.0));
    println!("route map build, 3x:    {:>9.2} ms", route_ms(3.0));
}
