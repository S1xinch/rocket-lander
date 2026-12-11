//! Fits the muscle placer (creatures::PLACER). For a few hundred random bodies (presets grown at random),
//! evolve a brain, then switch each muscle off in turn: the muscles the best creature misses most were put
//! somewhere useful. A logistic regression on placer_features learns which spots those are.
//!
//! cargo run --release -p rl-core --example train_placer [bodies]

use rl_core::creatures::{
    Body, Evolution, HIDDEN, PRESETS, evaluate, layer_sizes, n_genes, pick_spot, placer_features, task,
};
use rl_core::levels::Rng;

fn main() {
    let bodies: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(300);
    let mut rng = Rng::new(2026);
    let (mut xs, mut ys, mut group) = (vec![], vec![], vec![]);
    for n in 0..bodies {
        let mut b = Body::preset(rng.choose(&PRESETS)).unwrap();
        if !b.wings.is_empty() {
            continue; // fliers score on other things; walkers are what the placer is for
        }
        for _ in 0..rng.integers(1, 7) {
            if let Some(g) = b.grow(&mut rng) {
                b = g.body;
            }
        }
        for _ in 0..rng.integers(0, 3) {
            let mut c = b.clone();
            if let Some(s) = pick_spot(&c, &c.muscle_spots(), &mut rng) {
                c.muscles.push(s);
                if c.fits() {
                    b = c;
                }
            }
        }
        let key = rng.choose(&["run", "jump", "climb", "obstacles"]);
        let t = task(key).unwrap();
        let mut e = Evolution::new(b.clone(), t.clone(), 60, &HIDDEN, n as u64, "earth", false, (false, false));
        for _ in 0..40 {
            e.step();
        }
        let sizes = layer_sizes(&b, &HIDDEN);
        let (m, h) = (b.muscles.len(), HIDDEN[0]);
        let out_at = n_genes(&sizes) - (h * m + m); // the last layer: h x m weights, then m biases
        let mut off: Vec<Vec<f32>> = vec![e.best_genome.clone()];
        for k in 0..m {
            let mut g = e.best_genome.clone();
            (0..h).for_each(|r| g[out_at + r * m + k] = 0.0);
            g[out_at + h * m + k] = 0.0;
            off.push(g);
        }
        let f = evaluate(&b, &t, &off, &sizes, 9.81, false);
        // useful = mattered more than this body's middle muscle, as the placer picks among one body's spots
        let mut sorted: Vec<f64> = f[1..].to_vec();
        sorted.sort_by(f64::total_cmp);
        let middle = sorted[m / 2];
        for k in 0..m {
            xs.push(placer_features(&b, b.muscles[k]));
            ys.push((f[k + 1] < middle) as u8 as f64); // lower score without it = it mattered more
            group.push(n);
        }
        if n % 25 == 0 {
            eprintln!("body {n}/{bodies}: {key}, {} muscles, best {:.2}", m, f[0]);
        }
    }
    // hold out every fifth body to check the fit
    let test = |i: usize| group[i] % 5 == 0;
    let mut w = [0.0f64; 8];
    for _ in 0..3000 {
        let mut grad = [0.0; 8];
        let mut cnt = 0.0;
        for (i, x) in xs.iter().enumerate().filter(|&(i, _)| !test(i)) {
            let p = 1.0 / (1.0 + (-x.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>()).exp());
            for k in 0..8 {
                grad[k] += (p - ys[i]) * x[k];
            }
            cnt += 1.0;
        }
        for k in 0..8 {
            w[k] -= 0.5 * (grad[k] / cnt + 1e-3 * w[k] * (k > 0) as u8 as f64);
        }
    }
    // held-out ranking quality: the chance a useful muscle scores above a useless one (0.5 = guessing)
    let score = |x: &[f64; 8]| x.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>();
    let held: Vec<usize> = (0..xs.len()).filter(|&i| test(i)).collect();
    let (pos, neg): (Vec<usize>, Vec<usize>) = held.iter().partition(|&&i| ys[i] > 0.5);
    let wins: f64 = pos
        .iter()
        .flat_map(|&a| neg.iter().map(move |&b| (a, b)))
        .map(|(a, b)| match score(&xs[a]).total_cmp(&score(&xs[b])) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.5,
            _ => 0.0,
        })
        .sum();
    let useful = ys.iter().sum::<f64>() / ys.len() as f64;
    println!("{} muscles from {bodies} bodies, {:.0}% useful", xs.len(), 100.0 * useful);
    println!("held-out AUC {:.3}", wins / (pos.len() * neg.len()).max(1) as f64);
    println!("pub const PLACER: [f64; 8] = {:?};", w.map(|v| (v * 1000.0).round() / 1000.0));
}
