//! The GPU learner must do what Agent::update does. Runs on any adapter wgpu finds, software ones included
//! (lavapipe in the cloud); skips when there is none.
#![cfg(not(target_arch = "wasm32"))]

use rl_core::gpu::Learner;
use rl_core::levels::Rng;
use rl_core::nn::Tensor;
use rl_core::ppo::{Agent, Batch};
use rl_core::sim::{ACT_DIM, OBS_DIM};

fn batch(n: usize, rng: &mut Rng) -> Batch {
    let mut t =
        |cols: usize, s: f64| Tensor::new(&[n, cols], (0..n * cols).map(|_| (s * rng.normal()) as f32).collect());
    let (obs, act, obs_next) = (t(OBS_DIM, 1.0), t(ACT_DIM, 0.5), t(OBS_DIM, 1.0));
    let mut v = |s: f64, o: f64| (0..n).map(|_| (o + s * rng.normal()) as f32).collect::<Vec<f32>>();
    let (logp, adv, ret) = (v(0.3, -2.0), v(1.0, 0.3), v(2.0, 0.0));
    let has_next = (0..n).map(|i| (i % 7 != 0) as u8 as f32).collect();
    Batch { obs, act, logp, adv, ret, obs_next, has_next }
}

fn learner() -> Option<Learner> {
    match Learner::new(true) {
        Ok(l) => Some(l),
        Err(e) => {
            eprintln!("no GPU adapter, skipping: {e}");
            None
        }
    }
}

/// Largest difference relative to the largest value.
fn rel(a: &[Tensor], b: &[Tensor]) -> f32 {
    let (mut d, mut m) = (0.0f32, 1e-12f32);
    for (x, y) in a.iter().zip(b) {
        for (p, q) in x.data.iter().zip(&y.data) {
            d = d.max((p - q).abs());
            m = m.max(p.abs());
        }
    }
    d / m
}

#[test]
fn one_gpu_step_has_the_cpu_gradients() {
    let Some(gpu) = learner() else { return };
    for caps in [0.0, 0.7] {
        let mut rng = Rng::new(5);
        let mut cpu = Agent::new(OBS_DIM, ACT_DIM, &[64, 48, 40], &mut rng);
        cpu.caps_scale = caps;
        let b = batch(700, &mut rng);
        let mut on_gpu =
            Agent { hidden: cpu.hidden.clone(), params: cpu.params.clone(), opt: clone_adam(&cpu), caps_scale: caps };
        let (mut r1, mut r2) = (Rng::new(9), Rng::new(9));
        let s1 = cpu.update(&b, 1, 4096, None, &mut r1);
        let s2 = gpu.update(&mut on_gpu, &b, 1, 4096, &mut r2).unwrap();
        // after one Adam step m = 0.1 x the clipped gradient, so this compares the gradients themselves
        let e = rel(&cpu.opt.m, &on_gpu.opt.m);
        assert!(e < 1e-4, "caps {caps}: gradients differ by {e}");
        assert!(rel(&cpu.params, &on_gpu.params) < 1e-4);
        for (a, b) in [
            (s1.pi_loss, s2.pi_loss),
            (s1.v_loss, s2.v_loss),
            (s1.approx_kl, s2.approx_kl),
            (s1.caps_time, s2.caps_time),
            (s1.caps_space, s2.caps_space),
        ] {
            assert!((a - b).abs() <= 1e-4 * a.abs().max(1e-3), "stats {s1:?} vs {s2:?}");
        }
        assert_eq!(r1.random(), r2.random(), "same random numbers used");
    }
}

#[test]
fn a_whole_gpu_update_lands_where_the_cpu_one_does() {
    let Some(gpu) = learner() else { return };
    let mut rng = Rng::new(11);
    let mut cpu = Agent::new(OBS_DIM, ACT_DIM, &[128, 128], &mut rng);
    cpu.caps_scale = 1.0;
    let b = batch(2500, &mut rng); // two full minibatches and a short one
    let mut on_gpu =
        Agent { hidden: cpu.hidden.clone(), params: cpu.params.clone(), opt: clone_adam(&cpu), caps_scale: 1.0 };
    let before = cpu.params.clone();
    let (mut r1, mut r2) = (Rng::new(3), Rng::new(3));
    cpu.update(&b, 6, 1024, None, &mut r1);
    gpu.update(&mut on_gpu, &b, 6, 1024, &mut r2).unwrap();
    assert_eq!(cpu.opt.t, on_gpu.opt.t, "same number of steps");
    // Adam turns tiny float differences in near-zero gradients into whole steps, so compare the moves
    let e = rel(&cpu.params, &on_gpu.params) / rel(&cpu.params, &before);
    eprintln!("moved-difference ratio {e}");
    assert!(e < 0.05, "GPU weights moved differently: {e}");
}

fn clone_adam(a: &Agent) -> rl_core::nn::Adam {
    let o = &a.opt;
    rl_core::nn::Adam { lr: o.lr, b1: o.b1, b2: o.b2, eps: o.eps, m: o.m.clone(), v: o.v.clone(), t: o.t }
}

/// Seconds for one update of a big brain, CPU and GPU (cargo test --release --test gpu bench -- --ignored --nocapture).
#[test]
#[ignore]
fn bench() {
    let Some(gpu) = learner() else { return };
    let mut rng = Rng::new(1);
    let mut a = Agent::new(OBS_DIM, ACT_DIM, &[256, 256], &mut rng);
    a.caps_scale = 1.0;
    let b = batch(2048, &mut rng);
    let mut g = Agent { hidden: a.hidden.clone(), params: a.params.clone(), opt: clone_adam(&a), caps_scale: 1.0 };
    let t = std::time::Instant::now();
    gpu.update(&mut g, &b, 1, 1024, &mut Rng::new(2)).unwrap();
    eprintln!("gpu 1 epoch {:.3}s on {}", t.elapsed().as_secs_f64(), gpu.name);
    let t = std::time::Instant::now();
    a.update(&b, 1, 1024, None, &mut Rng::new(2));
    eprintln!("cpu 1 epoch {:.3}s", t.elapsed().as_secs_f64());
}
