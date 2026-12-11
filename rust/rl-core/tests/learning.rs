//! PPO maths against Python, from rust/fixtures/learn.npz (written by legacy/tools/record_parity.py).

use rl_core::levels::Rng;
use rl_core::nn::{Tensor, forward};
use rl_core::npz::{self, Npz};
use rl_core::ppo::{Agent, Caps, gae};
use std::path::PathBuf;

fn fixture() -> Npz {
    let dir = std::env::var("RL_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures"));
    let path = dir.join("learn.npz");
    assert!(path.exists(), "no {path:?}: run `python legacy/tools/record_parity.py` from the repo root");
    npz::read(&path).unwrap()
}

fn t(d: &Npz, k: &str) -> Tensor {
    let (s, v) = d[k].f32().unwrap_or_else(|| panic!("{k} is not float32"));
    Tensor::new(s, v.to_vec())
}

/// Largest difference relative to the array's own scale (float32 sums run in a different order than numpy's BLAS).
fn close(name: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) / scale;
    assert!(worst <= tol, "{name}: off by {worst:e} of its scale {scale:e}");
}

fn agent(d: &Npz) -> Agent {
    let mut a = Agent::new(56, 3, &[32, 24], &mut Rng::new(0));
    for (i, p) in a.params.iter_mut().enumerate() {
        *p = t(d, &format!("p{i}"));
    }
    a
}

#[test]
fn forward_logp_and_value_match() {
    let d = fixture();
    let a = agent(&d);
    let (mu, _) = forward(a.actor(), &t(&d, "obs"));
    close("mu", &mu.data, &t(&d, "mu").data, 1e-5);
    close("value", &a.value(&t(&d, "obs")), &t(&d, "value").data, 1e-5);
    close("logp", &a.log_prob(&t(&d, "act"), &mu), &t(&d, "logp").data, 1e-5);
}

#[test]
fn gradients_match_with_and_without_smoothness() {
    let d = fixture();
    let a = agent(&d);
    let (obs, act) = (t(&d, "obs"), t(&d, "act"));
    let (old, adv, ret) = (t(&d, "old_logp").data, t(&d, "adv").data, t(&d, "ret").data);
    let (on, hn, noise) = (t(&d, "obs_next"), t(&d, "has_next").data, t(&d, "noise"));
    let caps = Caps { obs_next: &on, has_next: &hn, noise: &noise, scale: 0.7 };
    let (grads, s) = a.losses_and_grads(&obs, &act, &old, &adv, &ret, 0.2, Some(caps));
    for (i, g) in grads.iter().enumerate() {
        close(&format!("grad {i}"), &g.data, &t(&d, &format!("g{i}")).data, 2e-5);
    }
    let want = t(&d, "stats").data;
    let got = [s.pi_loss, s.v_loss, s.caps_time, s.caps_space, s.clip_frac, s.approx_kl];
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((*g as f32 - w).abs() <= 1e-4 * (1.0 + w.abs()), "stat {k}: {g} vs {w}");
    }
    // the same, split over threads by rows (300 rows -> 2 parts)
    let caps = Caps { obs_next: &on, has_next: &hn, noise: &noise, scale: 0.7 };
    let (par, ps) = a.losses_and_grads_par(&obs, &act, &old, &adv, &ret, 0.2, Some(caps));
    for (i, g) in par.iter().enumerate() {
        close(&format!("threaded grad {i}"), &g.data, &t(&d, &format!("g{i}")).data, 2e-5);
    }
    assert!((ps.approx_kl - s.approx_kl).abs() < 1e-6 && (ps.caps_time - s.caps_time).abs() < 1e-6);
    let (plain, _) = a.losses_and_grads(&obs, &act, &old, &adv, &ret, 0.2, None);
    for (i, g) in plain.iter().enumerate() {
        close(&format!("plain grad {i}"), &g.data, &t(&d, &format!("plain{i}")).data, 2e-5);
    }
}

#[test]
fn clipped_adam_steps_match() {
    let d = fixture();
    let mut a = agent(&d);
    let (obs, act) = (t(&d, "obs"), t(&d, "act"));
    let (on, hn, noise) = (t(&d, "obs_next"), t(&d, "has_next").data, t(&d, "noise"));
    let caps = Caps { obs_next: &on, has_next: &hn, noise: &noise, scale: 0.7 };
    let (grads, _) = a.losses_and_grads(
        &obs,
        &act,
        &t(&d, "old_logp").data,
        &t(&d, "adv").data,
        &t(&d, "ret").data,
        0.2,
        Some(caps),
    );
    for step in [1, 2] {
        let g = grads.iter().map(|g| g.map(|v| v * (step as f32 * 0.7))).collect();
        a.apply(g, 0.5);
        for (i, p) in a.params.iter().enumerate() {
            // Adam divides by sqrt(v): a gradient near zero turns small differences into whole steps of size lr
            let want = t(&d, &format!("after{step}_{i}"));
            let worst = p.data.iter().zip(&want.data).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(worst <= 1e-6, "step {step} param {i}: off by {worst:e}");
        }
    }
}

#[test]
fn gae_matches() {
    let d = fixture();
    let rows = |k: &str| {
        let x = t(&d, k);
        (0..x.rows()).map(|r| x.row(r).to_vec()).collect::<Vec<_>>()
    };
    let (adv, ret) = gae(&rows("gae_rew"), &rows("gae_val"), &rows("gae_done"), &t(&d, "gae_last").data);
    close("gae adv", &adv.concat(), &t(&d, "gae_adv").data, 1e-6);
    close("gae ret", &ret.concat(), &t(&d, "gae_ret").data, 1e-6);
}
