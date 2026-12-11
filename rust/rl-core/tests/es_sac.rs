//! ES's update and one SAC learning step against Python, from rust/fixtures/es_sac.npz (legacy/tools/record_parity.py).

use rl_core::es;
use rl_core::levels::Rng;
use rl_core::nn::Tensor;
use rl_core::npz::{self, Array, Npz};
use rl_core::ppo::Agent;
use rl_core::sac::{CPU_SETUP, Sac, Setup};
use std::path::PathBuf;

fn fixture() -> Npz {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/es_sac.npz");
    assert!(path.exists(), "no {path:?}: run `python legacy/tools/record_parity.py` from the repo root");
    npz::read(&path).unwrap()
}

fn t(d: &Npz, k: &str) -> Tensor {
    let (s, v) = d[k].f32().unwrap_or_else(|| panic!("{k} is not float32"));
    Tensor::new(if s.is_empty() { &[1] } else { s }, v.to_vec())
}

fn close(name: &str, a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) / scale;
    assert!(worst <= tol, "{name}: off by {worst:e} of its scale {scale:e}");
}

#[test]
fn es_update_matches() {
    let d = fixture();
    let params: Vec<Tensor> = (0..6).map(|i| t(&d, &format!("es_p{i}"))).collect();
    let eps: Vec<Vec<f32>> = (0..6).map(|i| t(&d, &format!("es_eps{i}")).data).collect();
    let g = es::grads(&params, &eps, &t(&d, "es_ret").data);
    for (i, gi) in g.iter().enumerate() {
        close(&format!("es grad {i}"), &gi.data, &t(&d, &format!("es_g{i}")).data, 1e-6);
    }
}

#[test]
fn sac_learning_step_matches() {
    let d = fixture();
    let mut agent = Agent::new(56, 3, &[32, 24], &mut Rng::new(0));
    let setup = Setup { memory: 64, batch: 20, updates: 1, ..CPU_SETUP };
    let mut sac = Sac::new(&agent, Rng::new(0), setup, 2);
    let set = |agent: &mut Agent, sac: &mut Sac, tag: &str| {
        for (i, p) in agent.params.iter_mut().take(6).enumerate() {
            *p = t(&d, &format!("sac_{tag}_actor{i}"));
        }
        for k in 0..4 {
            let net = if k < 2 { &mut sac.q[k] } else { &mut sac.q_slow[k - 2] };
            for (i, p) in net.iter_mut().enumerate() {
                *p = t(&d, &format!("sac_{tag}_q{k}_{i}"));
            }
        }
        sac.log_std = t(&d, &format!("sac_{tag}_log_std"));
        sac.log_alpha = t(&d, &format!("sac_{tag}_log_alpha"));
    };
    set(&mut agent, &mut sac, "before");
    sac.anchor = Some((0..6).map(|i| t(&d, &format!("sac_anchor{i}"))).collect());
    (sac.actor_wait, sac.hold) = (0, 1234);
    sac.remember(
        &t(&d, "sac_obs"),
        &t(&d, "sac_act"),
        &t(&d, "sac_rew").data,
        &t(&d, "sac_nxt"),
        &t(&d, "sac_done").data,
    );
    let Array::I64(_, idx) = &d["sac_idx"] else { panic!("sac_idx") };
    let idx: Vec<usize> = idx.iter().map(|&i| i as usize).collect();
    let stats = sac.learn_on(&mut agent, &idx, &t(&d, "sac_noise_next"), &t(&d, "sac_noise"));

    let want = t(&d, "sac_stats").data;
    let got = [stats.q_loss, stats.q, stats.alpha, stats.entropy];
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((*g as f32 - w).abs() <= 1e-4 * (1.0 + w.abs()), "stat {k}: {g} vs {w}");
    }
    let mut want_agent = Agent::new(56, 3, &[32, 24], &mut Rng::new(0));
    let mut want_sac = Sac::new(&want_agent, Rng::new(0), setup, 2);
    set(&mut want_agent, &mut want_sac, "after");
    for i in 0..6 {
        close(&format!("actor {i}"), &agent.params[i].data, &want_agent.params[i].data, 1e-5);
    }
    for k in 0..2 {
        for i in 0..6 {
            close(&format!("q{k} {i}"), &sac.q[k][i].data, &want_sac.q[k][i].data, 1e-5);
            close(&format!("slow q{k} {i}"), &sac.q_slow[k][i].data, &want_sac.q_slow[k][i].data, 1e-5);
        }
    }
    close("log_std", &sac.log_std.data, &want_sac.log_std.data, 1e-5);
    close("log_alpha", &sac.log_alpha.data, &want_sac.log_alpha.data, 1e-5);
}
