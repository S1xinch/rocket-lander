//! Brain folders written by the Python app must load, upgrade and save the same way here.
//! Fixtures come from legacy/tools/record_parity.py (record_brains).

use rl_core::brain::check_brain;
use rl_core::npz::{self, Array};
use rl_core::trainer::{Options, Trainer};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/brains").join(name)
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            copy_dir(&p, &to.join(e.file_name()));
        } else {
            std::fs::copy(&p, to.join(e.file_name())).unwrap();
        }
    }
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rl-brain-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn assert_same(a: &Path, b: &Path) {
    let (x, y) = (npz::read(a).unwrap(), npz::read(b).unwrap());
    assert_eq!(x.keys().collect::<Vec<_>>(), y.keys().collect::<Vec<_>>(), "{a:?}");
    for (k, v) in &x {
        match (v, &y[k]) {
            (Array::F32(s1, d1), Array::F32(s2, d2)) => {
                assert_eq!(s1, s2, "{a:?} {k}");
                assert_eq!(d1, d2, "{a:?} {k}");
            }
            (v1, v2) => assert_eq!(format!("{v1:?}"), format!("{v2:?}"), "{a:?} {k}"),
        }
    }
}

#[test]
fn old_brain_upgrades_like_python() {
    let dir = scratch("old");
    copy_dir(&fixture("old"), &dir);
    assert!(check_brain(&dir).unwrap());
    let want = fixture("old_upgraded");
    assert_same(&dir.join("policy.npz"), &want.join("policy.npz"));
    assert_same(&dir.join("state.npz"), &want.join("state.npz"));
    for e in std::fs::read_dir(want.join("checkpoints")).unwrap().flatten() {
        assert_same(&dir.join("checkpoints").join(e.file_name()), &e.path());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn python_brain_loads_trains_and_saves() {
    let dir = scratch("trained");
    copy_dir(&fixture("trained"), &dir);
    let before: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("progress.json")).unwrap()).unwrap();
    let mut tr = Trainer::new(&dir, Some(1), Some(7), Options::default(), Box::new(|_| {})).unwrap();
    // the weights came from Python's state.npz, and policy.npz holds the same actor
    let pol = npz::read(&dir.join("policy.npz")).unwrap();
    for (i, p) in tr.agent.actor().iter().enumerate() {
        let (s, d) = pol[&format!("{}{}", ["w", "b"][i % 2], i / 2)].f32().unwrap();
        assert_eq!((s, d), (&p.shape[..], &p.data[..]));
    }
    assert_eq!(tr.progress["timesteps"], before["timesteps"]);
    tr.start_workers().unwrap();
    assert!(rl_core::brain::take_lock(&dir).is_none(), "a second trainer on the same folder must be refused");
    tr.iterate().unwrap();
    tr.save().unwrap();
    tr.stop_workers();
    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("progress.json")).unwrap()).unwrap();
    assert_eq!(after["timesteps"].as_u64().unwrap(), before["timesteps"].as_u64().unwrap() + 64 * 128);
    assert_eq!(after["updates"].as_u64().unwrap(), before["updates"].as_u64().unwrap() + 1);
    // reloads in a fresh trainer with the same weights
    let tr2 = Trainer::new(&dir, Some(1), Some(8), Options::default(), Box::new(|_| {})).unwrap();
    assert_eq!(tr2.agent.params[0].data, tr.agent.params[0].data);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn guard_stops_putting_back_a_brain_that_only_had_a_lucky_test() {
    let dir = scratch("guard");
    let mut tr = Trainer::new(&dir, Some(1), Some(1), Options::default(), Box::new(|_| {})).unwrap();
    tr.judge(0.55); // a fluke 55%: remembered as the last good brain
    let lucky = tr.agent.params[0].data.clone();
    for _ in 0..rl_core::trainer::GIVE_UP {
        tr.agent.params[0].data.iter_mut().for_each(|v| *v += 1.0);
        tr.judge(0.0); // put back
        assert_eq!(tr.agent.params[0].data, lucky);
    }
    tr.agent.params[0].data.iter_mut().for_each(|v| *v += 1.0);
    let new = tr.agent.params[0].data.clone();
    tr.judge(0.0); // put back GIVE_UP times in a row: keep the new brain
    assert_eq!(tr.agent.params[0].data, new);
    assert_eq!((tr.good.as_ref().unwrap().1, tr.put_backs), (0.0, 0));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn es_and_sac_train_the_same_brain_and_sac_keeps_its_critics() {
    let dir = scratch("methods");
    let opts = |m: &str| Options::from_json(&serde_json::json!({ "method": m })).unwrap();
    let mut es = Trainer::new(&dir, None, Some(1), opts("es"), Box::new(|_| {})).unwrap();
    assert_eq!((es.n_workers, es.rockets(), es.window), (1, 256, 150));
    es.start_workers().unwrap();
    let before = es.agent.params[0].data.clone();
    es.iterate().unwrap();
    assert_ne!(es.agent.params[0].data, before, "an ES generation moves the brain");
    assert!(es.progress["episodes"].as_u64().unwrap() <= 32, "only the un-nudged rockets count");
    es.save().unwrap();
    es.stop_workers();
    let trained = es.agent.params[0].data.clone();

    // SAC takes over a brain another method trained: its critics learn first
    let logs = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let l = logs.clone();
    let mut sac = Trainer::new(&dir, None, Some(2), opts("sac"), Box::new(move |m| l.lock().unwrap().push(m))).unwrap();
    assert_eq!(sac.agent.params[0].data, trained);
    assert!(sac.sac.as_ref().unwrap().hold > 0);
    assert!(logs.lock().unwrap().iter().any(|m| m.contains("SAC is taking over")));
    sac.start_workers().unwrap();
    sac.iterate().unwrap();
    sac.save().unwrap();
    sac.stop_workers();
    assert!(dir.join("sac.npz").exists());
    // saved at the brain's current steps, so the next SAC run trusts its critics straight away
    let again = Trainer::new(&dir, None, Some(3), opts("sac"), Box::new(|_| {})).unwrap();
    assert_eq!(again.sac.as_ref().unwrap().hold, 0);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn growing_a_brain_keeps_what_it_learned_and_shrinking_starts_fresh() {
    use rl_core::brain::brain_shape;
    use rl_core::nn::{Tensor, forward};
    use rl_core::sim::OBS_DIM;
    use rl_core::trainer::resize_brain;
    let dir = scratch("resize");
    copy_dir(&fixture("trained"), &dir);
    let actor = |d: &Path| -> Vec<Tensor> {
        let p = npz::read(&d.join("policy.npz")).unwrap();
        let n = p.keys().filter(|k| k.starts_with('w')).count();
        (0..n)
            .flat_map(|i| [format!("w{i}"), format!("b{i}")])
            .map(|k| {
                let (s, v) = p[&k].f32().unwrap();
                Tensor::new(s, v.to_vec())
            })
            .collect()
    };
    let obs = Tensor::new(&[4, OBS_DIM], (0..4 * OBS_DIM).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect());
    let before = forward(&actor(&dir), &obs).0;
    let old = brain_shape(&dir);
    let bigger: Vec<usize> = old.iter().map(|w| w * 2).chain([old[old.len() - 1] * 2]).collect();
    assert_eq!(resize_brain(&dir, &bigger, 1).unwrap(), "grown");
    assert_eq!(brain_shape(&dir), bigger);
    let after = forward(&actor(&dir), &obs).0;
    let worst = before.data.iter().zip(&after.data).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst < 0.05, "grown brain acts differently by {worst}");
    assert_eq!(resize_brain(&dir, &bigger, 1).unwrap(), "same");
    assert_eq!(resize_brain(&dir, &[32], 1).unwrap(), "reset");
    assert!(!dir.join("policy.npz").exists() && brain_shape(&dir) == [32]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn options_survive_a_trip_through_json() {
    use rl_core::levels::make_level;
    use rl_core::sim::Cfg;
    use rl_core::trainer::Method;
    let cfg = Cfg { map: 1.5, max_steps: 900, surprises: true, failures: true, random_spawn: true };
    let mut lv = make_level(6, &mut rl_core::levels::Rng::new(3), &cfg);
    lv.checkpoint = Some((4.0, 30.0));
    lv.name = "My level".into();
    let o =
        Options { cfg, method: Method::Sac, focus_level: 4, sandbox: Some(lv), device: rl_core::trainer::Device::Gpu };
    let back = Options::from_json(&o.to_json()).unwrap();
    assert_eq!((back.cfg, back.method, back.focus_level), (o.cfg, o.method, o.focus_level));
    assert_eq!(back.sandbox, o.sandbox);
    assert!(Options::from_json(&Options::default().to_json()).unwrap().sandbox.is_none());
}
