//! The brain folder, kept file-for-file compatible with the Python app (trainer.py):
//! policy.npz, state.npz, progress.json, shape.json, checkpoints/ckpt_<steps>.npz, training.lock.

use crate::files;
use crate::npz::{self, Array, Npz};
use crate::ppo::DEFAULT_HIDDEN;
use crate::sim::{ACT_DIM, NEW_INPUTS, OBS_DIM};
use std::path::{Path, PathBuf};

fn pad_rows(a: &Array) -> Array {
    let Array::F32(s, d) = a else { return a.clone() };
    let mut d = d.clone();
    let cols: usize = s[1..].iter().product();
    d.resize(OBS_DIM * cols, 0.0);
    let mut s = s.clone();
    s[0] = OBS_DIM;
    Array::F32(s, d)
}

fn pad_cols(a: &Array) -> Array {
    let Array::F32(s, d) = a else { return a.clone() };
    let cols = *s.last().unwrap();
    let rows = d.len() / cols;
    let mut out = Vec::with_capacity(rows * ACT_DIM);
    for r in 0..rows {
        out.extend_from_slice(&d[r * cols..(r + 1) * cols]);
        out.extend(std::iter::repeat_n(0.0, ACT_DIM - cols));
    }
    let mut s = s.clone();
    *s.last_mut().unwrap() = ACT_DIM;
    Array::F32(s, out)
}

fn rows_of(a: Option<&Array>) -> Option<usize> {
    a.and_then(Array::f32).map(|(s, _)| s[0])
}

fn n_layers(pol: &Npz) -> std::io::Result<usize> {
    pol.get("n_layers")
        .and_then(Array::int)
        .map(|n| n as usize)
        .ok_or_else(|| std::io::Error::other("n_layers missing"))
}

/// If an update changed the sensors, move the old brain aside instead of crashing on it; upgrade older brains.
pub fn check_brain(dir: &Path) -> std::io::Result<bool> {
    let path = dir.join("policy.npz");
    if !files::exists(&path) {
        return Ok(true);
    }
    let ok = match npz::read(&path) {
        Ok(pol) => rows_of(pol.get("w0")).is_some_and(|r| (OBS_DIM - NEW_INPUTS..=OBS_DIM).contains(&r)),
        Err(_) => false,
    };
    if !ok {
        let secs = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let mut old = dir.as_os_str().to_owned();
        old.push(format!("-old-{secs}"));
        files::rename(dir, &PathBuf::from(old))?;
        files::create_dir_all(&dir.join("checkpoints"))?;
    } else {
        add_inputs(dir)?;
        add_side_thrusters(dir)?;
    }
    Ok(ok)
}

/// Brains from before 0.8.8 or 0.9 lack some of the last NEW_INPUTS inputs: give them zero weights so they fly
/// exactly as before (the brain, its learning state and its checkpoints).
pub fn add_inputs(dir: &Path) -> std::io::Result<bool> {
    let path = dir.join("policy.npz");
    let mut pol = npz::read(&path)?;
    if rows_of(pol.get("w0")) == Some(OBS_DIM) {
        return Ok(false);
    }
    pol.insert("w0".into(), pad_rows(&pol["w0"]));
    let state = dir.join("state.npz");
    if files::exists(&state) {
        let mut st = npz::read(&state)?;
        let critic = 2 * n_layers(&pol)?; // first critic weight comes right after the actor's
        for key in ["p", "m", "v"] {
            for i in [0, critic] {
                let k = format!("{key}{i}");
                st.insert(k.clone(), pad_rows(&st[&k]));
            }
        }
        npz::write(&state, &st)?;
    }
    for p in checkpoints(dir) {
        let mut c = npz::read(&p)?;
        if rows_of(c.get("w0")).is_some_and(|r| r < OBS_DIM) {
            c.insert("w0".into(), pad_rows(&c["w0"]));
            npz::write(&p, &c)?;
        }
    }
    npz::write(&path, &pol)?;
    Ok(true)
}

/// Brains from before the side thrusters have 2 outputs: give them a third that starts switched off.
pub fn add_side_thrusters(dir: &Path) -> std::io::Result<bool> {
    let path = dir.join("policy.npz");
    let mut pol = npz::read(&path)?;
    let last = n_layers(&pol)? - 1;
    let (wk, bk) = (format!("w{last}"), format!("b{last}"));
    if pol[&wk].f32().is_some_and(|(s, _)| s[1] >= ACT_DIM) {
        return Ok(false);
    }
    pol.insert(wk.clone(), pad_cols(&pol[&wk]));
    pol.insert(bk.clone(), pad_cols(&pol[&bk]));
    let state = dir.join("state.npz");
    if files::exists(&state) {
        let mut st = npz::read(&state)?;
        let n_actor = 2 * (last + 1);
        let log_std = 4 * (last + 1); // actor, critic, then log_std (Agent.params order)
        for key in ["p", "m", "v"] {
            for i in [n_actor - 2, n_actor - 1, log_std] {
                let k = format!("{key}{i}");
                st.insert(k.clone(), pad_cols(&st[&k]));
            }
        }
        if let Some(Array::F32(_, d)) = st.get_mut(&format!("p{log_std}")) {
            d[ACT_DIM - 1..].fill(-0.5); // same starting noise PPO gives a new output
        }
        npz::write(&state, &st)?;
    }
    npz::write(&path, &pol)?;
    Ok(true)
}

/// Hidden layer sizes of this brain (chosen in the Brain tab).
pub fn brain_shape(dir: &Path) -> Vec<usize> {
    let read = || -> Option<Vec<usize>> {
        let v: serde_json::Value = serde_json::from_str(&files::read_to_string(&dir.join("shape.json")).ok()?).ok()?;
        let h: Vec<usize> =
            v["hidden"].as_array()?.iter().map(|n| n.as_u64().map(|n| n as usize)).collect::<Option<_>>()?;
        ((1..=4).contains(&h.len()) && h.iter().all(|n| (8..=1024).contains(n))).then_some(h)
    };
    read().unwrap_or(DEFAULT_HIDDEN.to_vec())
}

pub fn save_shape(dir: &Path, hidden: &[usize]) -> std::io::Result<()> {
    files::write(&dir.join("shape.json"), serde_json::json!({ "hidden": hidden }).to_string().as_bytes())
}

pub fn reset_brain(dir: &Path) {
    for name in ["state.npz", "progress.json", "policy.npz"] {
        let _ = files::remove_file(&dir.join(name));
    }
    for p in checkpoints(dir) {
        let _ = files::remove_file(&p);
    }
}

/// The brain's saved checkpoints, oldest first.
pub fn checkpoints(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = files::list(&dir.join("checkpoints"))
        .into_iter()
        .filter(|p| p.extension().is_some_and(|x| x == "npz"))
        .collect();
    v.sort();
    v
}

#[cfg(not(target_arch = "wasm32"))]
pub type Lock = std::fs::File;
#[cfg(target_arch = "wasm32")]
pub type Lock = (); // a browser tab has one trainer

/// OS file lock so two trainers can't overwrite the same brain. Freed automatically if the process dies.
#[cfg(not(target_arch = "wasm32"))]
/// None only when another program holds it. Windows can only lock a file opened for reading or writing (an
/// append-only handle fails with "access denied", which looked like another trainer), so open it read-write.
pub fn take_lock(dir: &Path) -> Option<Lock> {
    let f = std::fs::File::options()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(dir.join("training.lock"))
        .ok()?;
    match f.try_lock() {
        Err(std::fs::TryLockError::WouldBlock) => None,
        _ => Some(f), // locked, or a file system that can't lock: train anyway
    }
}
#[cfg(target_arch = "wasm32")]
pub fn take_lock(_: &Path) -> Option<Lock> {
    Some(())
}

/// JSON written next to the file and swapped in, like backend.save_json.
pub fn save_json(path: &Path, v: &serde_json::Value) -> std::io::Result<()> {
    files::write_atomic(path, v.to_string().as_bytes())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    #[test]
    fn only_one_trainer_gets_the_lock() {
        let dir = std::env::temp_dir().join(format!("rl-lock-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let first = super::take_lock(&dir);
        assert!(first.is_some(), "a free brain must lock");
        assert!(super::take_lock(&dir).is_none(), "a second trainer must be refused");
        drop(first);
        assert!(super::take_lock(&dir).is_some(), "freed when the first one stops");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
