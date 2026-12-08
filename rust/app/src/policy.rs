//! A trained brain for flying on screen: policy.npz or a checkpoint, read like rocketlander/policy.py.

use rl_core::levels::Rng;
use rl_core::nn::{Tensor, forward};
use rl_core::npz::{self, Array};
use rl_core::ppo::Agent;
use rl_core::sim::{ACT_DIM, OBS_DIM};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Clone)]
pub struct Policy {
    pub weights: Vec<Tensor>, // w0, b0, w1, b1, ...
    pub critic: Option<Vec<Tensor>>,
    pub meta: Value,
}

fn tensor(a: &Array) -> Option<Tensor> {
    a.f32().map(|(s, d)| Tensor::new(s, d.to_vec()))
}

impl Policy {
    pub fn load(path: &Path) -> Result<Policy, String> {
        let d = npz::read(path).map_err(|e| e.to_string())?;
        let n = d.get("n_layers").and_then(Array::int).ok_or("n_layers missing")? as usize;
        let get = |k: String| d.get(&k).and_then(tensor).ok_or(format!("{k} missing"));
        let mut weights = vec![];
        for i in 0..n {
            weights.push(get(format!("w{i}"))?);
            weights.push(get(format!("b{i}"))?);
        }
        let meta = match d.get("meta") {
            Some(Array::Str(s)) => serde_json::from_str(s).unwrap_or(json!({})),
            _ => json!({}),
        };
        let nc = d.keys().filter(|k| k.starts_with("c_w")).count();
        let critic = (nc > 0)
            .then(|| {
                (0..nc).flat_map(|i| [get(format!("c_w{i}")), get(format!("c_b{i}"))]).collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        Ok(Policy { weights, critic, meta })
    }

    pub fn untrained(hidden: &[usize]) -> Policy {
        let agent = Agent::new(OBS_DIM, ACT_DIM, hidden, &mut Rng::new(0));
        Policy { weights: agent.actor().to_vec(), critic: None, meta: json!({"untrained": true}) }
    }

    /// Controls for several rockets in one pass through the brain, clipped to [-1, 1].
    pub fn act_many(&self, obs: &[[f32; OBS_DIM]]) -> Vec<[f64; 3]> {
        let (mu, _) = forward(&self.weights, &Tensor::new(&[obs.len(), OBS_DIM], obs.concat()));
        let c = |v: f32| v.clamp(-1.0, 1.0) as f64;
        mu.data.chunks(mu.cols()).map(|m| [c(m[0]), c(m[1]), c(m[2])]).collect()
    }

    /// The critic's guess of the reward still to come, if the brain has one.
    #[allow(dead_code)] // the Brain tab's confidence meter reads it
    pub fn value(&self, obs: &[f32; OBS_DIM]) -> Option<f32> {
        let c = self.critic.as_ref()?;
        Some(forward(c, &Tensor::new(&[1, OBS_DIM], obs.to_vec())).0.data[0])
    }

    /// Training progress from the meta (empty for an untrained brain).
    pub fn trained_meta(&self) -> Option<&Value> {
        (!self.meta["untrained"].as_bool().unwrap_or(false) && self.meta.is_object()).then_some(&self.meta)
    }
}
