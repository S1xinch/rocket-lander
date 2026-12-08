//! PPO (Proximal Policy Optimization), ported from rocketlander/ppo.py.
//! actor: sensors -> mean controls, plus a learned noise level; critic: sensors -> how good this moment looks.

use crate::levels::Rng;
use crate::nn::{Adam, Tensor, backward, forward, init_mlp};
use crate::npz::{self, Array, Npz};
use std::path::Path;

pub const GAMMA: f64 = 0.995;
// CAPS (Conditioning for Action Policy Smoothness): small penalties that teach smooth control
pub const CAPS_TIME: f64 = 0.05;
pub const CAPS_SPACE: f64 = 0.05;
pub const CAPS_NOISE: f64 = 0.05;
pub const DEFAULT_HIDDEN: [usize; 2] = [128, 128];
const LOG_2PI: f64 = 1.8378770664093453; // float(np.log(2 * np.pi))

/// One learning round's flights, flattened to rows.
pub struct Batch {
    pub obs: Tensor,
    pub act: Tensor,
    pub logp: Vec<f32>,
    pub adv: Vec<f32>,
    pub ret: Vec<f32>,
    pub obs_next: Tensor,
    pub has_next: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub pi_loss: f64,
    pub v_loss: f64,
    pub caps_time: f64,
    pub caps_space: f64,
    pub clip_frac: f64,
    pub approx_kl: f64,
}

/// What losses_and_grads needs for the smoothness penalties.
pub struct Caps<'a> {
    pub obs_next: &'a Tensor,
    pub has_next: &'a [f32],
    pub noise: &'a Tensor,
    pub scale: f64,
}

fn mean(v: impl Iterator<Item = f32>) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for x in v {
        s += x as f64;
        n += 1;
    }
    s / n.max(1) as f64
}

pub struct Agent {
    pub hidden: Vec<usize>,
    pub params: Vec<Tensor>, // actor weights, critic weights, then log_std (Agent.all_params order)
    pub opt: Adam,
    pub caps_scale: f64, // smoothness weight; the trainer turns it up once the rocket can land
}

impl Agent {
    pub fn new(obs_dim: usize, act_dim: usize, hidden: &[usize], rng: &mut Rng) -> Self {
        let sizes = |out| [&[obs_dim][..], hidden, &[out]].concat();
        let mut params = init_mlp(&sizes(act_dim), rng, 0.01);
        params.extend(init_mlp(&sizes(1), rng, 1.0));
        params.push(Tensor::new(&[act_dim], vec![-0.5; act_dim]));
        let opt = Adam::new(&params, 3e-4);
        Agent { hidden: hidden.to_vec(), params, opt, caps_scale: 0.0 }
    }

    pub fn n_actor(&self) -> usize {
        2 * (self.hidden.len() + 1)
    }
    pub fn actor(&self) -> &[Tensor] {
        &self.params[..self.n_actor()]
    }
    pub fn critic(&self) -> &[Tensor] {
        &self.params[self.n_actor()..2 * self.n_actor()]
    }
    pub fn log_std(&self) -> &[f32] {
        &self.params[2 * self.n_actor()].data
    }

    pub fn value(&self, obs: &Tensor) -> Vec<f32> {
        forward(self.critic(), obs).0.data
    }

    pub fn log_prob(&self, a: &Tensor, mu: &Tensor) -> Vec<f32> {
        let ls = self.log_std();
        let n = ls.len();
        let ls_sum: f32 = ls.iter().sum();
        let c = (0.5 * n as f64 * LOG_2PI) as f32;
        (0..a.rows())
            .map(|r| {
                let z2: f32 = (0..n).map(|k| ((a.row(r)[k] - mu.row(r)[k]) / ls[k].exp()).powi(2)).sum();
                -0.5 * z2 - ls_sum - c
            })
            .collect()
    }

    /// Controls with exploring noise, their log-probability, and the critic's value.
    pub fn act(&self, obs: &Tensor, rng: &mut Rng) -> (Tensor, Vec<f32>, Vec<f32>) {
        let (mu, _) = forward(self.actor(), obs);
        let (a, logp) = self.sample(&mu, rng);
        (a, logp, self.value(obs))
    }

    /// Controls with exploring noise around the mean controls `mu`, and their log-probability.
    pub fn sample(&self, mu: &Tensor, rng: &mut Rng) -> (Tensor, Vec<f32>) {
        let std: Vec<f32> = self.log_std().iter().map(|l| l.exp()).collect();
        let n = std.len();
        let mut a = mu.clone();
        for (i, v) in a.data.iter_mut().enumerate() {
            *v += std[i % n] * rng.normal() as f32;
        }
        let logp = self.log_prob(&a, mu);
        (a, logp)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn losses_and_grads(
        &self,
        obs: &Tensor,
        act: &Tensor,
        old_logp: &[f32],
        adv: &[f32],
        ret: &[f32],
        clip: f64,
        caps: Option<Caps>,
    ) -> (Vec<Tensor>, Stats) {
        let (vf_coef, ent_coef) = (0.5f32, 0.0f32);
        let b = obs.rows();
        let bf = b as f32;
        let (mu, a_acts) = forward(self.actor(), obs);
        let ls = self.log_std();
        let n = ls.len();
        let std: Vec<f32> = ls.iter().map(|l| l.exp()).collect();
        let logp = self.log_prob(act, &mu);
        let ratio: Vec<f32> = logp.iter().zip(old_logp).map(|(l, o)| (l - o).exp()).collect();
        let (lo, hi) = ((1.0 - clip) as f32, (1.0 + clip) as f32);
        let mut d_mu = Tensor::zeros(&[b, n]);
        let mut d_logstd = vec![0.0f32; n];
        let mut mins = Vec::with_capacity(b);
        for r in 0..b {
            let s1 = ratio[r] * adv[r];
            let s2 = ratio[r].clamp(lo, hi) * adv[r];
            mins.push(s1.min(s2));
            // gradient of the clipped objective w.r.t. logp: only where the unclipped term is the minimum
            let use_ = if s1 <= s2 { 1.0f32 } else { 0.0 };
            let d_logp = -(use_ * adv[r] * ratio[r]) / bf;
            for k in 0..n {
                let z = (act.row(r)[k] - mu.row(r)[k]) / std[k];
                d_mu.data[r * n + k] = d_logp * z / std[k];
                d_logstd[k] += d_logp * (z * z - 1.0);
            }
        }
        for d in d_logstd.iter_mut() {
            *d -= ent_coef;
        }
        let mut a_grads = backward(self.actor(), &a_acts, &d_mu);
        let (mut caps_t, mut caps_s) = (0.0, 0.0);
        if let Some(c) = caps.filter(|c| c.scale > 0.0) {
            let (ct, cs) = (CAPS_TIME * c.scale, CAPS_SPACE * c.scale);
            // temporal: mean controls now vs next step (only where the episode carries on)
            let (mu_n, n_acts) = forward(self.actor(), c.obs_next);
            let mut diff = mu.zip(&mu_n, |a, b| a - b);
            for (i, v) in diff.data.iter_mut().enumerate() {
                *v *= c.has_next[i / n];
            }
            caps_t = ct * mean((0..b).map(|r| diff.row(r).iter().map(|d| d * d).sum::<f32>()));
            let g = diff.map(|d| (2.0 * ct) as f32 * d / bf);
            // spatial: mean controls for a slightly nudged copy of the same situation
            let (mu_s, s_acts) = forward(self.actor(), &obs.zip(c.noise, |a, b| a + b));
            let diff_s = mu_s.zip(&mu, |a, b| a - b);
            caps_s = cs * mean((0..b).map(|r| diff_s.row(r).iter().map(|d| d * d).sum::<f32>()));
            let g_s = diff_s.map(|d| (2.0 * cs) as f32 * d / bf);
            for extra in [
                backward(self.actor(), &a_acts, &g.zip(&g_s, |a, b| a - b)),
                backward(self.actor(), &n_acts, &g.map(|v| -v)),
                backward(self.actor(), &s_acts, &g_s),
            ] {
                for (x, y) in a_grads.iter_mut().zip(&extra) {
                    *x = x.zip(y, |a, b| a + b);
                }
            }
        }
        let (v, c_acts) = forward(self.critic(), obs);
        let v_loss = 0.5 * mean(v.data.iter().zip(ret).map(|(v, r)| (v - r) * (v - r)));
        let gv = Tensor::new(&[b, 1], v.data.iter().zip(ret).map(|(v, r)| vf_coef * (v - r) / bf).collect());
        let c_grads = backward(self.critic(), &c_acts, &gv);
        let stats = Stats {
            pi_loss: -mean(mins.into_iter()),
            v_loss,
            caps_time: caps_t,
            caps_space: caps_s,
            clip_frac: mean(ratio.iter().map(|r| ((r - 1.0).abs() > clip as f32) as i32 as f32)),
            approx_kl: mean(ratio.iter().map(|r| (r - 1.0) - r.ln())),
        };
        let mut grads = a_grads;
        grads.extend(c_grads);
        grads.push(Tensor::new(&[n], d_logstd));
        (grads, stats)
    }

    /// losses_and_grads split over the CPU cores by rows: every term is a mean over rows, so each part's gradient,
    /// weighted by its share of the rows, sums to the whole. Only the order of float additions differs.
    #[allow(clippy::too_many_arguments)]
    pub fn losses_and_grads_par(
        &self,
        obs: &Tensor,
        act: &Tensor,
        old_logp: &[f32],
        adv: &[f32],
        ret: &[f32],
        clip: f64,
        caps: Option<Caps>,
    ) -> (Vec<Tensor>, Stats) {
        let b = obs.rows();
        let parts = std::thread::available_parallelism().map_or(1, |n| n.get()).min(b / 128).max(1);
        if parts == 1 {
            return self.losses_and_grads(obs, act, old_logp, adv, ret, clip, caps);
        }
        let rows = |t: &Tensor, r: std::ops::Range<usize>| {
            let c = t.cols();
            Tensor::new(&[r.len(), c], t.data[r.start * c..r.end * c].to_vec())
        };
        let results: Vec<(Vec<Tensor>, Stats, f32)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..parts)
                .map(|k| {
                    let r = k * b / parts..(k + 1) * b / parts;
                    let caps = caps.as_ref();
                    sc.spawn(move || {
                        let (o, a) = (rows(obs, r.clone()), rows(act, r.clone()));
                        let cp = caps.map(|c| (rows(c.obs_next, r.clone()), rows(c.noise, r.clone()), c.scale));
                        let c = cp.as_ref().map(|(on, nz, sc)| Caps {
                            obs_next: on,
                            has_next: &caps.unwrap().has_next[r.clone()],
                            noise: nz,
                            scale: *sc,
                        });
                        let (g, s) = self.losses_and_grads(
                            &o,
                            &a,
                            &old_logp[r.clone()],
                            &adv[r.clone()],
                            &ret[r.clone()],
                            clip,
                            c,
                        );
                        (g, s, r.len() as f32 / b as f32)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut grads: Vec<Tensor> = results[0].0.iter().map(|g| Tensor::zeros(&g.shape)).collect();
        let mut st = Stats::default();
        for (g, s, w) in &results {
            for (acc, x) in grads.iter_mut().zip(g) {
                acc.data.iter_mut().zip(&x.data).for_each(|(a, v)| *a += w * v);
            }
            let w = *w as f64;
            st.pi_loss += w * s.pi_loss;
            st.v_loss += w * s.v_loss;
            st.caps_time += w * s.caps_time;
            st.caps_space += w * s.caps_space;
            st.clip_frac += w * s.clip_frac;
            st.approx_kl += w * s.approx_kl;
        }
        (grads, st)
    }

    /// Clip the whole gradient to norm max_grad, then take an Adam step.
    pub fn apply(&mut self, mut grads: Vec<Tensor>, max_grad: f64) {
        let sq: f32 = grads.iter().map(|g| g.data.iter().map(|v| v * v).sum::<f32>()).sum();
        let norm = sq.sqrt() as f64;
        if norm > max_grad {
            let k = (max_grad / norm) as f32;
            for g in grads.iter_mut() {
                g.data.iter_mut().for_each(|v| *v *= k);
            }
        }
        self.opt.step(&mut self.params, &grads);
    }

    /// target_kl turns on a self-adjusting learning rate: up when the brain barely changed, down when it changed a lot.
    pub fn update(
        &mut self,
        batch: &Batch,
        epochs: usize,
        minibatch: usize,
        target_kl: Option<f64>,
        rng: &mut Rng,
    ) -> Stats {
        let (clip, max_grad) = (0.2, 0.5);
        let n = batch.obs.rows();
        let m = mean(batch.adv.iter().copied()) as f32;
        let sd = (mean(batch.adv.iter().map(|a| (a - m) * (a - m))) as f32).sqrt();
        let adv: Vec<f32> = batch.adv.iter().map(|a| (a - m) / (sd + 1e-8)).collect();
        let mut stats = Stats::default();
        for _ in 0..epochs {
            let idx = rng.permutation(n);
            let mut kls = vec![];
            for mb in idx.chunks(minibatch) {
                let obs = batch.obs.take_rows(mb);
                let pick = |v: &[f32]| mb.iter().map(|&i| v[i]).collect::<Vec<f32>>();
                let extra = (self.caps_scale > 0.0).then(|| {
                    let noise = (0..obs.data.len()).map(|_| (CAPS_NOISE * rng.normal()) as f32).collect();
                    (batch.obs_next.take_rows(mb), pick(&batch.has_next), Tensor::new(&obs.shape, noise))
                });
                let caps = extra.as_ref().map(|(on, hn, nz)| Caps {
                    obs_next: on,
                    has_next: hn,
                    noise: nz,
                    scale: self.caps_scale,
                });
                let (grads, s) = self.losses_and_grads_par(
                    &obs,
                    &batch.act.take_rows(mb),
                    &pick(&batch.logp),
                    &pick(&adv),
                    &pick(&batch.ret),
                    clip,
                    caps,
                );
                stats = s;
                self.apply(grads, max_grad);
                kls.push(s.approx_kl);
                if let Some(tk) = target_kl {
                    if s.approx_kl > 2.0 * tk {
                        self.opt.lr = (self.opt.lr / 1.5).max(1e-5);
                    } else if s.approx_kl < tk / 2.0 {
                        self.opt.lr = (self.opt.lr * 1.5).min(3e-3);
                    }
                }
            }
            let mean_kl = kls.iter().sum::<f64>() / kls.len() as f64;
            if mean_kl > target_kl.map_or(0.03, |t| 4.0 * t) {
                break; // moved far enough; stop before overshooting
            }
        }
        let last = self.params.len() - 1;
        self.params[last].data.iter_mut().for_each(|v| *v = v.clamp(-2.5, 0.5));
        stats
    }

    // ---- saving, in the formats ppo.py writes
    pub fn state(&self) -> Npz {
        let mut d = Npz::new();
        let f = |t: &Tensor| Array::F32(t.shape.clone(), t.data.clone());
        for (i, p) in self.params.iter().enumerate() {
            d.insert(format!("p{i}"), f(p));
            d.insert(format!("m{i}"), f(&self.opt.m[i]));
            d.insert(format!("v{i}"), f(&self.opt.v[i]));
        }
        d.insert("adam_t".into(), Array::I64(vec![], vec![self.opt.t]));
        d
    }

    pub fn load_state(&mut self, d: &Npz) -> Result<(), String> {
        let get = |k: String, shape: &[usize]| -> Result<Vec<f32>, String> {
            let (s, v) = d.get(&k).and_then(Array::f32).ok_or(format!("{k} missing"))?;
            if s != shape {
                return Err(format!("{k} is {s:?}, expected {shape:?}"));
            }
            Ok(v.to_vec())
        };
        for i in 0..self.params.len() {
            let shape = self.params[i].shape.clone();
            self.params[i].data = get(format!("p{i}"), &shape)?;
            self.opt.m[i].data = get(format!("m{i}"), &shape)?;
            self.opt.v[i].data = get(format!("v{i}"), &shape)?;
        }
        self.opt.t = d.get("adam_t").and_then(Array::int).ok_or("adam_t missing")?;
        Ok(())
    }

    /// The actor in the format the app's policy reader loads; with critic, the critic too (c_w0, c_b0, ...).
    pub fn export_policy(&self, path: &Path, meta: &serde_json::Value, critic: bool) -> std::io::Result<()> {
        let mut d = Npz::new();
        let f = |t: &Tensor| Array::F32(t.shape.clone(), t.data.clone());
        for (i, p) in self.actor().iter().enumerate() {
            d.insert(format!("{}{}", ["w", "b"][i % 2], i / 2), f(p));
        }
        d.insert("n_layers".into(), Array::I64(vec![], vec![(self.n_actor() / 2) as i64]));
        if critic {
            for (i, p) in self.critic().iter().enumerate() {
                d.insert(format!("c_{}{}", ["w", "b"][i % 2], i / 2), f(p));
            }
        }
        d.insert("meta".into(), Array::Str(py_json(meta)));
        npz::write(path, &d)
    }
}

/// json.dumps-style text (", " and ": " separators), so the meta string looks the same as Python's.
pub fn py_json(v: &serde_json::Value) -> String {
    use serde_json::Value;
    match v {
        Value::Object(m) => {
            format!(
                "{{{}}}",
                m.iter()
                    .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), py_json(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        v => v.to_string(),
    }
}

/// Generalised advantage estimates. rewards/values/dones are [T][N]; dones[t] means the episode ended after step t.
pub fn gae(
    rewards: &[Vec<f32>],
    values: &[Vec<f32>],
    dones: &[Vec<f32>],
    last_values: &[f32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let (gamma, lam) = (GAMMA as f32, (GAMMA * 0.95) as f32);
    let t_len = rewards.len();
    let mut adv = vec![vec![0.0f32; last_values.len()]; t_len];
    let mut last = vec![0.0f32; last_values.len()];
    for t in (0..t_len).rev() {
        let nxt = if t == t_len - 1 { last_values } else { &values[t + 1] };
        for i in 0..last.len() {
            let nonterm = 1.0 - dones[t][i];
            let delta = rewards[t][i] + gamma * nxt[i] * nonterm - values[t][i];
            last[i] = delta + lam * nonterm * last[i];
            adv[t][i] = last[i];
        }
    }
    let ret = adv.iter().zip(values).map(|(a, v)| a.iter().zip(v).map(|(a, v)| a + v).collect()).collect();
    (adv, ret)
}
