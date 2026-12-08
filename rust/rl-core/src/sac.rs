//! SAC (Soft Actor-Critic), ported from rocketlander/sac.py. It keeps a replay memory and learns from it many
//! times; two critics guess how good an action is (the lower guess is trusted), and the brain is pushed towards
//! actions they rate highly while keeping some randomness, whose amount tunes itself. It trains the same actor
//! as PPO and ES; its own noise level, critics and temperature live in sac.npz next to the brain.
//!
//! Handing over a brain another method trained: fresh critics learn alone first (CRITIC_WARMUP), then the brain is
//! held close to how it flew at the hand-over (the TD3+BC pull), a hold that fades out over HANDOVER steps.
//! Actions are clipped to [-1, 1] instead of squashed, so the actor keeps PPO's format.

use crate::levels::Rng;
use crate::nn::{Adam, Tensor, backward, backward_input, forward, init_mlp};
use crate::npz::{self, Array, Npz};
use crate::ppo::Agent;
use crate::sim::{ACT_DIM, OBS_DIM, Outcome};
use crate::trainer::EnvSet;
use std::path::Path;

pub const GAMMA: f64 = 0.995;
pub const TAU: f64 = 0.005;
pub const LR: f64 = 3e-4;
pub const LR_ALPHA: f64 = 1e-3;
pub const BOUND: f64 = 1.0;
pub const WARMUP: usize = 10_000;
pub const CRITIC_WARMUP: u32 = 5_000;
pub const HANDOVER: u32 = 20_000;
pub const HOLD: f64 = 2.5;
pub const TARGET_ENTROPY: f64 = -(ACT_DIM as f64);
const LOG_2PI_E: f64 = 2.8378770664093453; // float(np.log(2 * np.pi * np.e))

/// sac.py's SAC_SETUP for the CPU: rockets, steps each between learning, learning steps, samples, memory.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub envs: usize,
    pub steps: usize,
    pub updates: usize,
    pub batch: usize,
    pub memory: usize,
}
pub const CPU_SETUP: Setup = Setup { envs: 16, steps: 32, updates: 128, batch: 256, memory: 300_000 };

#[derive(Clone, Copy, Debug, Default)]
pub struct SacStats {
    pub q_loss: f64,
    pub q: f64,
    pub alpha: f64,
    pub entropy: f64,
}

struct Memory {
    obs: Vec<f32>,
    act: Vec<f32>,
    rew: Vec<f32>,
    next: Vec<f32>,
    done: Vec<f32>,
    cap: usize,
}

pub struct Sac {
    pub q: [Vec<Tensor>; 2],
    pub q_slow: [Vec<Tensor>; 2],
    pub log_std: Tensor,
    pub log_alpha: Tensor,
    opt_actor: Adam,
    opt_q: Adam,
    opt_alpha: Adam,
    mem: Memory,
    pub size: usize,
    ptr: usize,
    obs: Option<Tensor>,
    pub actor_wait: u32,
    pub anchor: Option<Vec<Tensor>>,
    pub hold: u32,
    pub setup: Setup,
    pub rng: Rng,
}

fn cat_cols(a: &Tensor, b: &Tensor) -> Tensor {
    let (ca, cb) = (a.cols(), b.cols());
    let mut d = Vec::with_capacity(a.rows() * (ca + cb));
    for r in 0..a.rows() {
        d.extend_from_slice(a.row(r));
        d.extend_from_slice(b.row(r));
    }
    Tensor::new(&[a.rows(), ca + cb], d)
}

impl Sac {
    pub fn new(agent: &Agent, rng: Rng, setup: Setup, seed: u64) -> Self {
        let mut init = Rng::new(seed + 7);
        let sizes = [&[OBS_DIM + ACT_DIM][..], &agent.hidden, &[1]].concat();
        let q = [init_mlp(&sizes, &mut init, 1.0), init_mlp(&sizes, &mut init, 1.0)];
        let q_slow = q.clone();
        let log_std = Tensor::new(&[ACT_DIM], vec![-1.0; ACT_DIM]);
        let log_alpha = Tensor::new(&[1], vec![(0.05f64.ln()) as f32]); // rewards per step are small next to landing
        let mut actor = agent.actor().to_vec();
        actor.push(log_std.clone());
        let qs: Vec<Tensor> = q.iter().flatten().cloned().collect();
        let m = setup.memory;
        let mem = Memory {
            obs: vec![0.0; m * OBS_DIM],
            act: vec![0.0; m * ACT_DIM],
            rew: vec![0.0; m],
            next: vec![0.0; m * OBS_DIM],
            done: vec![0.0; m],
            cap: m,
        };
        let mut s = Sac {
            q,
            q_slow,
            opt_actor: Adam::new(&actor, LR),
            opt_q: Adam::new(&qs, LR),
            opt_alpha: Adam::new(std::slice::from_ref(&log_alpha), LR_ALPHA),
            log_std,
            log_alpha,
            mem,
            size: 0,
            ptr: 0,
            obs: None,
            actor_wait: 0,
            anchor: None,
            hold: 0,
            setup,
            rng,
        };
        s.take_over(agent);
        s
    }

    /// Critics that don't know this brain yet: they learn alone, then the brain is held close to how it flies now.
    pub fn take_over(&mut self, agent: &Agent) {
        self.actor_wait = CRITIC_WARMUP;
        self.anchor = Some(agent.actor().to_vec());
        self.hold = HANDOVER;
    }

    // ---- saving
    pub fn state(&self, steps: u64) -> Npz {
        let mut d = Npz::new();
        for (k, net) in self.q.iter().chain(&self.q_slow).enumerate() {
            for (i, p) in net.iter().enumerate() {
                d.insert(format!("q{k}_{i}"), Array::F32(p.shape.clone(), p.data.clone()));
            }
        }
        d.insert("log_std".into(), Array::F32(self.log_std.shape.clone(), self.log_std.data.clone()));
        d.insert("log_alpha".into(), Array::F32(self.log_alpha.shape.clone(), self.log_alpha.data.clone()));
        d.insert("steps".into(), Array::I64(vec![], vec![steps as i64]));
        d
    }

    /// steps: the brain's training steps so far, so loading can tell if another method trained it since.
    pub fn save(&self, path: &Path, steps: u64) -> std::io::Result<()> {
        npz::write(path, &self.state(steps))
    }

    /// Pick up the critics from last time. Returns "" if it worked, else why not (keeping fresh ones).
    /// If the brain has trained since (another method), the critics are kept but treated as new.
    pub fn load(&mut self, path: &Path, steps: u64) -> String {
        let d = match npz::read(path) {
            Ok(d) => d,
            Err(e) => return format!("{e}"),
        };
        let mut new: Vec<(usize, usize, Vec<f32>)> = vec![];
        for (k, net) in self.q.iter().chain(&self.q_slow).enumerate() {
            for (i, p) in net.iter().enumerate() {
                let key = format!("q{k}_{i}");
                let Some((s, v)) = d.get(&key).and_then(Array::f32) else { return format!("{key} missing") };
                if s != &p.shape[..] {
                    return format!("they were {s:?} where this brain needs {:?}", p.shape);
                }
                new.push((k, i, v.to_vec()));
            }
        }
        let get = |k: &str, n: usize| d.get(k).and_then(Array::f32).filter(|(s, _)| s.iter().product::<usize>() == n);
        let (Some((_, ls)), Some((_, la))) = (get("log_std", ACT_DIM), get("log_alpha", 1)) else {
            return "log_std or log_alpha missing".into();
        };
        for (k, i, v) in new {
            let net = if k < 2 { &mut self.q[k] } else { &mut self.q_slow[k - 2] };
            net[i].data = v;
        }
        self.log_std.data = ls.to_vec();
        self.log_alpha.data = la.to_vec();
        if d.get("steps").and_then(Array::int) == Some(steps as i64) {
            (self.actor_wait, self.anchor, self.hold) = (0, None, 0);
        }
        String::new()
    }

    // ---- flying
    pub fn remember(&mut self, obs: &Tensor, act: &Tensor, rew: &[f32], nxt: &Tensor, done: &[f32]) {
        let m = &mut self.mem;
        for r in 0..obs.rows() {
            let i = (self.ptr + r) % m.cap;
            m.obs[i * OBS_DIM..(i + 1) * OBS_DIM].copy_from_slice(obs.row(r));
            m.act[i * ACT_DIM..(i + 1) * ACT_DIM].copy_from_slice(act.row(r));
            m.next[i * OBS_DIM..(i + 1) * OBS_DIM].copy_from_slice(nxt.row(r));
            m.rew[i] = rew[r];
            m.done[i] = done[r];
        }
        self.ptr = (self.ptr + obs.rows()) % m.cap;
        self.size = (self.size + obs.rows()).min(m.cap);
    }

    fn fly(&mut self, agent: &Agent, envs: &mut EnvSet, n_steps: usize) -> (u64, Vec<(usize, Outcome)>) {
        let mut episodes = vec![];
        let mut obs = self.obs.take().filter(|o| o.rows() == envs.rockets.len()).unwrap_or_else(|| envs.observe());
        let std: Vec<f32> = self.log_std.data.iter().map(|l| l.exp()).collect();
        for _ in 0..n_steps {
            let (mut act, _) = forward(agent.actor(), &obs);
            for (i, v) in act.data.iter_mut().enumerate() {
                *v = (*v + std[i % ACT_DIM] * self.rng.normal() as f32).clamp(-1.0, 1.0);
            }
            let mut rew = vec![0.0f32; obs.rows()];
            let mut done = vec![0.0f32; obs.rows()];
            let mut ended = vec![];
            for (i, r) in envs.rockets.iter_mut().enumerate() {
                let a = act.row(i);
                rew[i] = r.step([a[0] as f64, a[1] as f64, a[2] as f64]) as f32;
                if r.done {
                    ended.push(i);
                    // crashing and landing are endings; running out of time isn't, so it counts what comes next
                    done[i] = (r.result != Some(Outcome::Timeout)) as i32 as f32;
                }
            }
            let mut nxt = envs.observe();
            self.remember(&obs, &act, &rew, &nxt, &done);
            if !ended.is_empty() {
                for &i in &ended {
                    episodes.push((envs.levels[i], envs.rockets[i].result.unwrap()));
                }
                envs.reset_many(&ended);
                nxt = envs.observe();
            }
            obs = nxt;
        }
        self.obs = Some(obs);
        ((n_steps * envs.rockets.len()) as u64, episodes)
    }

    // ---- learning
    /// One learning step on remembered steps `idx`, with the noise for the next actions and for the actor's.
    pub fn learn_on(&mut self, agent: &mut Agent, idx: &[usize], noise_next: &Tensor, noise: &Tensor) -> SacStats {
        let b = idx.len();
        let bf = b as f32;
        let m = &self.mem;
        let rows = |v: &[f32], w: usize| {
            Tensor::new(&[b, w], idx.iter().flat_map(|&i| v[i * w..(i + 1) * w].iter().copied()).collect())
        };
        let (obs, act, nxt) = (rows(&m.obs, OBS_DIM), rows(&m.act, ACT_DIM), rows(&m.next, OBS_DIM));
        let (rew, done): (Vec<f32>, Vec<f32>) = idx.iter().map(|&i| (m.rew[i], m.done[i])).unzip();
        let alpha = self.log_alpha.data[0].exp() as f64;
        let std: Vec<f32> = self.log_std.data.iter().map(|l| l.exp()).collect();
        let entropy = self.log_std.data.iter().sum::<f32>() as f64 + 0.5 * ACT_DIM as f64 * LOG_2PI_E;

        // critics: aim at reward + what comes next (lower slow-critic guess, plus the randomness bonus)
        let (mut a_n, _) = forward(agent.actor(), &nxt);
        for (i, v) in a_n.data.iter_mut().enumerate() {
            *v = (*v + std[i % ACT_DIM] * noise_next.data[i]).clamp(-1.0, 1.0);
        }
        let xn = cat_cols(&nxt, &a_n);
        let (q1n, q2n) = both(|| forward(&self.q_slow[0], &xn).0, || forward(&self.q_slow[1], &xn).0);
        let ae = (alpha * entropy) as f32;
        let target: Vec<f32> =
            (0..b).map(|r| rew[r] + GAMMA as f32 * (1.0 - done[r]) * (q1n.data[r].min(q2n.data[r]) + ae)).collect();
        let x = cat_cols(&obs, &act);
        let critic = |net: &[Tensor]| {
            let (q, acts) = forward(net, &x);
            let err: Vec<f32> = q.data.iter().zip(&target).map(|(q, t)| q - t).collect();
            let loss = err.iter().map(|e| (e * e) as f64).sum::<f64>() / b as f64;
            (loss, backward(net, &acts, &Tensor::new(&[b, 1], err.iter().map(|e| e / bf).collect())))
        };
        let ((l1, mut grads), (l2, g2)) = both(|| critic(&self.q[0]), || critic(&self.q[1]));
        let q_loss = 0.0 + l1 + l2;
        grads.extend(g2);
        let mut qs: Vec<Tensor> = self.q.iter().flatten().cloned().collect();
        self.opt_q.step(&mut qs, &grads);
        let n_q = qs.len() / 2;
        self.q[1] = qs.split_off(n_q);
        self.q[0] = qs;
        self.soft_update();
        if self.actor_wait > 0 {
            self.actor_wait -= 1;
            return SacStats { q_loss: q_loss / 2.0, q: 0.0, alpha, entropy };
        }

        // actor: towards actions the critics rate highly, staying inside the limits
        let (mu, a_acts) = forward(agent.actor(), &obs);
        let a =
            Tensor::new(&mu.shape, (0..mu.data.len()).map(|i| mu.data[i] + std[i % ACT_DIM] * noise.data[i]).collect());
        let x = cat_cols(&obs, &a.map(|v| v.clamp(-1.0, 1.0)));
        let ((q1, acts1), (q2, acts2)) = both(|| forward(&self.q[0], &x), || forward(&self.q[1], &x));
        let first: Vec<f32> = q1.data.iter().zip(&q2.data).map(|(a, b)| (a <= b) as i32 as f32).collect();
        let one = 1.0 / bf;
        let (g1, g2) = both(
            || backward_input(&self.q[0], &acts1, &Tensor::new(&[b, 1], first.iter().map(|f| one * f).collect())).1,
            || {
                let g = first.iter().map(|f| one * (1.0 - f)).collect();
                backward_input(&self.q[1], &acts2, &Tensor::new(&[b, 1], g)).1
            },
        );
        let w = OBS_DIM + ACT_DIM;
        let mut d_a = Tensor::zeros(&mu.shape);
        let mut d_mu = Tensor::zeros(&mu.shape);
        for r in 0..b {
            for k in 0..ACT_DIM {
                let j = r * ACT_DIM + k;
                let inside = (a.data[j].abs() < 1.0) as i32 as f32;
                d_a.data[j] = -(g1.data[r * w + OBS_DIM + k] + g2.data[r * w + OBS_DIM + k]) * inside;
                let out = (mu.data[j].abs() - 1.0).max(0.0);
                d_mu.data[j] = d_a.data[j] + (2.0 * BOUND) as f32 * out * sign(mu.data[j]) / bf;
            }
        }
        let qmin: Vec<f32> = q1.data.iter().zip(&q2.data).map(|(a, b)| a.min(*b)).collect();
        if self.hold > 0 {
            let mu0 = forward(self.anchor.as_ref().unwrap(), &obs).0;
            let mean_abs = qmin.iter().map(|q| q.abs() as f64).sum::<f64>() / b as f64;
            let pull = mean_abs / HOLD * self.hold as f64 / HANDOVER as f64;
            for (j, d) in d_mu.data.iter_mut().enumerate() {
                *d += (2.0 * pull) as f32 * (mu.data[j] - mu0.data[j]) / bf;
            }
            self.hold -= 1;
            if self.hold == 0 {
                self.anchor = None;
            }
        }
        let mut d_log_std = vec![0.0f32; ACT_DIM];
        for (j, d) in d_a.data.iter().enumerate() {
            d_log_std[j % ACT_DIM] += d * noise.data[j] * std[j % ACT_DIM];
        }
        d_log_std.iter_mut().for_each(|d| *d -= alpha as f32);
        let n_actor = agent.n_actor();
        let mut grads = backward(agent.actor(), &a_acts, &d_mu);
        grads.push(Tensor::new(&[ACT_DIM], d_log_std));
        let mut ps = agent.params[..n_actor].to_vec();
        ps.push(self.log_std.clone());
        self.opt_actor.step(&mut ps, &grads);
        self.log_std = ps.pop().unwrap();
        self.log_std.data.iter_mut().for_each(|v| *v = v.clamp(-5.0, 0.5));
        agent.params[..n_actor].clone_from_slice(&ps);

        // temperature: more randomness if it's below the target, less if above
        let g = Tensor::new(&[1], vec![(alpha * (entropy - TARGET_ENTROPY)) as f32]);
        self.opt_alpha.step(std::slice::from_mut(&mut self.log_alpha), &[g]);
        let q = qmin.iter().map(|&v| v as f64).sum::<f64>() / b as f64;
        SacStats { q_loss: q_loss / 2.0, q, alpha, entropy }
    }

    fn learn(&mut self, agent: &mut Agent) -> SacStats {
        let b = self.setup.batch;
        let idx: Vec<usize> = (0..b).map(|_| self.rng.integers(0, self.size as i64) as usize).collect();
        let randn = |rng: &mut Rng| Tensor::new(&[b, ACT_DIM], (0..b * ACT_DIM).map(|_| rng.normal() as f32).collect());
        let (nn_, n2) = (randn(&mut self.rng), randn(&mut self.rng));
        self.learn_on(agent, &idx, &nn_, &n2)
    }

    fn soft_update(&mut self) {
        let (keep, take) = ((1.0 - TAU) as f32, TAU as f32);
        for (s, q) in self.q_slow.iter_mut().zip(&self.q) {
            for (ps, p) in s.iter_mut().zip(q) {
                for (a, b) in ps.data.iter_mut().zip(&p.data) {
                    *a *= keep;
                    *a += take * b;
                }
            }
        }
    }

    /// Fly every rocket n_steps, then learn. Returns (steps flown, (level, result) of finished flights, stats).
    pub fn train(&mut self, agent: &mut Agent, envs: &mut EnvSet) -> (u64, Vec<(usize, Outcome)>, SacStats) {
        let (steps, episodes) = self.fly(agent, envs, self.setup.steps);
        let mut stats = SacStats::default();
        if self.size >= WARMUP {
            for _ in 0..self.setup.updates {
                stats = self.learn(agent);
            }
        }
        (steps, episodes, stats)
    }
}

/// Run two jobs at once when there is a second core (the twin critics); one after the other otherwise (the web).
fn both<A: Send, B: Send>(f: impl FnOnce() -> A + Send, g: impl FnOnce() -> B + Send) -> (A, B) {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get())) < 2 {
        return (f(), g());
    }
    std::thread::scope(|s| {
        let h = s.spawn(f);
        let b = g();
        (h.join().unwrap(), b)
    })
}

/// np.sign: -1, 0 or 1.
fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}
