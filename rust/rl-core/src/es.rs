//! Evolution strategies (the OpenAI 2017 kind), ported from rocketlander/es.py.
//! Every rocket flies one whole attempt with its own nudged copy of the brain; rockets come in pairs on the same
//! layout, nudged opposite ways, and the brain moves towards the nudges that scored better. 1 rocket in CLEAN flies
//! the brain itself, un-nudged, and only those count for landing rates (nudged copies fly worse).

use crate::levels::Rng;
use crate::nn::{Adam, Tensor};
use crate::ppo::Agent;
use crate::sim::{ACT_DIM, Outcome};
use crate::trainer::EnvSet;

/// What one generation did: steps flown, (level, result) of the un-nudged rockets, stats.
pub type Generation = (u64, Vec<(usize, Outcome)>, EsStats);

#[cfg(not(target_arch = "wasm32"))]
pub type Gpu = crate::gpu::Learner;
#[cfg(target_arch = "wasm32")]
pub type Gpu = std::convert::Infallible; // no graphics-card learning in the browser yet

pub const SIGMA: f64 = 0.02; // how far each copy is nudged
pub const CLEAN: usize = 8;
pub const LR: f64 = 0.01;
pub const WEIGHT_DECAY: f64 = 0.005; // keeps weights from creeping up, which fixed-size nudges would otherwise allow

#[derive(Clone, Copy, Debug, Default)]
pub struct EsStats {
    pub mean_return: f64,
    pub best_return: f64,
    pub brain_return: f64,
}

pub struct Es {
    pub opt: Adam,
    pub rng: Rng,
}

/// Mean controls for one rocket flying its own copy of the actor (`w[i]` is that rocket's slice of parameter i).
fn act_one(w: &[&[f32]], shapes: &[Vec<usize>], obs: &[f32]) -> [f32; ACT_DIM] {
    let mut x = obs.to_vec();
    let last = w.len() / 2 - 1;
    for i in 0..=last {
        let (n_in, n_out) = (shapes[2 * i][0], shapes[2 * i][1]);
        let mut y = w[2 * i + 1].to_vec();
        for (k, &xk) in x.iter().enumerate().take(n_in) {
            for (yj, wj) in y.iter_mut().zip(&w[2 * i][k * n_out..(k + 1) * n_out]) {
                *yj += xk * wj;
            }
        }
        if i < last {
            y.iter_mut().for_each(|v| *v = crate::nn::tanh(*v));
        }
        x = y;
    }
    [x[0], x[1], x[2]]
}

/// The update from one generation: nudges `eps[i]` ([half, ..shape of param i]) and every rocket's return
/// (first half nudged +, second half -). Scores are ranked so one lucky landing doesn't swamp the rest.
pub fn grads(params: &[Tensor], eps: &[Vec<f32>], ret: &[f32]) -> Vec<Tensor> {
    let half = ret.len() / 2;
    let mut order: Vec<usize> = (0..2 * half).collect();
    order.sort_by(|&a, &b| ret[a].total_cmp(&ret[b]));
    let mut ranks = vec![0.0f32; 2 * half];
    let denom = (2 * half - 1).max(1) as f32;
    for (rank, &i) in order.iter().enumerate() {
        ranks[i] = rank as f32 / denom - 0.5;
    }
    let diff: Vec<f32> = (0..half).map(|k| ranks[k] - ranks[k + half]).collect();
    let scale = (2 * half) as f64 * SIGMA;
    params
        .iter()
        .zip(eps)
        .map(|(p, e)| {
            let size = p.data.len();
            let mut g = vec![0.0f32; size];
            for (k, d) in diff.iter().enumerate() {
                for (gj, ej) in g.iter_mut().zip(&e[k * size..(k + 1) * size]) {
                    *gj += d * ej;
                }
            }
            let data = g.iter().zip(&p.data).map(|(gj, pj)| -gj / scale as f32 + WEIGHT_DECAY as f32 * pj).collect();
            Tensor::new(&p.shape, data)
        })
        .collect()
}

impl Es {
    pub fn new(agent: &Agent, rng: Rng) -> Self {
        Es { opt: Adam::new(agent.actor(), LR), rng }
    }

    /// One generation: (steps flown, (level, result) of the un-nudged rockets, stats).
    /// With `gpu`, the rockets' controls come from the graphics card (all copies in one go each step); an error
    /// there ends the generation early with Err, and nothing is learned from it.
    pub fn train(&mut self, agent: &mut Agent, envs: &mut EnvSet, gpu: Option<&Gpu>) -> Result<Generation, String> {
        let total = envs.rockets.len();
        let clean = total / CLEAN;
        let half = (total - clean) / 2;
        let n = 2 * half + clean;
        let n_actor = agent.n_actor();
        let shapes: Vec<Vec<usize>> = agent.actor().iter().map(|p| p.shape.clone()).collect();
        let eps: Vec<Vec<f32>> = agent
            .actor()
            .iter()
            .map(|p| (0..half * p.data.len()).map(|_| self.rng.normal() as f32).collect())
            .collect();
        #[cfg(not(target_arch = "wasm32"))]
        let pop = gpu.map(|g| g.population(agent.actor(), &eps, half, n, SIGMA as f32)).transpose()?;
        #[cfg(target_arch = "wasm32")]
        let pop: Option<()> = gpu.map(|_| ());
        // every rocket's copy of each parameter, rocket-major: p + sigma*e, p - sigma*e, then p itself
        let nudged: Vec<Vec<f32>> = if pop.is_some() {
            vec![]
        } else {
            agent
                .actor()
                .iter()
                .zip(&eps)
                .map(|(p, e)| {
                    let size = p.data.len();
                    let mut v = Vec::with_capacity(n * size);
                    for sign in [1.0f32, -1.0] {
                        for k in 0..half {
                            let ek = &e[k * size..(k + 1) * size];
                            v.extend(p.data.iter().zip(ek).map(|(pj, ej)| pj + SIGMA as f32 * sign * ej));
                        }
                    }
                    for _ in 0..clean {
                        v.extend_from_slice(&p.data);
                    }
                    v
                })
                .collect()
        };

        // rocket k and k + half share a layout
        let picks: Vec<_> = (0..half).map(|_| envs.choose()).collect();
        let extra: Vec<_> = (0..clean).map(|_| envs.choose()).collect();
        let order: Vec<_> = picks.iter().chain(&picks).chain(&extra).cloned().collect();
        let mut start = Vec::with_capacity(n);
        for (i, p) in order.iter().enumerate() {
            let r = envs.launch(p);
            envs.levels[i] = p.n;
            start.push(r.clone());
            envs.rockets[i] = r;
        }

        let mut ret = vec![0.0f32; n];
        let mut alive = vec![true; n];
        let mut outcome = vec![None; n];
        let mut steps = 0u64;
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        for _ in 0..=envs.rockets[0].cfg.flight_steps() {
            #[cfg(not(target_arch = "wasm32"))]
            let on_gpu = match &pop {
                Some(p) => Some(p.act(&envs.rockets[..n].iter().flat_map(|r| r.observe()).collect::<Vec<f32>>())?),
                None => None,
            };
            #[cfg(target_arch = "wasm32")]
            let on_gpu: Option<Vec<f32>> = None;
            let rockets = &mut envs.rockets[..n];
            let chunk = n.div_ceil(threads);
            let jobs: Vec<Box<dyn FnOnce() -> Vec<f64> + Send>> = rockets
                .chunks_mut(chunk)
                .enumerate()
                .map(|(c, rs)| {
                    let (nudged, shapes, on_gpu) = (&nudged, &shapes, &on_gpu);
                    Box::new(move || {
                        rs.iter_mut()
                            .enumerate()
                            .map(|(k, r)| {
                                let j = c * chunk + k;
                                if let Some(a) = on_gpu {
                                    let a = &a[j * ACT_DIM..(j + 1) * ACT_DIM];
                                    return r.step([a[0] as f64, a[1] as f64, a[2] as f64]);
                                }
                                let w: Vec<&[f32]> = nudged
                                    .iter()
                                    .zip(shapes)
                                    .map(|(v, sh)| {
                                        let size: usize = sh.iter().product();
                                        &v[j * size..(j + 1) * size]
                                    })
                                    .collect();
                                let a = act_one(&w, shapes, &r.observe());
                                r.step([a[0] as f64, a[1] as f64, a[2] as f64])
                            })
                            .collect::<Vec<f64>>()
                    }) as Box<dyn FnOnce() -> Vec<f64> + Send>
                })
                .collect();
            let rews: Vec<f64> = crate::run_all(jobs).into_iter().flatten().collect();
            steps += alive.iter().filter(|&&a| a).count() as u64;
            for i in 0..n {
                if alive[i] {
                    ret[i] += rews[i] as f32;
                }
                if envs.rockets[i].done {
                    if alive[i] {
                        outcome[i] = envs.rockets[i].result;
                        alive[i] = false;
                    }
                    // finished rockets sit out the rest on a fresh copy of their start
                    envs.rockets[i] = start[i].clone();
                }
            }
            if !alive.iter().any(|&a| a) {
                break;
            }
        }

        let r = &ret[..2 * half];
        let g = grads(&agent.params[..n_actor], &eps, r);
        self.opt.step(&mut agent.params[..n_actor], &g);
        let episodes = (2 * half..n).filter_map(|i| outcome[i].map(|o| (envs.levels[i], o))).collect();
        let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64;
        let stats = EsStats {
            mean_return: mean(r),
            best_return: r.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64,
            brain_return: mean(&ret[2 * half..n]),
        };
        Ok((steps, episodes, stats))
    }
}

/// Rockets per generation: fewer for big brains, so the nudged copies fit in memory (an even number).
pub fn rockets(agent: &Agent) -> usize {
    let size: usize = agent.actor().iter().map(|p| p.data.len()).sum();
    let n = 256.min(64.max(150_000_000 / size));
    n - n % 2
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod gpu_tests {
    use super::*;
    use crate::sim::OBS_DIM;

    /// The graphics card's rockets fly the same nudged copies act_one builds (any adapter, lavapipe included).
    #[test]
    fn gpu_population_matches_act_one() {
        let Ok(gpu) = crate::gpu::Learner::new(true) else { return };
        let mut rng = Rng::new(4);
        let agent = Agent::new(OBS_DIM, ACT_DIM, &[48, 40], &mut rng);
        let (half, clean) = (5, 3);
        let n = 2 * half + clean;
        let actor = agent.actor();
        let eps: Vec<Vec<f32>> =
            actor.iter().map(|p| (0..half * p.data.len()).map(|_| rng.normal() as f32).collect()).collect();
        let obs: Vec<f32> = (0..n * OBS_DIM).map(|_| rng.normal() as f32).collect();
        let got = gpu.population(actor, &eps, half, n, SIGMA as f32).unwrap().act(&obs).unwrap();
        let shapes: Vec<Vec<usize>> = actor.iter().map(|p| p.shape.clone()).collect();
        for j in 0..n {
            let (k, s) = if j < 2 * half { (j % half, if j < half { 1.0 } else { -1.0 }) } else { (0, 0.0) };
            let w: Vec<Vec<f32>> = actor
                .iter()
                .zip(&eps)
                .map(|(p, e)| {
                    let size = p.data.len();
                    p.data.iter().zip(&e[k * size..(k + 1) * size]).map(|(pj, ej)| pj + SIGMA as f32 * s * ej).collect()
                })
                .collect();
            let w: Vec<&[f32]> = w.iter().map(|v| v.as_slice()).collect();
            let want = act_one(&w, &shapes, &obs[j * OBS_DIM..(j + 1) * OBS_DIM]);
            for c in 0..ACT_DIM {
                assert!(
                    (got[j * ACT_DIM + c] - want[c]).abs() < 1e-5,
                    "rocket {j}: {:?} vs {want:?}",
                    &got[j * 3..j * 3 + 3]
                );
            }
        }
    }
}
