//! Training loop, ported from rocketlander/trainer.py (PPO). Python's worker processes and pipes become threads
//! that share the brain read-only while they fly; the learner then updates it alone.

use crate::brain;
use crate::es::{self, Es};
use crate::levels::{LEVEL_NAMES, Rng, TOP_LEVEL, make_level, respawn};
use crate::nn::{Tensor, forward};
use crate::npz;
use crate::ppo::{Agent, Batch, GAMMA, Stats, gae};
use crate::route::RouteMap;
use crate::sac::{CPU_SETUP, Sac};
use crate::sim::{ACT_DIM, Cfg, Level, OBS_DIM, Outcome, Rocket};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use web_time::Instant;

pub const PASS_RATE: [f64; 14] = [0.7, 0.7, 0.7, 0.7, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.5, 0.5, 0.5];
pub const PASS_WINDOW: usize = 150;
pub const ROLLOUT_STEPS: usize = 128;
pub const LOCAL_ENVS: usize = 64;
pub const BATCH_TARGET: usize = 8192;
pub const POOL_SIZE: usize = 64;
pub const POOL_REFRESH: f64 = 0.1;
pub const CKPT_EVERY: u64 = 100_000;
pub const EXAM_ROCKETS: usize = 128;
pub const WORSE: f64 = 0.25;
pub const SLIP: f64 = 0.1;
pub const GIVE_UP: u32 = 3; // after this many put-backs in a row the last good score was likely a fluke
pub const FOCUS_SHARE: f64 = 0.8;
pub const WEAK_FLOOR: f64 = 0.05;

/// Settings that change the flights themselves (trainer.apply_options), from the same JSON dict.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub cfg: Cfg,
    pub method: Method,
    pub focus_level: usize,     // Training Replay's "Train on this level"; 0 = normal training
    pub sandbox: Option<Level>, // the Sandbox tab's scenario to drill, flown as level 0
    pub device: Device,         // where PPO learns (Settings' "Training device")
}

/// Where PPO's learning step runs. Flying always uses the CPU threads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    #[default]
    Auto, // try the graphics card for one round and keep whichever was faster
    Cpu,
    Gpu,
}

impl Device {
    pub fn parse(s: &str) -> Device {
        match s {
            "cpu" => Device::Cpu,
            "gpu" => Device::Gpu,
            _ => Device::Auto,
        }
    }
    pub fn key(self) -> &'static str {
        ["auto", "cpu", "gpu"][self as usize]
    }
}

impl Options {
    pub fn from_json(o: &Value) -> Result<Options, String> {
        let d = Cfg::default();
        let cfg = Cfg {
            map: o["map_size"].as_f64().unwrap_or(1.0),
            max_steps: o["max_steps"].as_u64().filter(|&n| n > 0).map_or(d.max_steps, |n| n as u32),
            random_spawn: o["random_spawn"].as_bool().unwrap_or(false),
            failures: o["engine_failures"].as_bool().unwrap_or(false),
            surprises: o["surprises"].as_bool().unwrap_or(false),
        };
        let sandbox = match &o["sandbox"] {
            Value::Null => None,
            v => Some(Level::from_json(v, &cfg)?),
        };
        Ok(Options {
            cfg,
            method: Method::parse(o["method"].as_str().unwrap_or("ppo")),
            focus_level: o["focus_level"].as_u64().unwrap_or(0) as usize,
            sandbox,
            device: Device::parse(o["train_device"].as_str().unwrap_or("auto")),
        })
    }

    /// The dict from_json reads (the web page sends options to its training worker this way).
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "map_size": self.cfg.map,
            "max_steps": self.cfg.max_steps,
            "random_spawn": self.cfg.random_spawn,
            "engine_failures": self.cfg.failures,
            "surprises": self.cfg.surprises,
            "method": (["ppo", "es", "sac"][self.method as usize]),
            "focus_level": self.focus_level,
            "sandbox": self.sandbox,
            "train_device": self.device.key(),
        })
    }
}

/// One flight's layout, from EnvSet::choose.
#[derive(Clone)]
pub struct Pick {
    pub n: usize,
    slot: usize,
    pub level: Level,
    pub route: RouteMap,
}

/// The learning method (Settings' "Learning method"). All three train the same actor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    #[default]
    Ppo,
    Es,
    Sac,
}

impl Method {
    pub fn parse(s: &str) -> Method {
        match s {
            "es" => Method::Es,
            "sac" => Method::Sac,
            _ => Method::Ppo,
        }
    }
    pub fn name(self) -> &'static str {
        ["PPO", "Evolution", "SAC"][self as usize]
    }
}

/// A batch of rockets in random levels, all stepped together.
pub struct EnvSet {
    pub rng: Rng,
    pub max_level: usize,
    pub rates: HashMap<usize, f64>,
    pub rockets: Vec<Rocket>,
    pub levels: Vec<usize>,
    pub(crate) pool: HashMap<usize, Vec<(Level, RouteMap)>>, // level -> ready-made layouts with their route maps
    pub(crate) opts: Options,
}

impl EnvSet {
    pub fn new(n: usize, seed: u64, opts: &Options) -> Self {
        let mut e = EnvSet {
            rng: Rng::new(seed),
            max_level: 1,
            rates: HashMap::new(),
            rockets: Vec::with_capacity(n),
            levels: vec![0; n],
            pool: HashMap::new(),
            opts: opts.clone(),
        };
        for i in 0..n {
            let r = e.fresh(i);
            e.rockets.push(r);
        }
        e
    }

    fn pick(&mut self) -> usize {
        if self.opts.focus_level > 0 && self.rng.random() < FOCUS_SHARE {
            return self.opts.focus_level;
        }
        if self.opts.sandbox.is_some() && self.rng.random() < FOCUS_SHARE {
            return 0;
        }
        // half the flights practise the newest level; the rest go to unlocked levels, more to the ones it fails most
        if self.max_level < TOP_LEVEL && self.rng.random() < 0.5 {
            return self.max_level;
        }
        let w: Vec<f64> =
            (1..=self.max_level).map(|n| 1.0 - self.rates.get(&n).copied().unwrap_or(0.0) + WEAK_FLOOR).collect();
        // rng.choice(n, p=w/sum): cumulative weights, one uniform draw, first bucket past it
        let total: f64 = w.iter().sum();
        let mut cdf: Vec<f64> = w
            .iter()
            .scan(0.0, |s, x| {
                *s += x / total;
                Some(*s)
            })
            .collect();
        let last = *cdf.last().unwrap();
        cdf.iter_mut().for_each(|c| *c /= last);
        let u = self.rng.random();
        cdf.iter().position(|&c| c > u).unwrap_or(cdf.len() - 1) + 1
    }

    /// A layout for a new flight: its level number, the level with a fresh start, and its pooled route map.
    /// Layouts come from a pool so their route maps (the slow part) get reused; each reuse gets a fresh start
    /// position, and the pool slowly refreshes.
    pub fn choose(&mut self) -> Pick {
        let cfg = self.opts.cfg;
        let n = self.pick();
        let pool = self.pool.entry(n).or_default();
        let slot = if n == 0 {
            // the Sandbox scenario: one layout, flown from the start spot it was given
            if pool.is_empty() {
                pool.push((self.opts.sandbox.clone().unwrap(), RouteMap::new(&cfg)));
            }
            0
        } else if pool.len() < POOL_SIZE || self.rng.random() < POOL_REFRESH {
            let entry = (make_level(n, &mut self.rng, &cfg), RouteMap::new(&cfg));
            let pool = self.pool.get_mut(&n).unwrap();
            if pool.len() < POOL_SIZE {
                pool.push(entry);
                pool.len() - 1
            } else {
                let k = self.rng.integers(0, pool.len() as i64) as usize;
                pool[k] = entry;
                k
            }
        } else {
            self.rng.integers(0, pool.len() as i64) as usize
        };
        let (mut level, route) = self.pool[&n][slot].clone();
        if n == 0 {
            let spot = (level.spawn, level.spawn_v, level.spawn_angle);
            respawn(&mut level, 0, &mut self.rng, &cfg); // engine failures and, if Settings ask, random start spots
            if !cfg.random_spawn {
                (level.spawn, level.spawn_v, level.spawn_angle) = spot;
            }
        } else {
            respawn(&mut level, n, &mut self.rng, &cfg);
        }
        Pick { n, slot, level, route }
    }

    /// The rocket for a pick; the route map it builds goes back to the pool for the next rocket on this layout.
    pub fn launch(&mut self, p: &Pick) -> Rocket {
        let r = Rocket::with_route(p.level.clone(), self.opts.cfg, p.route.clone());
        if let Some(e) = self.pool.get_mut(&p.n).and_then(|v| v.get_mut(p.slot)) {
            e.1 = r.route.clone();
        }
        r
    }

    fn fresh(&mut self, i: usize) -> Rocket {
        let p = self.choose();
        self.levels[i] = p.n;
        self.launch(&p)
    }

    pub fn reset_many(&mut self, idxs: &[usize]) {
        for &i in idxs {
            self.rockets[i] = self.fresh(i);
        }
    }

    pub fn observe(&self) -> Tensor {
        Tensor::new(&[self.rockets.len(), OBS_DIM], self.rockets.iter().flat_map(|r| r.observe()).collect())
    }

    /// Fly every rocket n_steps with the brain's noisy controls; returns the steps and the flights that ended.
    pub fn rollout(&mut self, agent: &Agent, n_steps: usize) -> (Batch, Vec<(usize, Outcome)>) {
        let e = self.rockets.len();
        let (mut obs_b, mut next_b, mut act_b) = (Vec::new(), Vec::new(), Vec::new());
        let (mut logp_b, mut val_b, mut rew_b, mut done_b) = (vec![], vec![], vec![], vec![]);
        let mut episodes = vec![];
        let mut obs = self.observe();
        for _ in 0..n_steps {
            let (a, logp, v) = agent.act(&obs, &mut self.rng);
            let mut rew = vec![0.0f64; e];
            let mut ended = vec![];
            for (i, r) in self.rockets.iter_mut().enumerate() {
                let row = a.row(i);
                rew[i] = r.step([row[0] as f64, row[1] as f64, row[2] as f64]);
                if r.done {
                    ended.push(i);
                }
            }
            let mut dones = vec![0.0f32; e];
            if !ended.is_empty() {
                // out of time isn't the end of the world: count what would come next
                let timeouts: Vec<usize> =
                    ended.iter().copied().filter(|&i| self.rockets[i].result == Some(Outcome::Timeout)).collect();
                if !timeouts.is_empty() {
                    let o = Tensor::new(
                        &[timeouts.len(), OBS_DIM],
                        timeouts.iter().flat_map(|&i| self.rockets[i].observe()).collect(),
                    );
                    for (&i, v) in timeouts.iter().zip(agent.value(&o)) {
                        rew[i] += (GAMMA as f32 * v) as f64;
                    }
                }
                for &i in &ended {
                    episodes.push((self.levels[i], self.rockets[i].result.unwrap()));
                    dones[i] = 1.0;
                }
                self.reset_many(&ended);
            }
            let new_obs = self.observe();
            obs_b.push(obs);
            act_b.push(a);
            logp_b.push(logp);
            val_b.push(v);
            rew_b.push(rew.iter().map(|&r| r as f32).collect::<Vec<f32>>());
            done_b.push(dones);
            next_b.push(new_obs.clone()); // for the smoothness penalty; ignored where a flight ended
            obs = new_obs;
        }
        let last_v = agent.value(&obs);
        let (adv, ret) = gae(&rew_b, &val_b, &done_b, &last_v);
        let cat =
            |ts: Vec<Tensor>, w: usize| Tensor::new(&[n_steps * e, w], ts.into_iter().flat_map(|t| t.data).collect());
        let batch = Batch {
            obs: cat(obs_b, OBS_DIM),
            act: cat(act_b, ACT_DIM),
            logp: logp_b.concat(),
            adv: adv.concat(),
            ret: ret.concat(),
            obs_next: cat(next_b, OBS_DIM),
            has_next: done_b.concat().iter().map(|d| 1.0 - d).collect(),
        };
        (batch, episodes)
    }
}

/// 1234567 -> "1,234,567", like Python's f"{n:,}".
pub fn commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn concat(parts: Vec<Batch>) -> Batch {
    let t = |f: &dyn Fn(&Batch) -> &Tensor| {
        let w = f(&parts[0]).cols();
        let data: Vec<f32> = parts.iter().flat_map(|b| f(b).data.iter().copied()).collect();
        Tensor::new(&[data.len() / w, w], data)
    };
    let v = |f: &dyn Fn(&Batch) -> &Vec<f32>| parts.iter().flat_map(|b| f(b).iter().copied()).collect::<Vec<f32>>();
    Batch {
        obs: t(&|b| &b.obs),
        act: t(&|b| &b.act),
        logp: v(&|b| &b.logp),
        adv: v(&|b| &b.adv),
        ret: v(&|b| &b.ret),
        obs_next: t(&|b| &b.obs_next),
        has_next: v(&|b| &b.has_next),
    }
}

pub struct Trainer {
    pub brain: PathBuf,
    pub opts: Options,
    pub n_workers: usize,
    pub envs_per_worker: usize,
    pub seed: u64,
    pub agent: Agent,
    pub progress: Map<String, Value>, // progress.json, keeping any keys this version doesn't know
    pub hist: BTreeMap<usize, VecDeque<bool>>,
    pub window: usize,
    pub sps: f64,
    workers: Vec<EnvSet>,
    lock: Option<brain::Lock>,
    pub good: Option<(Vec<Tensor>, f64, usize)>, // weights, exam score and level of the last brain that passed the exam
    pub put_backs: u32,                          // put-backs in a row since the last good brain was set
    good_std: Option<Tensor>,                    // SAC's noise level with the last good brain
    pub es: Option<Es>,
    pub sac: Option<Sac>,
    rng: Rng,
    log: Box<dyn FnMut(String) + Send>,
    #[cfg(not(target_arch = "wasm32"))]
    gpu: Option<crate::gpu::Learner>,
    #[cfg(not(target_arch = "wasm32"))]
    compare: bool, // Auto: time one CPU round against one GPU round
    #[cfg(not(target_arch = "wasm32"))]
    cpu_learn: Option<f64>, // seconds that CPU round took
}

impl Trainer {
    pub fn new(
        brain_dir: &Path,
        n_workers: Option<usize>,
        seed: Option<u64>,
        opts: Options,
        log: Box<dyn FnMut(String) + Send>,
    ) -> std::io::Result<Self> {
        crate::files::create_dir_all(&brain_dir.join("checkpoints"))?;
        let cpus = std::thread::available_parallelism().map_or(2, |n| n.get());
        // ES and SAC fly one big batch in one thread
        let n_workers = if opts.method == Method::Ppo { n_workers.unwrap_or((cpus - 1).clamp(1, 32)) } else { 1 };
        // split one fixed-size learning round across the workers instead of growing it with them
        let envs_per_worker = (BATCH_TARGET.div_ceil(n_workers * ROLLOUT_STEPS)).max(2);
        let seed = seed.unwrap_or_else(|| {
            web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) % 100_000
        });
        brain::check_brain(brain_dir)?;
        let agent = Agent::new(OBS_DIM, ACT_DIM, &brain::brain_shape(brain_dir), &mut Rng::new(seed));
        let progress = json!({"timesteps": 0, "episodes": 0, "landings": 0, "level": 1, "updates": 0, "hist": {},
            "next_ckpt": 0})
        .as_object()
        .unwrap()
        .clone();
        let mut t = Trainer {
            brain: brain_dir.to_path_buf(),
            opts,
            n_workers,
            envs_per_worker,
            seed,
            agent,
            progress,
            hist: BTreeMap::new(),
            window: 0,
            sps: 0.0,
            workers: vec![],
            lock: None,
            good: None,
            put_backs: 0,
            good_std: None,
            es: None,
            sac: None,
            rng: Rng::new(seed ^ 0x5eed),
            log,
            #[cfg(not(target_arch = "wasm32"))]
            gpu: None,
            #[cfg(not(target_arch = "wasm32"))]
            compare: false,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_learn: None,
        };
        t.load()?;
        match t.opts.method {
            Method::Ppo => t.open_gpu(),
            Method::Es => {
                t.es = Some(Es::new(&t.agent, Rng::new(seed)));
                t.open_gpu();
            }
            Method::Sac => {
                let mut sac = Sac::new(&t.agent, Rng::new(seed), CPU_SETUP, seed);
                let (path, steps) = (t.sac_path(), t.get("timesteps"));
                let why = if crate::files::exists(&path) { sac.load(&path, steps) } else { String::new() };
                if !why.is_empty() {
                    (t.log)(format!(
                        "SAC's saved critics couldn't be used ({why}), so they start fresh. The brain itself is kept."
                    ));
                }
                if sac.hold > 0 && steps > 0 {
                    (t.log)("SAC is taking over this brain: its critics learn first, then it keeps the brain close to how it \
                        flies now while it takes over."
                        .into());
                }
                t.sac = Some(sac);
            }
        }
        // thousands of rockets finish 150 flights a level in a blink; let the window cover a round of every rocket
        let counted = if t.opts.method == Method::Es { t.rockets() / es::CLEAN } else { t.rockets() };
        t.window = PASS_WINDOW.max(counted);
        let saved = t.progress["hist"].as_object().cloned().unwrap_or_default();
        for (k, v) in saved {
            // an old Sandbox scenario's results say nothing about the next one
            if let (Ok(level @ 1..), Some(v)) = (k.parse::<usize>(), v.as_array()) {
                let h = t.hist.entry(level).or_default();
                for x in v {
                    h.push_back(x.as_bool().unwrap_or(false));
                    if h.len() > t.window {
                        h.pop_front();
                    }
                }
            }
        }
        Ok(t)
    }

    fn get(&self, k: &str) -> u64 {
        self.progress.get(k).and_then(Value::as_u64).unwrap_or(0)
    }
    fn set(&mut self, k: &str, v: u64) {
        self.progress.insert(k.into(), v.into());
    }
    pub fn level(&self) -> usize {
        self.get("level").max(1) as usize
    }

    fn load(&mut self) -> std::io::Result<()> {
        let (st, pj) = (self.brain.join("state.npz"), self.brain.join("progress.json"));
        if crate::files::exists(&st) && crate::files::exists(&pj) {
            self.agent.load_state(&npz::read(&st)?).map_err(std::io::Error::other)?;
            let p: Value = serde_json::from_str(&crate::files::read_to_string(&pj)?).map_err(std::io::Error::other)?;
            for (k, v) in p.as_object().cloned().unwrap_or_default() {
                self.progress.insert(k, v);
            }
        }
        Ok(())
    }

    pub fn sac_path(&self) -> PathBuf {
        self.brain.join("sac.npz")
    }

    pub fn save(&mut self) -> std::io::Result<()> {
        if let Some(sac) = &self.sac {
            sac.save(&self.sac_path(), self.get("timesteps"))?;
        }
        let hist: Map<String, Value> = self.hist.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
        self.progress.insert("hist".into(), Value::Object(hist));
        npz::write(&self.brain.join("state.npz"), &self.agent.state())?;
        brain::save_json(&self.brain.join("progress.json"), &Value::Object(self.progress.clone()))?;
        brain::save_shape(&self.brain, &self.agent.hidden)?;
        self.agent.export_policy(&self.brain.join("policy.npz"), &self.meta(), self.opts.method == Method::Ppo)
    }

    pub fn meta(&self) -> Value {
        json!({"obs_dim": OBS_DIM, "hidden": self.agent.hidden, "timesteps": self.get("timesteps"),
            "episodes": self.get("episodes"), "landings": self.get("landings"), "level": self.get("level"),
            "updates": self.get("updates"), "rates": self.rates()})
    }

    /// Recent landing rate per level, rounded to 3 places like Python's round(x, 3).
    pub fn rates(&self) -> Map<String, Value> {
        self.hist
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| {
                let m = v.iter().filter(|&&x| x).count() as f64 / v.len() as f64;
                (k.to_string(), json!((m * 1000.0).round_ties_even() / 1000.0))
            })
            .collect()
    }

    fn rate_map(&self) -> HashMap<usize, f64> {
        self.rates().iter().map(|(k, v)| (k.parse().unwrap(), v.as_f64().unwrap())).collect()
    }

    /// How many rockets fly at once.
    pub fn rockets(&self) -> usize {
        match self.opts.method {
            Method::Es => es::rockets(&self.agent),
            Method::Sac => CPU_SETUP.envs,
            Method::Ppo if self.n_workers <= 1 => LOCAL_ENVS,
            Method::Ppo => self.n_workers * self.envs_per_worker,
        }
    }

    pub fn start_workers(&mut self) -> Result<(), String> {
        self.lock = Some(
            brain::take_lock(&self.brain)
                .ok_or("This brain is already being trained by another window or train.py.")?,
        );
        self.workers = if self.n_workers <= 1 {
            vec![EnvSet::new(self.rockets(), self.seed, &self.opts)]
        } else {
            (0..self.n_workers)
                .map(|i| EnvSet::new(self.envs_per_worker, self.seed * 100 + i as u64, &self.opts))
                .collect()
        };
        Ok(())
    }

    pub fn stop_workers(&mut self) {
        self.workers.clear();
        self.lock = None;
    }

    fn collect(&mut self) -> (Batch, Vec<(usize, Outcome)>) {
        let (level, rates) = (self.level(), self.rate_map());
        let agent = &self.agent;
        type Job<'a> = Box<dyn FnOnce() -> (Batch, Vec<(usize, Outcome)>) + Send + 'a>;
        let jobs: Vec<Job> = self
            .workers
            .iter_mut()
            .map(|w| {
                (w.max_level, w.rates) = (level, rates.clone());
                Box::new(move || w.rollout(agent, ROLLOUT_STEPS)) as Job
            })
            .collect();
        let parts = crate::run_all(jobs);
        let mut eps = vec![];
        let mut batches = vec![];
        for (b, e) in parts {
            batches.push(b);
            eps.extend(e);
        }
        (concat(batches), eps)
    }

    /// One round: fly, learn, maybe level up.
    pub fn iterate(&mut self) -> std::io::Result<()> {
        if self.good.is_none() {
            self.guard(); // remember the brain as it came in
        }
        let t0 = Instant::now();
        let (n, episodes) = match self.opts.method {
            Method::Ppo => {
                let (batch, episodes) = self.collect();
                self.learn_ppo(&batch);
                (batch.obs.rows() as u64, episodes)
            }
            _ => {
                let (level, rates) = (self.level(), self.rate_map());
                let envs = &mut self.workers[0];
                (envs.max_level, envs.rates) = (level, rates);
                if let Some(es) = &mut self.es {
                    #[cfg(not(target_arch = "wasm32"))]
                    let gpu = self.gpu.as_ref().filter(|_| !(self.compare && self.cpu_learn.is_none()));
                    #[cfg(target_arch = "wasm32")]
                    let gpu: Option<&es::Gpu> = None;
                    let (on_gpu, t) = (gpu.is_some(), Instant::now());
                    match es.train(&mut self.agent, envs, gpu) {
                        Ok((n, eps, _)) => {
                            self.timed(on_gpu, t.elapsed().as_secs_f64());
                            (n, eps)
                        }
                        Err(e) => {
                            #[cfg(not(target_arch = "wasm32"))]
                            self.gpu_failed(&e);
                            #[cfg(target_arch = "wasm32")]
                            let _ = e;
                            (0, vec![])
                        }
                    }
                } else {
                    let (n, eps, _) = self.sac.as_mut().unwrap().train(&mut self.agent, envs);
                    (n, eps)
                }
            }
        };
        for (level, result) in episodes {
            let ok = result == Outcome::Landed;
            let h = self.hist.entry(level).or_default();
            h.push_back(ok);
            if h.len() > self.window {
                h.pop_front();
            }
            self.set("episodes", self.get("episodes") + 1);
            self.set("landings", self.get("landings") + ok as u64);
        }
        self.set("timesteps", self.get("timesteps") + n);
        self.set("updates", self.get("updates") + 1);
        self.sps = n as f64 / t0.elapsed().as_secs_f64().max(1e-6);
        let level = self.level();
        let mut leveled = false;
        if let Some(h) = self.hist.get(&level) {
            let rate = h.iter().filter(|&&x| x).count() as f64 / h.len().max(1) as f64;
            if level < TOP_LEVEL && h.len() >= self.window && rate >= PASS_RATE[level - 1] {
                self.set("level", level as u64 + 1);
                leveled = true;
                let msg = format!(
                    "Level up: {} {} at {} steps",
                    level + 1,
                    LEVEL_NAMES[level],
                    commas(self.get("timesteps"))
                );
                (self.log)(msg);
            }
        }
        if self.get("timesteps") >= self.get("next_ckpt") {
            self.set("next_ckpt", self.get("timesteps") + CKPT_EVERY);
            let path = self.brain.join("checkpoints").join(format!("ckpt_{:010}.npz", self.get("timesteps")));
            self.agent.export_policy(&path, &self.meta(), false)?;
        }
        if self.get("updates").is_multiple_of(5) || leveled {
            self.guard();
            self.save()?;
        }
        Ok(())
    }

    fn learn_ppo(&mut self, batch: &Batch) -> Stats {
        let ts = self.get("timesteps") as f64;
        // learning rate eases from 3e-4 to 1e-4 over the first 30M steps, then stays put
        self.agent.opt.lr = 3e-4 - 2e-4 * (ts / 30e6).min(1.0);
        // smooth-control training starts once landing is learned (level 2), easing in over 2M steps
        self.agent.caps_scale = if self.level() >= 2 {
            if !self.progress.contains_key("caps_from") {
                self.progress.insert("caps_from".into(), json!(self.get("timesteps")));
            }
            ((ts - self.get("caps_from") as f64) / 2e6).min(1.0)
        } else {
            0.0
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gpu) = self.gpu.as_ref().filter(|_| !(self.compare && self.cpu_learn.is_none())) {
            let t = Instant::now();
            match gpu.update(&mut self.agent, batch, 6, 1024, &mut self.rng) {
                Ok(s) => {
                    self.timed(true, t.elapsed().as_secs_f64());
                    return s;
                }
                Err(e) => self.gpu_failed(&e),
            }
        }
        let t = Instant::now();
        let s = self.agent.update(batch, 6, 1024, None, &mut self.rng);
        self.timed(false, t.elapsed().as_secs_f64());
        s
    }

    /// Auto: the first round runs on the processor, the second on the graphics card; keep the faster.
    fn timed(&mut self, on_gpu: bool, secs: f64) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.compare {
            let Some(cpu) = self.cpu_learn else {
                self.cpu_learn = Some(secs);
                return;
            };
            if !on_gpu {
                return;
            }
            self.compare = false;
            let name = self.gpu.as_ref().map_or(String::new(), |g| g.name.clone());
            let (cpu_ms, gpu_ms, what) = (cpu * 1000.0, secs * 1000.0, self.opts.method.name());
            if secs < cpu {
                (self.log)(format!(
                    "{what} runs on the graphics card: {gpu_ms:.0} ms a round vs {cpu_ms:.0} ms on the processor ({name})."
                ));
            } else {
                (self.log)(format!(
                    "The processor is faster for {what} here ({cpu_ms:.0} ms a round vs {gpu_ms:.0} ms on {name}), so \
                    training stays on it."
                ));
                self.gpu = None;
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (on_gpu, secs);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn gpu_failed(&mut self, e: &str) {
        (self.log)(format!("The graphics card stopped working for training ({e}), so it carries on on the processor."));
        self.gpu = None;
    }

    /// Settings' Training device: open the graphics card (PPO's learning step, Evolution's flying) unless the CPU
    /// was picked.
    fn open_gpu(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.opts.device != Device::Cpu {
            match crate::gpu::Learner::new(self.opts.device == Device::Gpu) {
                Ok(g) => {
                    if self.opts.device == Device::Gpu {
                        (self.log)(format!("Training uses the graphics card ({}).", g.name));
                    }
                    self.compare = self.opts.device == Device::Auto;
                    self.gpu = Some(g);
                }
                Err(e) if self.opts.device == Device::Gpu => (self.log)(format!(
                    "No graphics card could be used for training ({e}), so it learns on the processor."
                )),
                Err(_) => {}
            }
        }
    }

    /// Landing rate of the brain itself (no exploring noise) on fixed layouts of the unlocked levels.
    pub fn exam(&self) -> f64 {
        let mut envs = EnvSet::new(EXAM_ROCKETS, 12345, &self.opts);
        envs.max_level = self.level();
        envs.reset_many(&(0..EXAM_ROCKETS).collect::<Vec<_>>());
        let (mut alive, mut landed) = (vec![true; EXAM_ROCKETS], 0);
        while alive.iter().any(|&a| a) {
            let (mu, _) = forward(self.agent.actor(), &envs.observe());
            let mut done = vec![];
            for (i, r) in envs.rockets.iter_mut().enumerate() {
                let m = mu.row(i);
                r.step([m[0].clamp(-1.0, 1.0) as f64, m[1].clamp(-1.0, 1.0) as f64, m[2].clamp(-1.0, 1.0) as f64]);
                if r.done {
                    if alive[i] {
                        landed += (r.result == Some(Outcome::Landed)) as usize;
                        alive[i] = false;
                    }
                    done.push(i);
                }
            }
            envs.reset_many(&done); // finished rockets fly on out of the count
        }
        landed as f64 / EXAM_ROCKETS as f64
    }

    /// Put back the last good brain if this one flies much worse on the exam; else maybe make it the last good one.
    pub fn guard(&mut self) {
        let score = self.exam();
        self.judge(score);
    }

    /// The guard's decision for one exam score. A lucky test flight can make one brain look far better than
    /// anything PPO makes after it; after GIVE_UP put-backs in a row the new brain is trusted instead.
    pub fn judge(&mut self, score: f64) {
        let level = self.level();
        match &self.good {
            Some((_, g, l)) if *l == level && score < g - WORSE && self.put_backs >= GIVE_UP => {
                let msg = format!(
                    "The last good brain's {:.0}% looks like a lucky test flight (put back {} times in a row), \
                     so training carries on from the new brain ({:.0}%).",
                    g * 100.0,
                    self.put_backs,
                    score * 100.0
                );
                (self.log)(msg);
                self.remember_good(score, level);
            }
            Some((w, g, l)) if *l == level && score < g - WORSE => {
                for (p, q) in self.agent.params.iter_mut().zip(w) {
                    p.data.copy_from_slice(&q.data);
                }
                if let (Some(sac), Some(std)) = (&mut self.sac, &self.good_std) {
                    sac.log_std = std.clone();
                    sac.take_over(&self.agent);
                }
                let msg = format!(
                    "{} was making the brain worse ({:.0}% landed on the test flight, down from {:.0}%), \
                     so the last good brain was put back.",
                    self.opts.method.name(),
                    score * 100.0,
                    g * 100.0
                );
                (self.log)(msg);
                self.put_backs += 1;
            }
            Some((_, g, l)) if *l == level && score < g - SLIP => {}
            _ => self.remember_good(score, level),
        }
    }

    fn remember_good(&mut self, score: f64, level: usize) {
        self.good = Some((self.agent.params.clone(), score, level));
        self.good_std = self.sac.as_ref().map(|s| s.log_std.clone());
        self.put_backs = 0;
    }
}

/// Change the brain's hidden layers (the Brain tab's brain builder). Growing keeps what it has learned
/// (nn::grow_mlp); shrinking starts a fresh brain. Returns "same", "grown" or "reset". Training must be stopped.
pub fn resize_brain(dir: &Path, hidden: &[usize], seed: u64) -> std::io::Result<&'static str> {
    let old = brain::brain_shape(dir);
    if hidden == old {
        return Ok("same");
    }
    let state = dir.join("state.npz");
    if !(crate::files::exists(&state) && crate::nn::can_grow(&old, hidden)) {
        brain::reset_brain(dir);
        brain::save_shape(dir, hidden)?;
        return Ok("reset");
    }
    let d = npz::read(&state)?;
    let n = 2 * (old.len() + 1);
    let params = (0..2 * n + 1)
        .map(|i| d.get(&format!("p{i}")).and_then(npz::Array::f32).map(|(s, v)| Tensor::new(s, v.to_vec())))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "state.npz is incomplete"))?;
    let mut rng = Rng::new(seed);
    let mut agent = Agent::new(OBS_DIM, ACT_DIM, hidden, &mut rng);
    let mut grown = crate::nn::grow_mlp(&params[..n], &old, hidden, &mut rng);
    grown.extend(crate::nn::grow_mlp(&params[n..2 * n], &old, hidden, &mut rng));
    grown.push(params[2 * n].clone());
    for (p, q) in agent.params.iter_mut().zip(grown) {
        p.data = q.data; // fresh optimiser memory: the old one doesn't fit the new shapes
    }
    npz::write(&state, &agent.state())?;
    brain::save_shape(dir, hidden)?;
    // re-export policy.npz so Watch and the Brain tab use the new shape
    Trainer::new(dir, Some(1), None, Options::default(), Box::new(|_| {}))?.save()?;
    Ok("grown")
}
