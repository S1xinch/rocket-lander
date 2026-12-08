//! PPO learning on the graphics card (wgpu compute, f32). The flying stays on the CPU threads; this runs
//! Agent::update's maths on the GPU: the same minibatches, the same random numbers, the same Adam steps. Only the
//! order of float additions differs. The Agent stays the master copy: weights and Adam state go up at the start
//! of every update and come back at the end, so training can switch between CPU and GPU at any round.

use crate::levels::Rng;
use crate::nn::Tensor;
use crate::ppo::{Agent, Batch, CAPS_NOISE, CAPS_SPACE, CAPS_TIME, Stats};
use std::sync::{Arc, Mutex};

const SLOT: u64 = 256; // uniform slot stride (minUniformBufferOffsetAlignment)
const STATS: usize = 6; // per minibatch: sums of min term, clipped, kl, value error^2, caps time, caps space
const CLIP: f64 = 0.2;
const MAX_GRAD: f64 = 0.5;

pub struct Learner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipes: [wgpu::ComputePipeline; 7], // one per Pipe, in its order
    error: Arc<Mutex<Option<String>>>,
    arena: Mutex<Option<wgpu::Buffer>>, // kept from round to round; replaced only when it is too small
    pub name: String,
}

#[derive(Clone, Copy)]
enum Pipe {
    Gemm,
    Colsum,
    Gather,
    Loss,
    Norm,
    Adam,
    Pop,
}

/// One dispatch: which kernel, its uniform slot, and how many workgroups.
struct Op {
    pipe: Pipe,
    slot: u32,
    groups: (u32, u32),
}

/// Records dispatches and their uniforms for one submit.
struct Rec {
    ops: Vec<Op>,
    uni: Vec<u8>,
}

impl Rec {
    fn push(&mut self, pipe: Pipe, u: &[u32], f: [f32; 4], groups: (u32, u32)) {
        let mut slot = [0u8; SLOT as usize];
        for (i, v) in u.iter().enumerate() {
            slot[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in f.iter().enumerate() {
            slot[96 + i * 4..100 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        self.ops.push(Op { pipe, slot: self.ops.len() as u32, groups });
        self.uni.extend_from_slice(&slot);
    }

    /// C[m, n] = alpha op(A) op(B) + beta C, epilogue: 0 none, 1 bias + tanh, 2 bias, 3 times (1 - aux^2).
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        a: usize,
        ta: bool,
        b: usize,
        tb: bool,
        c: usize,
        beta: f32,
        epi: u32,
        aux: usize,
    ) {
        let flags = ta as u32 | (tb as u32) << 1 | epi << 2;
        let u = [m, n, k, 0, a, b, c, aux].map(|v| v as u32);
        let u = [u[0], u[1], u[2], flags, u[4], u[5], u[6], u[7]];
        self.push(Pipe::Gemm, &u, [1.0, beta, 0.0, 0.0], (n.div_ceil(64) as u32, m.div_ceil(64) as u32));
    }

    fn colsum(&mut self, rows: usize, cols: usize, stride: usize, src: usize, dst: usize, beta: f32) {
        let u = [rows, cols, stride, src, dst].map(|v| v as u32);
        self.push(Pipe::Colsum, &u, [0.0, beta, 0.0, 0.0], (cols.div_ceil(64) as u32, 1));
    }

    fn gather(&mut self, rows: usize, cols: usize, src: usize, idx: usize, dst: usize, noise: Option<usize>) {
        let u = [rows, cols, src, idx, dst, noise.is_some() as usize, noise.unwrap_or(0)].map(|v| v as u32);
        self.push(Pipe::Gather, &u, [0.0; 4], groups_1d(rows * cols));
    }
}

/// Workgroups of 256 for n items, spread over two dimensions past the 65535 limit.
fn groups_1d(n: usize) -> (u32, u32) {
    let g = n.div_ceil(256) as u32;
    if g <= 65535 { (g.max(1), 1) } else { (65535, g.div_ceil(65535)) }
}

/// A bump allocator over the one big buffer, in f32s.
#[derive(Default)]
struct Arena(usize);

impl Arena {
    fn take(&mut self, n: usize) -> usize {
        let at = self.0;
        self.0 += n.div_ceil(64) * 64;
        at
    }
}

/// Where one network's weights and gradients live, and its layer widths.
struct Net {
    w: Vec<usize>, // weight offsets (bias offset = w + in * out)
    g: Vec<usize>, // matching gradient offsets
    sizes: Vec<usize>,
}

impl Net {
    fn new(params: &[Tensor], p: usize, g: usize, at: &mut usize) -> Net {
        let mut net = Net { w: vec![], g: vec![], sizes: vec![params[0].shape[0]] };
        for pair in params.chunks(2) {
            net.w.push(p + *at);
            net.g.push(g + *at);
            net.sizes.push(pair[0].shape[1]);
            *at += pair[0].data.len() + pair[1].data.len();
        }
        net
    }

    fn acts(&self, rows: usize, ar: &mut Arena) -> Vec<usize> {
        self.sizes.iter().map(|s| ar.take(rows * s)).collect()
    }

    /// acts[0] holds the input; fills the rest.
    fn forward(&self, r: &mut Rec, rows: usize, acts: &[usize]) {
        let n = self.w.len();
        for i in 0..n {
            let (din, dout) = (self.sizes[i], self.sizes[i + 1]);
            let epi = if i < n - 1 { 1 } else { 2 };
            r.gemm(rows, dout, din, acts[i], false, self.w[i], false, acts[i + 1], 0.0, epi, self.w[i] + din * dout);
        }
    }

    /// Weight gradients for grad_out at the output, added to what is there when `add`. Uses g1/g2 as scratch.
    #[allow(clippy::too_many_arguments)]
    fn backward(&self, r: &mut Rec, rows: usize, acts: &[usize], grad_out: usize, add: bool, g1: usize, g2: usize) {
        let beta = add as u32 as f32;
        let mut g = grad_out;
        for i in (0..self.w.len()).rev() {
            let (din, dout) = (self.sizes[i], self.sizes[i + 1]);
            r.gemm(din, dout, rows, acts[i], true, g, false, self.g[i], beta, 0, 0);
            r.colsum(rows, dout, dout, g, self.g[i] + din * dout, beta);
            if i > 0 {
                let next = if g == g1 { g2 } else { g1 };
                r.gemm(rows, din, dout, g, false, self.w[i], true, next, 0.0, 3, acts[i]);
                g = next;
            }
        }
    }
}

impl Learner {
    /// The first GPU wgpu finds; `software` allows CPU emulations such as lavapipe (tests only).
    pub fn new(software: bool) -> Result<Learner, String> {
        pollster::block_on(Self::open(software))
    }

    async fn open(software: bool) -> Result<Learner, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu && !software {
            return Err(format!("only a software renderer ({})", info.name));
        }
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rl-gpu"),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| e.to_string())?;
        let error = Arc::new(Mutex::new(None));
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            e2.lock().unwrap().get_or_insert(e.to_string());
        }));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(112),
                    },
                ),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipe = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = ["gemm", "colsum", "gather", "ppo_loss", "grad_norm", "adam", "pop_layer"].map(pipe);
        let name = format!("{} ({:?})", info.name, info.backend);
        let learner = Learner { device, queue, layout, pipes, error, arena: Mutex::new(None), name };
        learner.check()?;
        Ok(learner)
    }

    fn check(&self) -> Result<(), String> {
        match self.error.lock().unwrap().take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn pipeline(&self, p: Pipe) -> &wgpu::ComputePipeline {
        &self.pipes[p as usize]
    }

    fn submit(&self, arena: &wgpu::Buffer, rec: &Rec) -> Result<(), String> {
        let uni = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: rec.uni.len().max(SLOT as usize) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&uni, 0, &rec.uni);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: arena.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uni,
                        offset: 0,
                        size: wgpu::BufferSize::new(112),
                    }),
                },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for op in &rec.ops {
                pass.set_pipeline(self.pipeline(op.pipe));
                pass.set_bind_group(0, &bg, &[op.slot * SLOT as u32]);
                pass.dispatch_workgroups(op.groups.0, op.groups.1, 1);
            }
        }
        self.queue.submit([enc.finish()]);
        self.check()
    }

    /// Copy f32s [at, at + n) back from the GPU (waits for the work before it).
    fn read(&self, arena: &wgpu::Buffer, at: usize, n: usize) -> Result<Vec<f32>, String> {
        let size = (n * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(arena, (at * 4) as u64, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        self.check()?;
        let out = bytes_f32(&staging.slice(..).get_mapped_range().map_err(|e| e.to_string())?);
        Ok(out)
    }

    /// Agent::update(batch, epochs, minibatch, None, rng) on the GPU.
    pub fn update(
        &self,
        agent: &mut Agent,
        batch: &Batch,
        epochs: usize,
        minibatch: usize,
        rng: &mut Rng,
    ) -> Result<Stats, String> {
        let n = batch.obs.rows();
        let (d, na) = (batch.obs.cols(), batch.act.cols());
        let mb = minibatch.min(n);
        let caps = agent.caps_scale > 0.0;
        let n_mb = n.div_ceil(mb);
        let total: usize = agent.params.iter().map(|t| t.data.len()).sum();

        // ---- lay out the buffer
        let mut ar = Arena::default();
        let (p, g, m, v) = (ar.take(total), ar.take(total), ar.take(total), ar.take(total));
        let clip_at = ar.take(1);
        let (obs, act, logp, adv, ret) = (ar.take(n * d), ar.take(n * na), ar.take(n), ar.take(n), ar.take(n));
        let (obs_next, has_next) = (ar.take(n * d), ar.take(n));
        let (idx, noise) = (ar.take(n), ar.take(n * d));
        let stats_at = ar.take(n_mb * STATS);
        let na_actor = agent.n_actor();
        let mut at = 0;
        let actor = Net::new(&agent.params[..na_actor], p, g, &mut at);
        let critic = Net::new(&agent.params[na_actor..agent.params.len() - 1], p, g, &mut at);
        let log_std = at;
        let (a_acts, c_acts) = (actor.acts(mb, &mut ar), critic.acts(mb, &mut ar));
        let (n_acts, s_acts) = if caps { (actor.acts(mb, &mut ar), actor.acts(mb, &mut ar)) } else { (vec![], vec![]) };
        let (g_act, g_logp, g_adv, g_ret, g_hn) =
            (ar.take(mb * na), ar.take(mb), ar.take(mb), ar.take(mb), ar.take(mb));
        let (d_mu, d_mu_n, d_mu_s, d_v) = (ar.take(mb * na), ar.take(mb * na), ar.take(mb * na), ar.take(mb));
        let s_rows = ar.take(mb * (na + STATS));
        let widest = *actor.sizes.iter().chain(&critic.sizes).max().unwrap();
        let (g1, g2) = (ar.take(mb * widest), ar.take(mb * widest));

        let size = (ar.0 * 4) as u64;
        let mut kept = self.arena.lock().unwrap();
        if kept.as_ref().is_none_or(|b| b.size() < size) {
            *kept = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("arena"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        let arena = kept.as_ref().unwrap();
        let put = |at: usize, data: &[f32]| self.queue.write_buffer(arena, (at * 4) as u64, &f32_bytes(data));
        let flat = |ts: &[Tensor]| ts.iter().flat_map(|t| t.data.iter().copied()).collect::<Vec<f32>>();
        put(p, &flat(&agent.params));
        put(m, &flat(&agent.opt.m));
        put(v, &flat(&agent.opt.v));
        let am = batch.adv.iter().map(|&a| a as f64).sum::<f64>() / n as f64;
        let am = am as f32;
        let sd = (batch.adv.iter().map(|a| ((a - am) * (a - am)) as f64).sum::<f64>() / n as f64) as f32;
        let sd = sd.sqrt();
        let adv_n: Vec<f32> = batch.adv.iter().map(|a| (a - am) / (sd + 1e-8)).collect();
        put(obs, &batch.obs.data);
        put(act, &batch.act.data);
        put(logp, &batch.logp);
        put(adv, &adv_n);
        put(ret, &batch.ret);
        put(obs_next, &batch.obs_next.data);
        put(has_next, &batch.has_next);

        let opt = &agent.opt;
        let consts = [opt.b1 as f32, opt.b2 as f32, opt.eps as f32].map(f32::to_bits);
        let ct = (CAPS_TIME * agent.caps_scale) as f32;
        let cs = (CAPS_SPACE * agent.caps_scale) as f32;
        let mut t = opt.t;
        let mut last = Stats::default();
        for _ in 0..epochs {
            let perm = rng.permutation(n);
            let mut nz = vec![];
            if caps {
                for chunk in perm.chunks(mb) {
                    nz.extend((0..chunk.len() * d).map(|_| (CAPS_NOISE * rng.normal()) as f32));
                }
            }
            put(idx, &perm.iter().map(|&i| f32::from_bits(i as u32)).collect::<Vec<f32>>());
            if caps {
                put(noise, &nz);
            }
            for (k, chunk) in perm.chunks(mb).enumerate() {
                // one submit per minibatch, not per epoch: the GPU switches to drawing the window between them
                let mut r = Rec { ops: vec![], uni: vec![] };
                let (rows, off) = (chunk.len(), k * mb);
                let ix = idx + off;
                r.gather(rows, d, obs, ix, a_acts[0], None);
                r.gather(rows, d, obs, ix, c_acts[0], None);
                r.gather(rows, na, act, ix, g_act, None);
                for (src, dst) in [(logp, g_logp), (adv, g_adv), (ret, g_ret)] {
                    r.gather(rows, 1, src, ix, dst, None);
                }
                actor.forward(&mut r, rows, &a_acts);
                critic.forward(&mut r, rows, &c_acts);
                if caps {
                    r.gather(rows, d, obs_next, ix, n_acts[0], None);
                    r.gather(rows, 1, has_next, ix, g_hn, None);
                    r.gather(rows, d, obs, ix, s_acts[0], Some(noise + off * d));
                    actor.forward(&mut r, rows, &n_acts);
                    actor.forward(&mut r, rows, &s_acts);
                }
                let (mu, mu_n, mu_s) =
                    (*a_acts.last().unwrap(), n_acts.last().copied().unwrap_or(0), s_acts.last().copied().unwrap_or(0));
                let u = [
                    rows,
                    na,
                    mu,
                    g_act,
                    g_logp,
                    g_adv,
                    g_ret,
                    *c_acts.last().unwrap(),
                    p + log_std,
                    d_mu,
                    s_rows,
                    d_v,
                    caps as usize,
                    mu_n,
                    mu_s,
                    g_hn,
                    d_mu_n,
                    d_mu_s,
                ]
                .map(|x| x as u32);
                let mut u = u.to_vec();
                u.extend([(CLIP as f32).to_bits(), ct.to_bits(), cs.to_bits()]);
                r.push(Pipe::Loss, &u, [0.0; 4], (rows.div_ceil(64) as u32, 1));
                actor.backward(&mut r, rows, &a_acts, d_mu, false, g1, g2);
                if caps {
                    actor.backward(&mut r, rows, &n_acts, d_mu_n, true, g1, g2);
                    actor.backward(&mut r, rows, &s_acts, d_mu_s, true, g1, g2);
                }
                critic.backward(&mut r, rows, &c_acts, d_v, false, g1, g2);
                r.colsum(rows, na, na + STATS, s_rows, g + log_std, 0.0);
                r.colsum(rows, STATS, na + STATS, s_rows + na, stats_at + k * STATS, 0.0);
                r.push(Pipe::Norm, &[g as u32, total as u32, clip_at as u32], [MAX_GRAD as f32, 0.0, 0.0, 0.0], (1, 1));
                t += 1;
                let (bc1, bc2) = ((1.0 - opt.b1.powi(t as i32)) as f32, (1.0 - opt.b2.powi(t as i32)) as f32);
                let u = [p, g, m, v, total, clip_at].map(|x| x as u32);
                let mut u = u.to_vec();
                u.extend(consts);
                r.push(Pipe::Adam, &u, [opt.lr as f32, bc1, bc2, 0.0], groups_1d(total));
                self.submit(arena, &r)?;
            }
            let sums = self.read(arena, stats_at, n_mb * STATS)?;
            let mut kl = 0.0;
            for (k, s) in sums.chunks(STATS).enumerate() {
                let b = perm.chunks(mb).nth(k).unwrap().len() as f64;
                let s: Vec<f64> = s.iter().map(|&x| x as f64).collect();
                last = Stats {
                    pi_loss: -s[0] / b,
                    clip_frac: s[1] / b,
                    approx_kl: s[2] / b,
                    v_loss: 0.5 * s[3] / b,
                    caps_time: ct as f64 * s[4] / b,
                    caps_space: cs as f64 * s[5] / b,
                };
                kl += last.approx_kl;
            }
            if kl / n_mb as f64 > 0.03 {
                break; // moved far enough; stop before overshooting (Agent::update without target_kl)
            }
        }
        // weights, gradients and Adam state sit next to each other: one read brings them all back
        let all = self.read(arena, p, v + total - p)?;
        let (back, back_m, back_v) = (&all[..total], &all[m - p..m - p + total], &all[v - p..]);
        let mut at = 0;
        for ((pt, mt), vt) in agent.params.iter_mut().zip(&mut agent.opt.m).zip(&mut agent.opt.v) {
            let k = pt.data.len();
            pt.data.copy_from_slice(&back[at..at + k]);
            mt.data.copy_from_slice(&back_m[at..at + k]);
            vt.data.copy_from_slice(&back_v[at..at + k]);
            at += k;
        }
        agent.opt.t = t;
        let last_p = agent.params.len() - 1;
        agent.params[last_p].data.iter_mut().for_each(|x| *x = x.clamp(-2.5, 0.5));
        Ok(last)
    }
}

/// The actor and critic for flying: every worker's rockets go through in one batch per step.
pub struct Policy<'a> {
    gpu: &'a Learner,
    arena: wgpu::Buffer,
    rec: Rec,
    obs: usize,
    mu: usize,
    v: usize,
    rows: usize,
    act: usize,
}

impl Learner {
    pub fn policy(&self, actor: &[Tensor], critic: &[Tensor], rows: usize) -> Result<Policy<'_>, String> {
        let mut ar = Arena::default();
        let total: usize = actor.iter().chain(critic).map(|t| t.data.len()).sum();
        let p = ar.take(total);
        let mut at = 0;
        let a_net = Net::new(actor, p, 0, &mut at);
        let c_net = Net::new(critic, p, 0, &mut at);
        let obs = ar.take(rows * a_net.sizes[0]);
        let hidden = |net: &Net, ar: &mut Arena| -> Vec<usize> {
            net.sizes[1..net.sizes.len() - 1].iter().map(|s| ar.take(rows * s)).collect()
        };
        let (a_h, c_h) = (hidden(&a_net, &mut ar), hidden(&c_net, &mut ar));
        let act = *a_net.sizes.last().unwrap();
        let (mu, v) = (ar.take(rows * act), ar.take(rows)); // next to each other: one read brings both back
        let arena = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("policy"),
            size: (ar.0 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let flat: Vec<f32> = actor.iter().chain(critic).flat_map(|t| t.data.iter().copied()).collect();
        self.queue.write_buffer(&arena, (p * 4) as u64, &f32_bytes(&flat));
        let mut rec = Rec { ops: vec![], uni: vec![] };
        let chain = |first: usize, mid: Vec<usize>, last: usize| [vec![first], mid, vec![last]].concat();
        a_net.forward(&mut rec, rows, &chain(obs, a_h, mu));
        c_net.forward(&mut rec, rows, &chain(obs, c_h, v));
        self.check()?;
        Ok(Policy { gpu: self, arena, rec, obs, mu, v, rows, act })
    }
}

impl Policy<'_> {
    /// Mean controls ([rows, act]) and values for every rocket's sensors ([rows, obs]).
    pub fn forward(&self, obs: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.gpu.queue.write_buffer(&self.arena, (self.obs * 4) as u64, &f32_bytes(obs));
        self.gpu.submit(&self.arena, &self.rec)?;
        let both = self.gpu.read(&self.arena, self.mu, self.v + self.rows - self.mu)?;
        let mu = both[..self.rows * self.act].to_vec();
        Ok((mu, both[self.v - self.mu..].to_vec()))
    }
}

/// Evolution's rockets, each flying its own nudged copy of the actor: rocket j < half flies p + sigma e[j],
/// half <= j < 2 half flies p - sigma e[j - half], the rest fly p itself (es.rs Es::train's layout). The
/// copies are never built: the kernel adds the nudge as it reads each weight.
pub struct Population<'a> {
    gpu: &'a Learner,
    arena: wgpu::Buffer,
    rec: Rec,
    obs: usize,
    out: usize,
    n: usize,
    act: usize,
}

impl Learner {
    /// `eps[i]` is [half, ..shape of params[i]], as Es::train draws it.
    pub fn population(
        &self,
        params: &[Tensor],
        eps: &[Vec<f32>],
        half: usize,
        n: usize,
        sigma: f32,
    ) -> Result<Population<'_>, String> {
        let mut ar = Arena::default();
        let p: Vec<usize> = params.iter().map(|t| ar.take(t.data.len())).collect();
        let e: Vec<usize> = eps.iter().map(|v| ar.take(v.len().max(1))).collect();
        let sizes: Vec<usize> =
            std::iter::once(params[0].shape[0]).chain(params.chunks(2).map(|w| w[0].shape[1])).collect();
        let acts: Vec<usize> = sizes.iter().map(|s| ar.take(n * s)).collect();
        let arena = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("population"),
            size: (ar.0 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        for (t, &at) in params.iter().zip(&p) {
            self.queue.write_buffer(&arena, (at * 4) as u64, &f32_bytes(&t.data));
        }
        for (v, &at) in eps.iter().zip(&e) {
            self.queue.write_buffer(&arena, (at * 4) as u64, &f32_bytes(v));
        }
        let mut rec = Rec { ops: vec![], uni: vec![] };
        let layers = params.len() / 2;
        for i in 0..layers {
            let (din, dout) = (sizes[i], sizes[i + 1]);
            let u = [
                n,
                din,
                dout,
                acts[i],
                acts[i + 1],
                p[2 * i],
                e[2 * i],
                p[2 * i + 1],
                e[2 * i + 1],
                half,
                (i < layers - 1) as usize,
            ];
            rec.push(Pipe::Pop, &u.map(|x| x as u32), [sigma, 0.0, 0.0, 0.0], groups_1d(n * dout));
        }
        self.check()?;
        Ok(Population { gpu: self, arena, rec, obs: acts[0], out: acts[layers], n, act: sizes[layers] })
    }
}

impl Population<'_> {
    /// Every rocket's mean controls ([n, act]) for their sensors ([n, obs]).
    pub fn act(&self, obs: &[f32]) -> Result<Vec<f32>, String> {
        self.gpu.queue.write_buffer(&self.arena, (self.obs * 4) as u64, &f32_bytes(obs));
        self.gpu.submit(&self.arena, &self.rec)?;
        self.gpu.read(&self.arena, self.out, self.n * self.act)
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}
