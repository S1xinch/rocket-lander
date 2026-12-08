//! Training in the background while the app shows it (trainer.background in Python). The Python app ran it in its
//! own process; here it is a background job that owns the Trainer, with messages both ways.

use crate::background::{Background, Job};
use rl_core::nn::Tensor;
use rl_core::trainer::{Method, Options, Trainer};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

pub enum Msg {
    Started { workers: usize, method: &'static str, meta: Value, log: Vec<String> },
    Update { meta: Value, sps: f64, weights: Vec<Tensor>, critic: Option<Vec<Tensor>>, log: Vec<String> },
    Error(String),
    Stopped { meta: Value },
}

pub struct Training {
    pub rx: Receiver<Msg>,
    bg: Option<Background>,
}

struct Run {
    tr: Trainer,
    tx: Sender<Msg>,
    logs: Arc<Mutex<Vec<String>>>,
    error: Option<String>,
    repaint: Box<dyn Fn() + Send>,
}

impl Run {
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.logs.lock().unwrap())
    }
}

impl Job for Run {
    fn step(&mut self) -> bool {
        if let Err(e) = self.tr.iterate() {
            self.error = Some(format!("Stopped by an error: {e}."));
            return false;
        }
        let critic = (self.tr.opts.method == Method::Ppo).then(|| self.tr.agent.critic().to_vec());
        let msg = Msg::Update {
            meta: self.tr.meta(),
            sps: self.tr.sps,
            weights: self.tr.agent.actor().to_vec(),
            critic,
            log: self.take(),
        };
        let sent = self.tx.send(msg).is_ok();
        (self.repaint)();
        sent
    }

    fn finish(mut self: Box<Self>) {
        if self.error.is_none() {
            self.tr.guard();
        }
        if let Err(e) = self.tr.save() {
            self.error.get_or_insert(format!("Couldn't save the brain: {e}"));
        }
        self.tr.stop_workers();
        let _ = self.tx.send(Msg::Stopped { meta: self.tr.meta() });
        if let Some(e) = self.error.take() {
            let _ = self.tx.send(Msg::Error(e));
        }
        (self.repaint)();
    }
}

/// Open the brain and get ready to train; the receiver already holds Started, or the error.
fn begin(
    brain: &std::path::Path,
    workers: Option<usize>,
    opts: Options,
    repaint: Box<dyn Fn() + Send>,
) -> (Receiver<Msg>, Option<Run>) {
    let (tx, rx) = channel();
    let logs = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = logs.clone();
    let method = opts.method;
    let mut tr = match Trainer::new(brain, workers, None, opts, Box::new(move |m| sink.lock().unwrap().push(m))) {
        Ok(t) => t,
        Err(e) => {
            let _ = tx.send(Msg::Error(format!("Couldn't open the brain: {e}")));
            return (rx, None);
        }
    };
    if let Err(e) = tr.start_workers() {
        let _ = tx.send(Msg::Error(e));
        return (rx, None);
    }
    let run = Run { tr, tx, logs, error: None, repaint };
    let _ = run.tx.send(Msg::Started {
        workers: run.tr.n_workers,
        method: method.name(),
        meta: run.tr.meta(),
        log: run.take(),
    });
    (rx, Some(run))
}

// The web page trains in a worker and gets these messages as JSON.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn tensors_json(ts: &[Tensor]) -> Value {
    ts.iter().map(|t| json!({"shape": t.shape, "data": t.data})).collect()
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn tensors_from(v: &Value) -> Option<Vec<Tensor>> {
    v.as_array()?
        .iter()
        .map(|t| {
            let shape = t["shape"].as_array()?.iter().map(|n| n.as_u64().map(|n| n as usize)).collect::<Option<_>>()?;
            let data = t["data"].as_array()?.iter().map(|x| x.as_f64().map(|x| x as f32)).collect::<Option<_>>()?;
            Some(Tensor { shape, data })
        })
        .collect()
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn msg_json(m: &Msg) -> Value {
    match m {
        Msg::Started { workers, method, meta, log } => {
            json!({"started": {"workers": workers, "method": method, "meta": meta, "log": log}})
        }
        Msg::Update { meta, sps, weights, critic, log } => json!({"update": {
            "meta": meta, "sps": sps, "weights": tensors_json(weights),
            "critic": critic.as_deref().map(tensors_json), "log": log}}),
        Msg::Error(e) => json!({"error": e}),
        Msg::Stopped { meta } => json!({"stopped": meta}),
    }
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn msg_from(v: &Value) -> Option<Msg> {
    let log = |v: &Value| -> Vec<String> {
        v["log"].as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default()
    };
    if let Some(s) = v.get("started") {
        let method = Method::parse(match s["method"].as_str()? {
            "Evolution" => "es",
            "SAC" => "sac",
            _ => "ppo",
        });
        return Some(Msg::Started {
            workers: s["workers"].as_u64()? as usize,
            method: method.name(),
            meta: s["meta"].clone(),
            log: log(s),
        });
    }
    if let Some(u) = v.get("update") {
        return Some(Msg::Update {
            meta: u["meta"].clone(),
            sps: u["sps"].as_f64()?,
            weights: tensors_from(&u["weights"])?,
            critic: tensors_from(&u["critic"]),
            log: log(u),
        });
    }
    if let Some(e) = v.get("error") {
        return Some(Msg::Error(e.as_str()?.into()));
    }
    v.get("stopped").map(|m| Msg::Stopped { meta: m.clone() })
}

/// The worker's side: start training from what Training::start sent.
#[cfg(target_arch = "wasm32")]
pub fn remote(spec: &Value) -> crate::background::Remote {
    let brain = PathBuf::from(spec["brain"].as_str().unwrap_or_default());
    let workers = spec["workers"].as_u64().map(|n| n as usize);
    let (rx, run) = match Options::from_json(&spec["opts"]) {
        Ok(opts) => begin(&brain, workers, opts, Box::new(|| {})),
        Err(e) => {
            let (tx, rx) = channel();
            let _ = tx.send(Msg::Error(e));
            (rx, None)
        }
    };
    (run.map(|r| Box::new(r) as Box<dyn Job>), Box::new(move || rx.try_iter().map(|m| msg_json(&m)).collect()))
}

impl Training {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn start(
        brain: PathBuf,
        workers: Option<usize>,
        opts: Options,
        repaint: impl Fn() + Send + 'static,
    ) -> Training {
        let (rx, run) = begin(&brain, workers, opts, Box::new(repaint));
        Training { rx, bg: run.map(Background::start) }
    }

    /// In a browser the training runs in a worker, so the page stays smooth.
    #[cfg(target_arch = "wasm32")]
    pub fn start(
        brain: PathBuf,
        workers: Option<usize>,
        opts: Options,
        repaint: impl Fn() + Send + 'static,
    ) -> Training {
        let (tx, rx) = channel();
        let spec = json!({"brain": brain, "workers": workers, "opts": opts.to_json()});
        let bg = Background::start_remote("train", spec, &brain, move |v| {
            if let Some(m) = msg_from(v) {
                let _ = tx.send(m);
            }
            repaint();
        });
        Training { rx, bg: Some(bg) }
    }

    pub fn running(&self) -> bool {
        self.bg.as_ref().is_some_and(Background::running)
    }

    /// Ask it to stop after the current round; it saves on the way out.
    pub fn request_stop(&self) {
        if let Some(bg) = &self.bg {
            bg.request_stop();
        }
    }

    /// Stop and wait until the brain is saved.
    pub fn stop_and_wait(&mut self) {
        if let Some(bg) = &mut self.bg {
            bg.stop_and_wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_survive_a_trip_through_json() {
        let w = vec![Tensor { shape: vec![2, 3], data: vec![0.1, -2.5e-7, 3.0, 1.0 / 3.0, 0.0, -1.0] }];
        let m = Msg::Update {
            meta: json!({"level": 3}),
            sps: 1234.5,
            weights: w.clone(),
            critic: None,
            log: vec!["hi".into()],
        };
        let Some(Msg::Update { meta, sps, weights, critic, log }) = msg_from(&msg_json(&m)) else { panic!() };
        assert_eq!((meta, sps, critic.is_none(), log), (json!({"level": 3}), 1234.5, true, vec!["hi".to_string()]));
        assert_eq!((weights[0].shape.clone(), weights[0].data.clone()), (w[0].shape.clone(), w[0].data.clone()));
        let s = Msg::Started { workers: 1, method: "SAC", meta: json!({}), log: vec![] };
        assert!(matches!(msg_from(&msg_json(&s)), Some(Msg::Started { method: "SAC", workers: 1, .. })));
    }
}
