//! Training in the background while the app shows it (trainer.background in Python). The Python app ran it in its
//! own process; here it is a thread that owns the Trainer, with messages both ways.

use rl_core::nn::Tensor;
use rl_core::trainer::{Options, Trainer};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub enum Msg {
    Started { workers: usize, method: &'static str, meta: Value, log: Vec<String> },
    Update { meta: Value, sps: f64, weights: Vec<Tensor>, critic: Option<Vec<Tensor>>, log: Vec<String> },
    Error(String),
    Stopped { meta: Value },
}

pub struct Training {
    pub rx: Receiver<Msg>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Training {
    pub fn start(
        brain: PathBuf,
        workers: Option<usize>,
        opts: Options,
        repaint: impl Fn() + Send + 'static,
    ) -> Training {
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::spawn(move || {
            let logs = Arc::new(Mutex::new(Vec::<String>::new()));
            let sink = logs.clone();
            let take = || std::mem::take(&mut *logs.lock().unwrap());
            let method = opts.method;
            let mut tr =
                match Trainer::new(&brain, workers, None, opts, Box::new(move |m| sink.lock().unwrap().push(m))) {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = tx.send(Msg::Error(format!("Couldn't open the brain: {e}")));
                        return;
                    }
                };
            if let Err(e) = tr.start_workers() {
                let _ = tx.send(Msg::Error(e));
                return;
            }
            let _ =
                tx.send(Msg::Started { workers: tr.n_workers, method: method.name(), meta: tr.meta(), log: take() });
            let mut error = None;
            while !flag.load(Ordering::Relaxed) {
                if let Err(e) = tr.iterate() {
                    error = Some(format!("Stopped by an error: {e}."));
                    break;
                }
                let critic = (method == rl_core::trainer::Method::Ppo).then(|| tr.agent.critic().to_vec());
                let msg = Msg::Update {
                    meta: tr.meta(),
                    sps: tr.sps,
                    weights: tr.agent.actor().to_vec(),
                    critic,
                    log: take(),
                };
                if tx.send(msg).is_err() {
                    break;
                }
                repaint();
            }
            if error.is_none() {
                tr.guard();
            }
            if let Err(e) = tr.save() {
                error.get_or_insert(format!("Couldn't save the brain: {e}"));
            }
            tr.stop_workers();
            let _ = tx.send(Msg::Stopped { meta: tr.meta() });
            if let Some(e) = error {
                let _ = tx.send(Msg::Error(e));
            }
            repaint();
        });
        Training { rx, stop, handle: Some(handle) }
    }

    pub fn running(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_finished())
    }

    /// Ask it to stop after the current round; it saves on the way out.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Stop and wait until the brain is saved.
    pub fn stop_and_wait(&mut self) {
        self.request_stop();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
