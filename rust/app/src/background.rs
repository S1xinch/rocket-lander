//! A loop that runs beside the app: on its own thread on a computer, and in a Web Worker in a browser (worker.js
//! runs a second copy of the app's wasm, which steps the job and sends back its messages and file changes).
//! Training and evolving both use it.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub trait Job: Send + 'static {
    /// One round. False when the job has ended by itself (an error).
    fn step(&mut self) -> bool;
    /// Save and report, after the last step.
    fn finish(self: Box<Self>);
}

#[cfg(not(target_arch = "wasm32"))]
pub struct Background {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Background {
    pub fn start(mut job: impl Job) -> Background {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) && job.step() {}
            Box::new(job).finish();
        });
        Background { stop, handle: Some(handle) }
    }

    pub fn running(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_finished())
    }

    /// Stop after the current round.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Stop and wait until the job has finished (saved).
    pub fn stop_and_wait(&mut self) {
        self.request_stop();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// The worker's job, and what turns its waiting messages into JSON.
#[cfg(target_arch = "wasm32")]
pub type Remote = (Option<Box<dyn Job>>, Box<dyn FnMut() -> Vec<serde_json::Value>>);

#[cfg(target_arch = "wasm32")]
pub struct Background {
    worker: web_sys::Worker,
    done: std::rc::Rc<std::cell::Cell<bool>>,
    _on_msg: wasm_bindgen::closure::Closure<dyn FnMut(web_sys::MessageEvent)>,
}

#[cfg(target_arch = "wasm32")]
impl Background {
    /// Start job `kind` (see web::worker_start) in a worker, with a copy of the files under `folder`.
    /// `deliver` gets each message; file changes go straight into the page's files.
    pub fn start_remote(
        kind: &str,
        spec: serde_json::Value,
        folder: &std::path::Path,
        deliver: impl Fn(&serde_json::Value) + 'static,
    ) -> Background {
        use rl_core::files;
        use wasm_bindgen::{JsCast, JsValue, closure::Closure};
        let opts = web_sys::WorkerOptions::new();
        opts.set_type(web_sys::WorkerType::Module);
        let worker = web_sys::Worker::new_with_options("worker.js", &opts).expect("couldn't start the worker");
        let done = std::rc::Rc::new(std::cell::Cell::new(false));
        let flag = done.clone();
        let on_msg = Closure::<dyn FnMut(_)>::new(move |e: web_sys::MessageEvent| {
            let data = e.data();
            let get = |k: &str| js_sys::Reflect::get(&data, &k.into()).unwrap_or(JsValue::UNDEFINED);
            for pair in js_sys::Array::from(&get("files")).iter() {
                let pair = js_sys::Array::from(&pair);
                let Some(path) = pair.get(0).as_string() else { continue };
                let bytes = pair.get(1);
                let _ = if bytes.is_null() {
                    files::remove_file(path.as_ref())
                } else {
                    files::write(path.as_ref(), &js_sys::Uint8Array::new(&bytes).to_vec())
                };
            }
            for m in js_sys::Array::from(&get("msgs")).iter() {
                if let Some(v) = m.as_string().and_then(|s| serde_json::from_str(&s).ok()) {
                    deliver(&v);
                }
            }
            if get("done").is_truthy() {
                flag.set(true);
            }
        });
        worker.set_onmessage(Some(on_msg.as_ref().unchecked_ref()));
        let mut list = vec![];
        let mut dirs = vec![folder.to_path_buf()];
        while let Some(d) = dirs.pop() {
            for p in files::list(&d) {
                match files::read(&p) {
                    Ok(b) => list.push(js_sys::Array::of2(
                        &p.to_string_lossy().as_ref().into(),
                        &js_sys::Uint8Array::from(&b[..]),
                    )),
                    Err(_) => dirs.push(p), // a folder
                }
            }
        }
        let msg = js_sys::Object::new();
        let set = |k: &str, v: &JsValue| js_sys::Reflect::set(&msg, &k.into(), v).unwrap();
        set("kind", &kind.into());
        set("spec", &spec.to_string().into());
        set("files", &list.into_iter().collect::<js_sys::Array>());
        worker.post_message(&msg).expect("couldn't reach the worker");
        Background { worker, done, _on_msg: on_msg }
    }

    pub fn running(&self) -> bool {
        !self.done.get()
    }

    /// Stop after the current round; the worker saves and reports on the way out.
    pub fn request_stop(&self) {
        let msg = js_sys::Object::new();
        js_sys::Reflect::set(&msg, &"stop".into(), &true.into()).unwrap();
        let _ = self.worker.post_message(&msg);
    }

    /// A page can't wait for its worker, so this ends it now: anything since its last save (at most 5 rounds of
    /// training, 10 s of evolving) is lost. Stop buttons use request_stop instead, which keeps everything.
    pub fn stop_and_wait(&mut self) {
        self.worker.terminate();
        self.done.set(true);
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for Background {
    fn drop(&mut self) {
        self.worker.terminate();
    }
}
