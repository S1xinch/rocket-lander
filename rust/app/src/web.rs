//! The web page: files come from browser storage (IndexedDB, through the small script in index.html) before the
//! app starts, and every change the app makes is stored back after each frame. The same wasm also runs in
//! worker.js, where worker_start and worker_step run training or evolution (background.rs).

use eframe::wasm_bindgen::{self, JsCast, prelude::*};
use rl_core::files;

#[wasm_bindgen]
extern "C" {
    /// Every stored file, as [path, Uint8Array] pairs.
    #[wasm_bindgen(js_namespace = rlStore, catch)]
    async fn load() -> Result<JsValue, JsValue>;
    /// Store a file, or remove it (None).
    #[wasm_bindgen(js_namespace = rlStore)]
    fn put(path: &str, bytes: Option<Vec<u8>>);
}

/// The app is laid out for at least 1000 x 820 points, so smaller screens (phones) show all of it, smaller.
pub fn fit(ctx: &eframe::egui::Context) {
    let w = web_sys::window().unwrap();
    let size = |v: Result<JsValue, JsValue>| v.ok().and_then(|v| v.as_f64()).unwrap_or(1000.0) as f32;
    let zoom = (size(w.inner_width()) / 1000.0).min(size(w.inner_height()) / 820.0).min(1.0);
    if (ctx.zoom_factor() - zoom).abs() > 0.001 {
        ctx.set_zoom_factor(zoom);
    }
}

pub fn store_changes() {
    for (path, bytes) in files::changes() {
        put(&path.to_string_lossy(), bytes);
    }
}

pub async fn start() {
    eframe::WebLogger::init(log::LevelFilter::Warn).ok();
    match load().await {
        Ok(list) => {
            for pair in js_sys::Array::from(&list).iter() {
                let pair = js_sys::Array::from(&pair);
                if let Some(path) = pair.get(0).as_string() {
                    files::preload(path.into(), Some(js_sys::Uint8Array::new(&pair.get(1)).to_vec()));
                }
            }
        }
        Err(e) => log::warn!("browser storage unavailable, nothing will be kept: {e:?}"),
    }
    let window = web_sys::window().unwrap();
    let open_tab = window.location().hash().ok().and_then(|h| h.strip_prefix("#selftest=")?.parse().ok());
    let document = window.document().unwrap();
    let canvas = document.get_element_by_id("app").unwrap().dyn_into::<web_sys::HtmlCanvasElement>().unwrap();
    let started = eframe::WebRunner::new()
        .start(
            canvas,
            eframe::WebOptions::default(),
            Box::new(move |cc| {
                crate::style::fonts(&cc.egui_ctx);
                Ok(Box::new(crate::Shell { app: crate::app::App::new(), open_tab }))
            }),
        )
        .await;
    if let Some(el) = document.get_element_by_id("loading") {
        match started {
            Ok(()) => el.remove(),
            Err(e) => el.set_text_content(Some(&format!("Rocket Lander couldn't start: {e:?}"))),
        }
    }
}

// ---------------------------------------------------------------- the worker's side
thread_local! {
    static JOB: std::cell::RefCell<Option<crate::background::Remote>> = const { std::cell::RefCell::new(None) };
}

/// {msgs: [JSON text], files: [[path, bytes or null]], done} for worker.js to post to the page.
fn report(done: bool) -> JsValue {
    let msgs: js_sys::Array = JOB.with_borrow_mut(|j| {
        j.as_mut().map(|(_, drain)| drain().iter().map(|m| JsValue::from(m.to_string())).collect()).unwrap_or_default()
    });
    let changed: js_sys::Array = files::changes()
        .into_iter()
        .map(|(p, b)| {
            let bytes = b.map_or(JsValue::NULL, |b| js_sys::Uint8Array::from(&b[..]).into());
            js_sys::Array::of2(&p.to_string_lossy().as_ref().into(), &bytes)
        })
        .collect();
    let out = js_sys::Object::new();
    for (k, v) in [("msgs", msgs.into()), ("files", changed.into()), ("done", done.into())] {
        js_sys::Reflect::set(&out, &k.into(), &v).unwrap();
    }
    out.into()
}

/// Load the page's files and start job `kind` ("train" or "evolve") from its JSON spec.
#[wasm_bindgen]
pub fn worker_start(kind: &str, spec: &str, list: js_sys::Array) -> JsValue {
    for pair in list.iter() {
        let pair = js_sys::Array::from(&pair);
        if let Some(path) = pair.get(0).as_string() {
            files::preload(path.into(), Some(js_sys::Uint8Array::new(&pair.get(1)).to_vec()));
        }
    }
    let spec: serde_json::Value = serde_json::from_str(spec).unwrap_or_default();
    let remote = match kind {
        "train" => crate::training::remote(&spec),
        _ => crate::creaturesview::remote(&spec),
    };
    let done = remote.0.is_none();
    JOB.set(Some(remote));
    report(done)
}

/// One round, or finish (save) when asked to stop or the job has ended.
#[wasm_bindgen]
pub fn worker_step(stop: bool) -> JsValue {
    let ended = JOB.with_borrow_mut(|j| {
        let Some((job, _)) = j else { return true };
        let Some(running) = job else { return true };
        if !stop && running.step() {
            return false;
        }
        job.take().unwrap().finish();
        true
    });
    report(ended)
}
