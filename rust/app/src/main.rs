//! Rocket Lander desktop app (eframe + wgpu). `--selftest <prefix>` saves a screenshot of each tab and quits.

mod app;
mod brainview;
mod creaturesview;
mod policy;
mod settings;
mod style;
mod theme;
mod training;
mod view;

use eframe::egui;
use std::sync::{Arc, Mutex};

struct Shell {
    app: app::App,
    selftest: Option<(String, usize, u32)>, // file prefix, tab index, frames waited on it
    shot: Arc<Mutex<Option<Arc<egui::ColorImage>>>>,
}

impl eframe::App for Shell {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.app.frame(ui);
        let ctx = ui.ctx().clone();
        let Some((prefix, tab, waited)) = &mut self.selftest else { return };
        if *tab >= app::SELFTEST.len() {
            return; // closing
        }
        if let Some(img) = self.shot.lock().unwrap().take() {
            let path = format!("{prefix}{tab}.png");
            let (w, h) = (img.resolution()[0] as u32, img.resolution()[1] as u32);
            let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
            if let Err(e) = save_png(&path, w, h, &rgba) {
                eprintln!("couldn't save {path}: {e}");
            }
            *tab += 1;
            *waited = 0;
            if *tab >= app::SELFTEST.len() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                return;
            }
        }
        *waited += 1;
        if *waited == 1 {
            self.app.selftest_tab(*tab, &ctx);
        } else if *waited == 90 {
            let shot = self.shot.clone();
            ctx.request_screenshot(move |img| *shot.lock().unwrap() = Some(img));
        }
    }

    fn on_exit(&mut self) {
        self.app.shutdown();
    }
}

/// A plain uncompressed-deflate PNG writer, so the selftest needs no image crate.
fn save_png(path: &str, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;
    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend((data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend(kind);
        out.extend(data);
        out.extend(crc32fast::hash(&out[start..]).to_be_bytes());
    }
    let mut raw = Vec::with_capacity(rgba.len() + h as usize);
    for row in rgba.chunks(w as usize * 4) {
        raw.push(0);
        raw.extend(row);
    }
    let mut z = ZlibEncoder::new(vec![], Compression::fast());
    z.write_all(&raw)?;
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = vec![];
    ihdr.extend(w.to_be_bytes());
    ihdr.extend(h.to_be_bytes());
    ihdr.extend([8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z.finish()?);
    chunk(&mut out, b"IEND", &[]);
    std::fs::write(path, out)
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    let selftest = args
        .iter()
        .position(|a| a == "--selftest")
        .map(|i| (args.get(i + 1).cloned().unwrap_or("selftest_".into()), 0, 0));
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Rocket Lander")
            .with_inner_size([1000.0, 820.0])
            .with_min_inner_size([1000.0, 820.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Rocket Lander",
        options,
        Box::new(move |cc| {
            style::fonts(&cc.egui_ctx);
            let _ = std::fs::create_dir_all(settings::app_dir());
            Ok(Box::new(Shell { app: app::App::new(), selftest, shot: Arc::default() }))
        }),
    )
}
