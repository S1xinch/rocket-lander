//! settings.json, in the same folder and format as the Python app (rocketlander/settings.py), so both read the
//! same settings and the same brain. Keys this version doesn't use are kept as they are.

use rl_core::files;
use serde_json::{Map, Value, json};
use std::path::PathBuf;

pub fn defaults() -> Map<String, Value> {
    json!({
        "check_updates_on_start": true,
        "auto_install_updates": false,
        "rockets": 6,
        "speed": 1,
        "trails": true,
        "show_rays": false,
        "train_workers": 0,
        "train_device": "auto",
        "train_method": "ppo",
        "max_steps": 500,
        "random_spawn": false,
        "engine_failures": false,
        "surprises": false,
        "map_size": 1.0,
        "fullscreen": false,
        "dark": false,
    })
    .as_object()
    .unwrap()
    .clone()
}

/// %APPDATA%\RocketLander on Windows, ~/.config/RocketLander elsewhere, /RocketLander in browser storage.
pub fn app_dir() -> PathBuf {
    if cfg!(target_arch = "wasm32") {
        return PathBuf::from("/RocketLander");
    }
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).or_else(home)
    } else {
        home().map(|h| h.join(".config"))
    };
    let dir = base.unwrap_or_else(|| PathBuf::from(".")).join("RocketLander");
    let _ = files::create_dir_all(&dir);
    dir
}

fn home() -> Option<PathBuf> {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

pub fn brain_dir() -> PathBuf {
    let d = app_dir().join("brain");
    let _ = files::create_dir_all(&d.join("checkpoints"));
    d
}

pub struct Settings(pub Map<String, Value>);

impl Settings {
    pub fn load() -> Self {
        let mut s = defaults();
        if let Ok(text) = files::read_to_string(&app_dir().join("settings.json"))
            && let Ok(Value::Object(saved)) = serde_json::from_str::<Value>(&text)
        {
            s.extend(saved);
        }
        Settings(s)
    }

    pub fn save(&self) {
        if let Ok(text) = serde_json::to_string_pretty(&Value::Object(self.0.clone())) {
            let _ = files::write_atomic(&app_dir().join("settings.json"), text.as_bytes());
        }
    }

    pub fn flag(&self, k: &str) -> bool {
        self.0.get(k).and_then(Value::as_bool).unwrap_or(false)
    }
    pub fn int(&self, k: &str) -> i64 {
        self.0.get(k).and_then(Value::as_i64).unwrap_or(0)
    }
    pub fn num(&self, k: &str) -> f64 {
        self.0.get(k).and_then(Value::as_f64).unwrap_or(0.0)
    }
    pub fn text(&self, k: &str) -> &str {
        self.0.get(k).and_then(Value::as_str).unwrap_or("")
    }
    pub fn set(&mut self, k: &str, v: impl Into<Value>) {
        self.0.insert(k.into(), v.into());
        self.save();
    }
    pub fn flip(&mut self, k: &str) {
        let v = !self.flag(k);
        self.set(k, v);
    }
}
