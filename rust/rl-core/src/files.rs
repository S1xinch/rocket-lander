//! Every file the app reads or writes goes through here. On a computer these are plain files. In a browser
//! there is no file system, so files live in memory and the app copies changes to browser storage (IndexedDB);
//! `changes` hands it what changed since it last asked, and `preload` puts back what was stored.

use std::io;
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::*;

    pub fn read(path: &Path) -> io::Result<Vec<u8>> {
        std::fs::read(path)
    }
    pub fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
        std::fs::write(path, bytes)
    }
    pub fn remove_file(path: &Path) -> io::Result<()> {
        std::fs::remove_file(path)
    }
    pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
        std::fs::rename(from, to)
    }
    pub fn create_dir_all(path: &Path) -> io::Result<()> {
        std::fs::create_dir_all(path)
    }
    pub fn list(dir: &Path) -> Vec<PathBuf> {
        std::fs::read_dir(dir).map(|r| r.flatten().map(|e| e.path()).collect()).unwrap_or_default()
    }
    pub fn exists(path: &Path) -> bool {
        path.exists()
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Mutex;

    #[derive(Default)]
    pub struct Store {
        pub files: BTreeMap<PathBuf, Vec<u8>>,
        pub changed: BTreeSet<PathBuf>, // written or removed since changes() last ran
    }
    pub static STORE: Mutex<Store> = Mutex::new(Store { files: BTreeMap::new(), changed: BTreeSet::new() });

    fn missing(path: &Path) -> io::Error {
        io::Error::new(io::ErrorKind::NotFound, format!("{} not found", path.display()))
    }

    pub fn read(path: &Path) -> io::Result<Vec<u8>> {
        STORE.lock().unwrap().files.get(path).cloned().ok_or_else(|| missing(path))
    }
    pub fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut s = STORE.lock().unwrap();
        s.files.insert(path.to_path_buf(), bytes.to_vec());
        s.changed.insert(path.to_path_buf());
        Ok(())
    }
    pub fn remove_file(path: &Path) -> io::Result<()> {
        let mut s = STORE.lock().unwrap();
        s.files.remove(path).ok_or_else(|| missing(path))?;
        s.changed.insert(path.to_path_buf());
        Ok(())
    }
    /// A file, or a whole folder (every file under it).
    pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
        let mut s = STORE.lock().unwrap();
        let moving: Vec<PathBuf> = s.files.keys().filter(|p| p.starts_with(from)).cloned().collect();
        if moving.is_empty() {
            return Err(missing(from));
        }
        for p in moving {
            let bytes = s.files.remove(&p).unwrap();
            let dest = if p == from { to.to_path_buf() } else { to.join(p.strip_prefix(from).unwrap()) };
            s.changed.insert(p);
            s.changed.insert(dest.clone());
            s.files.insert(dest, bytes);
        }
        Ok(())
    }
    pub fn create_dir_all(_: &Path) -> io::Result<()> {
        Ok(()) // folders exist as soon as a file is in them
    }
    /// Files and folders directly inside dir.
    pub fn list(dir: &Path) -> Vec<PathBuf> {
        let s = STORE.lock().unwrap();
        let mut out: Vec<PathBuf> =
            s.files.keys().filter_map(|p| p.strip_prefix(dir).ok()?.components().next().map(|c| dir.join(c))).collect();
        out.dedup();
        out
    }
    pub fn exists(path: &Path) -> bool {
        let s = STORE.lock().unwrap();
        s.files.contains_key(path) || s.files.keys().any(|p| p.starts_with(path))
    }
}

pub use imp::*;

pub fn read_to_string(path: &Path) -> io::Result<String> {
    String::from_utf8(read(path)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Write next to the file and swap it in, so a crash never leaves half a file.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    write(&tmp, bytes)?;
    swap_in(&tmp, path)
}

/// Replace `path` with `tmp`, retrying for a second: on Windows a virus scanner or the app may hold the file briefly.
pub fn swap_in(tmp: &Path, path: &Path) -> io::Result<()> {
    for tries in 0..20 {
        match rename(tmp, path) {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && tries < 19 => {
                std::thread::sleep(std::time::Duration::from_millis(50))
            }
            r => return r,
        }
    }
    unreachable!()
}

/// Browser only: files written (Some) or removed (None) since the last call, for the app to store.
#[cfg(target_arch = "wasm32")]
pub fn changes() -> Vec<(PathBuf, Option<Vec<u8>>)> {
    let mut s = STORE.lock().unwrap();
    let changed = std::mem::take(&mut s.changed);
    changed.into_iter().map(|p| (p.clone(), s.files.get(&p).cloned())).collect()
}

/// Browser only: put back files kept in browser storage (or sent over from the training worker).
#[cfg(target_arch = "wasm32")]
pub fn preload(path: PathBuf, bytes: Option<Vec<u8>>) {
    let mut s = STORE.lock().unwrap();
    match bytes {
        Some(b) => s.files.insert(path, b),
        None => s.files.remove(&path),
    };
}
