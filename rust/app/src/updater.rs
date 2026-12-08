//! Checks GitHub Releases for a newer version and updates the app in place (rocketlander/updater.py, which the
//! Python versions still run: the release files and the swap are the same, so either one can update the other).
//!
//! Windows: each release publishes, per edition ("win", or "gpu" for installs whose exe is RocketLander-GPU.exe),
//! manifest-<edition>.json (every file with its size, SHA-256 and the pack holding it) and <edition>-pack-*.zip.
//! The app hashes its own files, downloads only the packs holding files that differ, checks every extracted file,
//! and swaps them in: Windows lets a running exe be renamed but not overwritten, so each old file is renamed aside
//! (*.rlold), the new one moved in, the new version started and this one closed. Leftovers go on the next start.
//! If anything looks wrong, or the patch is nearly as big as the whole app, it downloads the full zip instead.
//! The Rust app is one exe, so moving over from Python removes the old _internal folder the same way.
//!
//! macOS: downloads RocketLander-mac.zip, unpacks it with ditto, swaps the .app bundle and reopens it.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
// the recent releases, not /releases/latest: GitHub only counts three-part tags as "latest"
const API: &str = "https://api.github.com/repos/S1xinch/rocket-lander/releases?per_page=20";
const LOCAL_MANIFEST: &str = "update-manifest.json";
const FULL_IF_PATCH_OVER: f64 = 0.7; // download the full zip instead when the patch is this share of it or more
const OLD_SUFFIX: &str = ".rlold";
const LOCK_WAIT: Duration = Duration::from_secs(15); // keep retrying a file a virus scanner has open

pub type Progress<'a> = &'a dyn Fn(f32);
pub type Status<'a> = &'a dyn Fn(String);

#[derive(Clone, Debug)]
pub struct Info {
    pub version: String,
    pub url: Option<String>, // the full download for this install
    pub newer: bool,
    pub assets: HashMap<String, (String, u64)>, // every asset: name -> (url, size)
}

fn exe() -> PathBuf {
    std::env::current_exe().unwrap_or_default()
}

/// A built app, not `cargo run` (which can't update itself).
pub fn is_frozen() -> bool {
    !exe().components().any(|c| c.as_os_str() == "target")
}

fn is_mac() -> bool {
    cfg!(target_os = "macos")
}

pub fn edition() -> &'static str {
    let gpu = exe().file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().starts_with("rocketlander-gpu"));
    if is_mac() {
        "mac"
    } else if gpu {
        "gpu"
    } else {
        "win"
    }
}

pub fn full_asset() -> &'static str {
    match edition() {
        "mac" => "RocketLander-mac.zip",
        "gpu" => "RocketLander-GPU-windows.zip",
        _ => "RocketLander-windows.zip",
    }
}

pub fn parse_version(tag: &str) -> Vec<u64> {
    let mut v: Vec<u64> = tag
        .trim_start_matches(['v', 'V'])
        .split('.')
        .map(|p| p.chars().filter(char::is_ascii_digit).collect::<String>().parse().unwrap_or(0))
        .collect();
    while v.len() < 3 {
        v.push(0);
    }
    v
}

/// The published (not draft, not pre-release) release with the highest version number.
fn newest_release(releases: &serde_json::Value) -> Option<&serde_json::Value> {
    releases
        .as_array()?
        .iter()
        .filter(|r| {
            !r["draft"].as_bool().unwrap_or(false)
                && !r["prerelease"].as_bool().unwrap_or(false)
                && r["tag_name"].as_str().is_some()
        })
        .max_by_key(|r| parse_version(r["tag_name"].as_str().unwrap()))
}

fn agent() -> ureq::Agent {
    use ureq::tls::{RootCerts, TlsConfig};
    // the system's certificates, so antivirus and work networks that add their own still work
    let tls = TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .user_agent("RocketLander-updater")
        .timeout_connect(Some(Duration::from_secs(10)))
        .build()
        .into()
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub fn check_latest() -> Result<Info, String> {
    let mut r = agent()
        .get(API)
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("Couldn't reach GitHub to check for updates: {e}"))?;
    let releases: serde_json::Value =
        serde_json::from_reader(r.body_mut().as_reader()).map_err(|e| format!("Couldn't read GitHub's answer: {e}"))?;
    info_from(&releases).ok_or_else(|| "No releases published yet.".into())
}

fn info_from(releases: &serde_json::Value) -> Option<Info> {
    let data = newest_release(releases)?;
    let tag = data["tag_name"].as_str()?;
    let assets: HashMap<String, (String, u64)> = data["assets"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| {
                    Some((
                        x["name"].as_str()?.to_string(),
                        (x["browser_download_url"].as_str()?.to_string(), x["size"].as_u64().unwrap_or(0)),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    let url = assets.iter().find(|(k, _)| k.eq_ignore_ascii_case(full_asset())).map(|(_, v)| v.0.clone());
    Some(Info {
        version: tag.trim_start_matches(['v', 'V']).to_string(),
        url,
        newer: parse_version(tag) > parse_version(VERSION),
        assets,
    })
}

/// The thing to swap: the folder holding the exe on Windows, the .app bundle on macOS.
fn app_path() -> PathBuf {
    let e = exe();
    if is_mac() {
        // .../RocketLander.app/Contents/MacOS/RocketLander
        e.ancestors().nth(3).unwrap_or(&e).to_path_buf()
    } else {
        e
    }
}

fn old_app(app: &Path) -> PathBuf {
    if is_mac() { PathBuf::from(format!("{}.old", app.display())) } else { app.with_file_name("RocketLander.old.exe") }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// Remove what the last update left behind: old files set aside, the old exe or .app, and once the Python
/// version's files are gone, its empty _internal folder (or all of it, if an update without a manifest left it).
pub fn cleanup_old() {
    if !is_frozen() {
        return;
    }
    let app = app_path();
    let old = old_app(&app);
    let _ = if old.is_dir() { fs::remove_dir_all(&old) } else { fs::remove_file(&old) };
    if is_mac() {
        return;
    }
    let dir = app.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut files = vec![];
    walk(&dir, &mut files);
    for f in files.iter().filter(|f| f.to_string_lossy().ends_with(OLD_SUFFIX)) {
        let _ = fs::remove_file(f);
    }
    let internal = dir.join("_internal");
    if internal.is_dir() {
        let mut left = vec![];
        walk(&internal, &mut left);
        // only ever the Python app's own folder: nothing but its leftovers, or its marker file
        if left.is_empty() || internal.join("base_library.zip").exists() {
            let _ = fs::remove_dir_all(&internal);
        }
    }
}

fn download(url: &str, dest: &Path, progress: Option<Progress>, expected: Option<u64>) -> Result<(), String> {
    let mut r = agent().get(url).call().map_err(err)?;
    let total = r.body().content_length().unwrap_or(0);
    let mut reader = r.body_mut().with_config().limit(4 << 30).reader();
    let mut f = fs::File::create(dest).map_err(err)?;
    let (mut buf, mut done) = (vec![0u8; 1 << 16], 0u64);
    loop {
        let n = reader.read(&mut buf).map_err(err)?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n]).map_err(err)?;
        done += n as u64;
        if let (Some(p), true) = (progress, total > 0) {
            p(done as f32 / total as f32);
        }
    }
    drop(f);
    let ok = match expected {
        Some(e) => done == e,
        None => done >= 1_000_000,
    };
    if !ok {
        let _ = fs::remove_file(dest);
        return Err("Download looks incomplete, update cancelled.".into());
    }
    Ok(())
}

// ------------------------------------------------------------------ manifests and patching
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let (mut h, mut f, mut buf) = (Sha256::new(), fs::File::open(path)?, vec![0u8; 1 << 20]);
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// A manifest path must stay inside the app folder.
pub fn safe_rel(rel: &str) -> Result<PathBuf, String> {
    let parts: Vec<&str> = rel.split(['/', '\\']).collect();
    if rel.is_empty()
        || rel.starts_with(['/', '\\'])
        || rel.contains(':')
        || parts.iter().any(|p| ["", ".", ".."].contains(p))
    {
        return Err(format!("Unsafe path in update manifest: {rel:?}"));
    }
    Ok(parts.iter().collect())
}

#[derive(Clone)]
struct Entry {
    size: u64,
    sha256: String,
    pack: String,
}

struct Manifest {
    raw: serde_json::Value,
    files: BTreeMap<String, Entry>,
    exe: Option<String>,
}

fn parse_manifest(raw: serde_json::Value) -> Result<Manifest, String> {
    let mut files = BTreeMap::new();
    for (rel, e) in raw["files"].as_object().ok_or("Update manifest has no files.")? {
        safe_rel(rel)?;
        let entry = (|| {
            Some(Entry {
                size: e["size"].as_u64()?,
                sha256: e["sha256"].as_str()?.to_lowercase(),
                pack: e["pack"].as_str()?.to_string(),
            })
        })()
        .ok_or_else(|| format!("Update manifest entry for {rel} is broken."))?;
        files.insert(rel.clone(), entry);
    }
    if files.is_empty() {
        return Err("Update manifest is empty.".into());
    }
    let exe = raw["exe"].as_str().map(String::from);
    Ok(Manifest { raw, files, exe })
}

fn read_local_files(app_dir: &Path) -> Vec<String> {
    fs::read(app_dir.join(LOCAL_MANIFEST))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v["files"].as_object().map(|o| o.keys().cloned().collect()))
        .unwrap_or_default()
}

/// Compare the release's manifest with the files on disk: (changed files, packs to download, files to delete).
/// Hashing the real files (not trusting a saved list) means a half-finished update fixes itself.
/// (changed files, packs to download, files to delete)
type Plan = (Vec<String>, Vec<String>, Vec<String>);

fn plan_patch(m: &Manifest, app_dir: &Path) -> Result<Plan, String> {
    let mut changed = vec![];
    for (rel, e) in &m.files {
        let path = app_dir.join(safe_rel(rel)?);
        let same =
            fs::metadata(&path).is_ok_and(|md| md.len() == e.size) && sha256_file(&path).is_ok_and(|h| h == e.sha256);
        if !same {
            changed.push(rel.clone());
        }
    }
    let mut packs: Vec<String> = changed.iter().map(|r| m.files[r].pack.clone()).collect();
    packs.sort();
    packs.dedup();
    // only ever delete files an earlier update put there (the Python app's folder included)
    let removed: Vec<String> = read_local_files(app_dir).into_iter().filter(|r| !m.files.contains_key(r)).collect();
    for r in &removed {
        safe_rel(r)?;
    }
    Ok((changed, packs, removed))
}

/// Extract the changed files from the downloaded packs into staging and check every one.
fn build_patch(
    m: &Manifest,
    changed: &[String],
    packs: &HashMap<String, PathBuf>,
    staging: &Path,
) -> Result<(), String> {
    let mut want: BTreeMap<&str, Vec<&String>> = BTreeMap::new();
    for rel in changed {
        want.entry(&m.files[rel].pack).or_default().push(rel);
    }
    for (pack, rels) in want {
        let mut z = zip::ZipArchive::new(fs::File::open(&packs[pack]).map_err(err)?).map_err(err)?;
        for rel in rels {
            let mut src = z.by_name(rel).map_err(|_| format!("{pack} is missing {rel}."))?;
            let dest = staging.join(safe_rel(rel)?);
            fs::create_dir_all(dest.parent().unwrap()).map_err(err)?;
            io::copy(&mut src, &mut fs::File::create(&dest).map_err(err)?).map_err(err)?;
            let e = &m.files[rel];
            if fs::metadata(&dest).map_err(err)?.len() != e.size || sha256_file(&dest).map_err(err)? != e.sha256 {
                return Err(format!("{rel} failed its check after downloading."));
            }
        }
    }
    fs::write(staging.join(LOCAL_MANIFEST), m.raw.to_string()).map_err(err)
}

/// Windows antivirus opens freshly unpacked files to scan them, and while it does they can't be moved (error
/// 32). The scan takes a moment, so wait it out instead of failing the update.
fn patient<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let end = Instant::now() + LOCK_WAIT;
    loop {
        match f() {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && Instant::now() < end => {
                std::thread::sleep(Duration::from_millis(250))
            }
            r => return r,
        }
    }
}

fn move_file(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to).or_else(|_| {
        fs::copy(from, to)?;
        fs::remove_file(from)
    })
}

/// Move the new files into the app folder while the app is still running: each old file is renamed to *.rlold
/// first (cleanup_old deletes them next start). If any step fails, everything done so far is put back and the
/// error returned, so a failed update leaves the app as it was. The manifest goes in last, so it only records a
/// finished swap.
pub fn swap_in(new_dir: &Path, app_dir: &Path, removed: &[String]) -> io::Result<()> {
    let set_aside = |dest: &Path| -> io::Result<PathBuf> {
        let (mut backup, mut n) = (PathBuf::from(format!("{}{OLD_SUFFIX}", dest.display())), 1);
        while backup.exists() {
            if fs::remove_file(&backup).is_err() {
                backup = PathBuf::from(format!("{}.{n}{OLD_SUFFIX}", dest.display())); // still in use
                n += 1;
            }
        }
        patient(|| fs::rename(dest, &backup))?;
        Ok(backup)
    };
    let mut files = vec![];
    walk(new_dir, &mut files);
    let mut rels: Vec<PathBuf> = files.iter().map(|f| f.strip_prefix(new_dir).unwrap().to_path_buf()).collect();
    rels.sort_by_key(|r| r == Path::new(LOCAL_MANIFEST));
    let mut done: Vec<(PathBuf, Option<PathBuf>, bool)> = vec![]; // (path, backup, new file placed there)
    let result = (|| {
        for rel in &rels {
            let dest = app_dir.join(rel);
            fs::create_dir_all(dest.parent().unwrap())?;
            let backup = if dest.exists() { Some(set_aside(&dest)?) } else { None };
            done.push((dest.clone(), backup, true));
            patient(|| move_file(&new_dir.join(rel), &dest))?;
        }
        for rel in removed {
            let dest = app_dir.join(safe_rel(rel).map_err(io::Error::other)?);
            if dest.is_file() {
                let b = set_aside(&dest)?;
                done.push((dest, Some(b), false));
            }
        }
        Ok(())
    })();
    if result.is_err() {
        for (path, backup, placed) in done.into_iter().rev() {
            if placed && path.exists() {
                let _ = fs::remove_file(&path);
            }
            if let Some(b) = backup {
                let _ = fs::rename(b, &path);
            }
        }
    }
    result
}

/// `--swap-check <file>`: swap in a copy of the running exe, the part of an update Windows is fussy about,
/// and write down whether it worked (release.yml runs this on the built app).
pub fn swap_check(out: &Path) {
    let e = exe();
    let msg = (|| -> io::Result<()> {
        let tmp = std::env::temp_dir().join(format!("rocketlander-swapcheck-{}", std::process::id()));
        fs::create_dir_all(&tmp)?;
        fs::copy(&e, tmp.join(e.file_name().unwrap()))?;
        swap_in(&tmp, e.parent().unwrap(), &[])?;
        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    })();
    let text = match msg {
        Ok(()) => "swap ok".to_string(),
        Err(e) => format!("swap failed: {e}"),
    };
    let _ = fs::write(out, text + "\n");
}

/// Ready to swap in: everything is downloaded and checked. The app saves its work, then calls `run`.
pub struct Ready {
    new: PathBuf, // folder of new files (Windows) or the new .app (macOS)
    app_dir: PathBuf,
    exe: PathBuf,
    tmp: PathBuf,
    removed: Vec<String>,
}

impl Ready {
    /// Swap the new version in, start it and close this one. Only returns on failure (nothing changed then).
    pub fn run(self) -> String {
        if is_mac() {
            let app = app_path();
            let old = old_app(&app);
            let _ = fs::remove_dir_all(&old);
            if let Err(e) = fs::rename(&app, &old) {
                return format!("Update failed: {e}");
            }
            if let Err(e) = fs::rename(&self.new, &app) {
                let _ = fs::rename(&old, &app);
                return format!("Update failed: {e}");
            }
            let _ = std::process::Command::new("open").arg("-n").arg(&app).spawn();
            std::process::exit(0);
        }
        match swap_in(&self.new, &self.app_dir, &self.removed) {
            Ok(()) => {
                let _ = fs::remove_dir_all(&self.tmp);
                let _ = std::process::Command::new(&self.exe).current_dir(&self.app_dir).spawn();
                std::process::exit(0);
            }
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied && cfg!(windows) => {
                // swap_in put everything back; hand the swap to a script that runs once this app has closed
                match self.swap_after_exit() {
                    Ok(()) => std::process::exit(0),
                    Err(e) => format!("Update failed: {e}"),
                }
            }
            Err(e) => format!("Update failed: {e}"),
        }
    }

    /// Something still has one of the app's files open even after waiting. A small script waits for this app
    /// to close, ends any copy still running, copies the new files over (retrying while anything is locked),
    /// and starts the new version. The manifest goes in last, so it only records a finished swap.
    fn swap_after_exit(&self) -> io::Result<()> {
        let q = |p: &Path| format!("\"{}\"", p.display());
        let pid = std::process::id();
        let exe_name = self.exe.file_name().unwrap_or_default().to_string_lossy().to_string();
        let mut lines = vec![
            "@echo off".to_string(),
            ":wait".into(),
            format!("tasklist /FI \"PID eq {pid}\" 2>nul | find \"{pid}\" >nul"),
            "if not errorlevel 1 (ping -n 2 127.0.0.1 >nul & goto wait)".into(),
            format!("taskkill /F /IM \"{exe_name}\" >nul 2>&1"),
            format!(
                "robocopy {} {} /E /MOVE /XF {LOCAL_MANIFEST} /R:60 /W:1 /NFL /NDL /NJH /NJS /NP >nul",
                q(&self.new),
                q(&self.app_dir)
            ),
        ];
        for r in &self.removed {
            lines
                .push(format!("del /f /q {} >nul 2>&1", q(&self.app_dir.join(safe_rel(r).map_err(io::Error::other)?))));
        }
        if self.new.join(LOCAL_MANIFEST).exists() {
            lines.push(format!(
                "move /y {} {} >nul",
                q(&self.new.join(LOCAL_MANIFEST)),
                q(&self.app_dir.join(LOCAL_MANIFEST))
            ));
        }
        lines.push(format!("start \"\" /d {} {}", q(&self.app_dir), q(&self.exe)));
        lines.push(format!("rmdir /s /q {} >nul 2>&1", q(&self.tmp)));
        let script = std::env::temp_dir().join(format!("rocketlander-swap-{pid}.cmd"));
        fs::write(&script, lines.join("\r\n") + "\r\n")?;
        let mut cmd = std::process::Command::new("cmd");
        cmd.arg("/c").arg(&script);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000 | 0x0000_0200); // no window, own process group
        }
        cmd.spawn().map(|_| ())
    }
}

fn fetch_manifest(info: &Info, tmp: &Path) -> Result<Option<Manifest>, String> {
    let name = format!("manifest-{}.json", edition());
    let Some((url, size)) = info.assets.get(&name) else { return Ok(None) };
    let path = tmp.join(&name);
    download(url, &path, None, (*size > 0).then_some(*size))?;
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(&path).map_err(err)?).map_err(err)?;
    parse_manifest(raw).map(Some)
}

fn try_patch(
    info: &Info,
    app_dir: &Path,
    tmp: &Path,
    progress: Progress,
    status: Status,
) -> Result<Option<Ready>, String> {
    let Some(m) = fetch_manifest(info, tmp)? else { return Ok(None) };
    status("Checking which files changed...".into());
    let (changed, packs, removed) = plan_patch(&m, app_dir)?;
    if packs.iter().any(|p| !info.assets.contains_key(p)) {
        return Ok(None);
    }
    let patch_bytes: u64 = packs.iter().map(|p| info.assets[p].1).sum();
    let full = info.assets.get(full_asset()).map_or(0, |a| a.1);
    if full > 0 && patch_bytes as f64 >= FULL_IF_PATCH_OVER * full as f64 {
        return Ok(None);
    }
    let total = patch_bytes.max(1) as f32;
    let (mut done, mut files) = (0u64, HashMap::new());
    for p in &packs {
        let parts = if packs.len() == 1 { "part" } else { "parts" };
        status(format!(
            "Downloading {} changed {parts} ({:.0} MB instead of {:.0} MB)...",
            packs.len(),
            patch_bytes as f64 / 1e6,
            full as f64 / 1e6
        ));
        let (url, size) = &info.assets[p];
        let dest = tmp.join(p);
        let d = done;
        download(url, &dest, Some(&|f| progress((d as f32 + f * *size as f32) / total)), (*size > 0).then_some(*size))?;
        done += size;
        files.insert(p.clone(), dest);
    }
    let staging = tmp.join("new");
    fs::create_dir_all(&staging).map_err(err)?;
    build_patch(&m, &changed, &files, &staging)?;
    let exe_path = app_dir.join(m.exe.as_deref().map_or_else(|| exe().file_name().unwrap().into(), PathBuf::from));
    Ok(Some(Ready { new: staging, app_dir: app_dir.into(), exe: exe_path, tmp: tmp.into(), removed }))
}

/// Download the whole zip; the new files are in the folder holding the exe.
fn full_folder(info: &Info, app_dir: &Path, tmp: &Path, progress: Progress) -> Result<Ready, String> {
    let url = info.url.as_ref().ok_or("This release has no download for this edition yet.")?;
    let zipf = tmp.join("full.zip");
    download(url, &zipf, Some(progress), None)?;
    let out = tmp.join("unzipped");
    zip::ZipArchive::new(fs::File::open(&zipf).map_err(err)?).map_err(err)?.extract(&out).map_err(err)?;
    let _ = fs::remove_file(&zipf);
    let exe_name = exe().file_name().unwrap().to_os_string();
    let mut all = vec![];
    walk(&out, &mut all);
    let found = all
        .iter()
        .find(|p| p.file_name() == Some(&exe_name))
        .ok_or_else(|| format!("Update zip has no {} in it.", exe_name.to_string_lossy()))?;
    let new_dir = found.parent().unwrap().to_path_buf();
    let mut removed = vec![];
    // with the manifest, files the new version dropped can be cleaned up too
    if let Ok(Some(m)) = fetch_manifest(info, tmp)
        && fs::write(new_dir.join(LOCAL_MANIFEST), m.raw.to_string()).is_ok()
    {
        removed =
            read_local_files(app_dir).into_iter().filter(|r| !m.files.contains_key(r) && safe_rel(r).is_ok()).collect();
    }
    Ok(Ready { new: new_dir, app_dir: app_dir.into(), exe: exe(), tmp: tmp.into(), removed })
}

fn mac_full(info: &Info, tmp: &Path, progress: Progress) -> Result<Ready, String> {
    let url = info.url.as_ref().ok_or("This release has no download for this edition yet.")?;
    let zipf = tmp.join("RocketLander-mac.zip");
    download(url, &zipf, Some(progress), None)?;
    // ditto keeps symlinks, permissions and the app's signature
    let ok = std::process::Command::new("ditto").arg("-x").arg("-k").arg(&zipf).arg(tmp).status().map_err(err)?;
    let new = tmp.join("RocketLander.app");
    if !ok.success() || !new.is_dir() {
        return Err("Update zip has no RocketLander.app in it.".into());
    }
    Ok(Ready { new, app_dir: tmp.into(), exe: exe(), tmp: tmp.into(), removed: vec![] })
}

fn temp_dir() -> Result<PathBuf, String> {
    let d = std::env::temp_dir().join(format!(
        "rocketlander-update-{}-{}",
        std::process::id(),
        web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| d.as_millis())
    ));
    fs::create_dir_all(&d).map_err(err)?;
    Ok(d)
}

/// Download and check the new version. Only works for the built app. Nothing is swapped yet.
pub fn prepare(info: &Info, progress: Progress, status: Status) -> Result<Ready, String> {
    if !is_frozen() {
        return Err("Running from source: update with 'git pull' instead.".into());
    }
    if is_mac() {
        return mac_full(info, &temp_dir()?, progress);
    }
    let app_dir = exe().parent().unwrap().to_path_buf();
    let tmp = temp_dir()?;
    match try_patch(info, &app_dir, &tmp, progress, status) {
        Ok(Some(r)) => return Ok(r),
        Ok(None) => {}
        Err(e) => status(format!("Patch didn't work ({e}), downloading the full app instead...")),
    }
    let _ = fs::remove_dir_all(&tmp);
    let tmp = temp_dir()?;
    status("Downloading the full app...".into());
    full_folder(info, &app_dir, &tmp, progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_and_paths_read_like_python() {
        assert!(parse_version("v0.8.1.1") > parse_version("0.8.1"));
        assert_eq!(parse_version("v1.2"), vec![1, 2, 0]);
        assert_eq!(parse_version("0.9.0rc1"), vec![0, 9, 1]); // digits only, as in Python
        assert!(safe_rel("_internal/python312.dll").is_ok());
        for bad in ["", "/etc/x", "..\\x", "a/../b", "C:/x", "a//b"] {
            assert!(safe_rel(bad).is_err(), "{bad}");
        }
        let rel = serde_json::json!([
            {"tag_name": "v0.11.3", "assets": []},
            {"tag_name": "v9.0.0", "draft": true, "assets": []},
            {"tag_name": "v1.0.1", "assets": [{"name": "RocketLander-windows.zip", "browser_download_url": "u", "size": 5},
                                             {"name": "RocketLander-mac.zip", "browser_download_url": "m", "size": 6}]}
        ]);
        let info = info_from(&rel).unwrap();
        assert_eq!(info.version, "1.0.1");
        assert_eq!(info.url.as_deref(), Some(if is_mac() { "m" } else { "u" }));
    }

    #[test]
    fn a_patch_swaps_files_in_and_removes_the_old_ones() {
        let root = std::env::temp_dir().join(format!("rl-swap-test-{}", std::process::id()));
        let (app, new) = (root.join("app"), root.join("new"));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(app.join("_internal")).unwrap();
        fs::create_dir_all(&new).unwrap();
        fs::write(app.join("RocketLander.exe"), "old exe").unwrap();
        fs::write(app.join("_internal/python.dll"), "py").unwrap();
        fs::write(app.join(LOCAL_MANIFEST), r#"{"files": {"RocketLander.exe": {}, "_internal/python.dll": {}}}"#)
            .unwrap();
        let exe_hash = {
            fs::write(new.join("RocketLander.exe"), "new exe").unwrap();
            sha256_file(&new.join("RocketLander.exe")).unwrap()
        };
        let m = parse_manifest(serde_json::json!({"exe": "RocketLander.exe",
            "files": {"RocketLander.exe": {"size": 7, "sha256": exe_hash, "pack": "win-pack-root.zip"}}}))
        .unwrap();
        let (changed, packs, removed) = plan_patch(&m, &app).unwrap();
        assert_eq!(
            (changed, packs, removed.clone()),
            (
                vec!["RocketLander.exe".to_string()],
                vec!["win-pack-root.zip".to_string()],
                vec!["_internal/python.dll".to_string()]
            )
        );
        fs::write(new.join(LOCAL_MANIFEST), m.raw.to_string()).unwrap();
        swap_in(&new, &app, &removed).unwrap();
        assert_eq!(fs::read_to_string(app.join("RocketLander.exe")).unwrap(), "new exe");
        assert!(!app.join("_internal/python.dll").exists());
        assert!(app.join("_internal/python.dll.rlold").exists());
        assert_eq!(plan_patch(&m, &app).unwrap().0.len(), 0); // up to date now
        let _ = fs::remove_dir_all(&root);
    }
}

// ------------------------------------------------------------------ the app's side
#[derive(Default)]
pub struct State {
    pub status: String,
    pub info: Option<Info>, // a newer version
    pub progress: Option<f32>,
    pub busy: bool,
    pub dismissed: bool, // the banner's Later
    pub ready: Option<Ready>,
}

/// Checks and downloads on a background thread; the app shows `state` and swaps in `ready` once it has saved.
#[derive(Clone, Default)]
pub struct Updates(pub std::sync::Arc<std::sync::Mutex<State>>);

impl Updates {
    pub fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap()
    }

    pub fn check(&self, auto_install: bool, ctx: &eframe::egui::Context) {
        if std::mem::replace(&mut self.lock().busy, true) {
            return;
        }
        self.lock().status = "Checking for updates...".into();
        let (me, ctx) = (self.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = check_latest();
            let mut s = me.lock();
            s.busy = false;
            match r {
                Ok(info) if info.newer => {
                    s.status = format!("Version {} is available.", info.version);
                    s.info = Some(info);
                    s.dismissed = false;
                    if auto_install && is_frozen() {
                        drop(s);
                        me.install(&ctx);
                    }
                }
                Ok(_) => s.status = format!("You're on the latest version ({VERSION})."),
                Err(e) => s.status = e,
            }
            ctx.request_repaint();
        });
    }

    pub fn install(&self, ctx: &eframe::egui::Context) {
        let info = {
            let mut s = self.lock();
            let Some(info) = s.info.clone() else { return };
            if s.busy {
                return;
            }
            if !is_frozen() {
                s.status = "Running from source: use 'git pull' to update.".into();
                return;
            }
            (s.busy, s.dismissed, s.status) = (true, true, "Downloading update...".into());
            info
        };
        let (me, ctx) = (self.clone(), ctx.clone());
        std::thread::spawn(move || {
            let (p, st, c) = (me.clone(), me.clone(), ctx.clone());
            let r = prepare(
                &info,
                &move |f| {
                    p.lock().progress = Some(f);
                    c.request_repaint();
                },
                &move |m| st.lock().status = m,
            );
            let mut s = me.lock();
            s.progress = None;
            match r {
                Ok(ready) => {
                    s.status = "Installing...".into();
                    s.ready = Some(ready);
                }
                Err(e) => {
                    s.status = format!("Update failed: {e}");
                    s.busy = false;
                }
            }
            ctx.request_repaint();
        });
    }
}

// ------------------------------------------------------------------ error log
pub fn error_log() -> PathBuf {
    crate::settings::app_dir().join("error.log")
}

/// A windowed app has nowhere to print a crash, so it goes in error.log next to the settings.
pub fn log_panics() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(error_log()) {
            let secs = web_time::SystemTime::now().duration_since(web_time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let bt = std::backtrace::Backtrace::force_capture();
            let _ = writeln!(f, "--- Rocket Lander {VERSION} crashed (unix time {secs})\n{p}\n{bt}");
        }
        default(p);
    }));
}

pub fn read_error_log() -> String {
    fs::read(error_log()).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default()
}

pub fn open_error_log() -> String {
    let path = error_log();
    if read_error_log().trim().is_empty() {
        return "No errors logged. Nice.".into();
    }
    let opener = if cfg!(windows) {
        "explorer"
    } else if is_mac() {
        "open"
    } else {
        "xdg-open"
    };
    match std::process::Command::new(opener).arg(&path).spawn() {
        Ok(_) => format!("Opened {}", path.display()),
        Err(e) => format!("Couldn't open the log ({e}). It's at {}", path.display()),
    }
}

#[cfg(test)]
mod live {
    /// Reaches GitHub: cargo test -p rocket-lander -- --ignored live
    #[test]
    #[ignore]
    fn live_check_reads_the_real_releases() {
        let info = super::check_latest().unwrap();
        assert!(info.assets.keys().any(|k| k.starts_with("manifest-")), "{info:?}");
        println!("newest: {} ({} assets)", info.version, info.assets.len());
    }
}
