//! Make the patch-update files for one built app folder (used by tools/package_rust.sh).
//!
//!     update-packs dist/folder/RocketLander-GPU gpu RocketLander-GPU.exe 1.3.1 dist/update
//!
//! Writes manifest-<edition>.json (every file's size, SHA-256 and pack) and <edition>-pack-*.zip, plus a copy of the
//! manifest inside the app folder (update-manifest.json). Files are grouped by folder; a folder bigger than PACK_LIMIT
//! is split into its subfolders, so a change to one library only re-downloads that library. The exe gets a pack of
//! its own, because it holds the app's own code and changes every release. Same output as the old
//! make_update_packs.py, so the updater in every older install reads it.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

const PACK_LIMIT: u64 = 48 * 1024 * 1024;
const MAX_DEPTH: usize = 4;

/// Every file under root as (path with / separators, size), sorted.
fn list_files(root: &Path) -> io::Result<Vec<(String, u64)>> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, u64)>) -> io::Result<()> {
        for e in fs::read_dir(dir)? {
            let e = e?;
            let p = e.path();
            if e.file_type()?.is_dir() {
                walk(root, &p, out)?;
            } else {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>();
                out.push((rel.join("/"), e.metadata()?.len()));
            }
        }
        Ok(())
    }
    let mut out = vec![];
    walk(root, root, &mut out)?;
    out.sort();
    Ok(out)
}

/// Group files (all under prefix) into packs: {group name: [path, ...]}.
fn group(files: &[(String, u64)], prefix: &str, depth: usize) -> BTreeMap<String, Vec<String>> {
    let name = |p: &str| if p.is_empty() { "root".to_string() } else { p.trim_end_matches('/').to_string() };
    if files.iter().map(|f| f.1).sum::<u64>() <= PACK_LIMIT || depth >= MAX_DEPTH {
        return BTreeMap::from([(name(prefix), files.iter().map(|f| f.0.clone()).collect())]);
    }
    let (mut loose, mut sub) = (vec![], BTreeMap::<String, Vec<(String, u64)>>::new());
    for f in files {
        match f.0[prefix.len()..].split_once('/') {
            Some((dir, _)) => sub.entry(dir.to_string()).or_default().push(f.clone()),
            None => loose.push(f.0.clone()),
        }
    }
    let mut groups = BTreeMap::new();
    if !loose.is_empty() {
        groups.insert(name(prefix) + "/files", loose);
    }
    for (dir, items) in sub {
        groups.extend(group(&items, &format!("{prefix}{dir}/"), depth + 1));
    }
    groups
}

/// Python's `re.sub(r"[^A-Za-z0-9_-]+", ".", name).strip(".")`.
fn pack_name(edition: &str, group: &str) -> String {
    let mut s = String::new();
    for c in group.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            s.push(c);
        } else if !s.ends_with('.') || s.is_empty() {
            s.push('.');
        }
    }
    format!("{edition}-pack-{}.zip", s.trim_matches('.'))
}

fn make(app: &Path, edition: &str, exe: &str, version: &str, out: &Path) -> Result<Value, String> {
    let err = |e: io::Error| e.to_string();
    fs::create_dir_all(out).map_err(err)?;
    let files: Vec<_> = list_files(app).map_err(err)?.into_iter().filter(|f| f.0 != "update-manifest.json").collect();
    if !files.iter().any(|f| f.0 == exe) {
        return Err(format!("{exe} not found in {}", app.display()));
    }
    let rest: Vec<_> = files.iter().filter(|f| f.0 != exe).cloned().collect();
    let mut groups = if rest.is_empty() { BTreeMap::new() } else { group(&rest, "", 0) };
    groups.insert("app".into(), vec![exe.to_string()]);
    let sizes: BTreeMap<_, _> = files.into_iter().collect();
    let (mut mfiles, mut mpacks) = (BTreeMap::new(), BTreeMap::new());
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .compression_level(Some(6));
    for (g, rels) in &groups {
        let pname = pack_name(edition, g);
        if mpacks.contains_key(&pname) {
            return Err(format!("Two groups map to the same pack name {pname}"));
        }
        let path = out.join(&pname);
        let mut z = zip::ZipWriter::new(fs::File::create(&path).map_err(err)?);
        for rel in rels {
            let bytes = fs::read(app.join(rel)).map_err(err)?;
            z.start_file(rel.as_str(), opts).map_err(|e| e.to_string())?;
            z.write_all(&bytes).map_err(err)?;
            let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
            mfiles.insert(rel.clone(), json!({"size": sizes[rel], "sha256": sha, "pack": pname}));
        }
        z.finish().map_err(|e| e.to_string())?;
        mpacks.insert(pname, json!({"size": fs::metadata(&path).map_err(err)?.len(), "files": rels.len()}));
    }
    let manifest = json!({"version": version, "edition": edition, "exe": exe, "files": mfiles, "packs": mpacks});
    let text = serde_json::to_string_pretty(&manifest).unwrap();
    fs::write(out.join(format!("manifest-{edition}.json")), &text).map_err(err)?;
    fs::write(app.join("update-manifest.json"), serde_json::to_string(&manifest).unwrap()).map_err(err)?; // ships inside the app
    let total: u64 = mpacks.values().map(|p| p["size"].as_u64().unwrap()).sum();
    println!("{edition}: {} files in {} packs, {:.0} MB", mfiles.len(), mpacks.len(), total as f64 / 1e6);
    Ok(manifest)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 5 {
        eprintln!("usage: update-packs <app folder> <edition> <exe name> <version> <out folder>");
        std::process::exit(2);
    }
    if let Err(e) = make(Path::new(&a[0]), &a[1], &a[2], &a[3], Path::new(&a[4])) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn big_folders_split_into_subfolders_and_names_match_python() {
        let mb = 1024 * 1024;
        let files = vec![
            ("a.dll".to_string(), 10 * mb),
            ("lib/x/one.so".to_string(), 30 * mb),
            ("lib/y/two.so".to_string(), 30 * mb),
            ("small/z.txt".to_string(), 1),
        ];
        let g = group(&files, "", 0);
        let keys: Vec<_> = g.keys().cloned().collect();
        assert_eq!(keys, ["lib/x", "lib/y", "root/files", "small"]);
        assert_eq!(pack_name("win", "root/files"), "win-pack-root.files.zip");
        assert_eq!(pack_name("gpu", "lib/x y+z"), "gpu-pack-lib.x.y.z.zip");
        assert_eq!(pack_name("win", "app"), "win-pack-app.zip");
    }

    #[test]
    fn packs_hold_every_file_with_its_hash() {
        let dir = std::env::temp_dir().join(format!("packs_{}", std::process::id()));
        let (app, out) = (dir.join("RocketLander"), dir.join("update"));
        fs::create_dir_all(app.join("data")).unwrap();
        fs::write(app.join("RocketLander.exe"), b"exe bytes").unwrap();
        fs::write(app.join("data/level.json"), b"{}").unwrap();
        let m = make(&app, "win", "RocketLander.exe", "9.9.9", &out).unwrap();
        assert_eq!(m["files"]["RocketLander.exe"]["pack"], "win-pack-app.zip");
        assert_eq!(m["files"]["data/level.json"]["pack"], "win-pack-root.zip");
        // sha256 of b"{}"
        assert_eq!(
            m["files"]["data/level.json"]["sha256"],
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
        );
        let mut z = zip::ZipArchive::new(fs::File::open(out.join("win-pack-root.zip")).unwrap()).unwrap();
        let mut text = String::new();
        io::Read::read_to_string(&mut z.by_name("data/level.json").unwrap(), &mut text).unwrap();
        assert_eq!(text, "{}");
        assert!(out.join("manifest-win.json").exists() && app.join("update-manifest.json").exists());
        // a second run skips the manifest it left in the app folder
        let again = make(&app, "win", "RocketLander.exe", "9.9.9", &out).unwrap();
        assert_eq!(again["files"].as_object().unwrap().len(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }
}
