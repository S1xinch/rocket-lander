//! numpy .npz files (a zip of .npy arrays), the format every brain and checkpoint is saved in.
//! Reads what np.savez and np.savez_compressed write; writes what np.savez writes, so Python can read it back.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum Array {
    F32(Vec<usize>, Vec<f32>),
    I64(Vec<usize>, Vec<i64>),
    Str(String), // a 0-d numpy text array, like a brain's "meta"
}

impl Array {
    pub fn f32(&self) -> Option<(&[usize], &[f32])> {
        match self {
            Array::F32(s, d) => Some((s, d)),
            _ => None,
        }
    }
    pub fn int(&self) -> Option<i64> {
        match self {
            Array::I64(_, d) if d.len() == 1 => Some(d[0]),
            _ => None,
        }
    }
}

pub type Npz = BTreeMap<String, Array>;
/// Float arrays at float64: name -> (shape, values).
pub type Wide = BTreeMap<String, (Vec<usize>, Vec<f64>)>;

fn bad(msg: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg)
}

/// Value of `key` in numpy's header dict, e.g. "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }".
fn header_field<'a>(h: &'a str, key: &str) -> Option<&'a str> {
    let start = h.find(&format!("'{key}':"))? + key.len() + 3;
    let rest = h[start..].trim_start();
    let end = if rest.starts_with('(') { rest.find(')')? + 1 } else { rest.find(',')? };
    Some(rest[..end].trim().trim_matches('\''))
}

/// A .npy file's dtype, shape and data bytes.
fn npy_parts(bytes: &[u8]) -> std::io::Result<(String, Vec<usize>, &[u8])> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(bad("not a .npy array".into()));
    }
    let (hlen, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, 12),
    };
    let header = std::str::from_utf8(&bytes[start..start + hlen]).map_err(|e| bad(e.to_string()))?;
    let data = &bytes[start + hlen..];
    let descr = header_field(header, "descr").ok_or_else(|| bad(format!("no dtype in {header}")))?;
    if header_field(header, "fortran_order") != Some("False") {
        return Err(bad("Fortran-ordered arrays aren't supported".into()));
    }
    let shape: Vec<usize> = header_field(header, "shape")
        .unwrap_or("()")
        .trim_matches(|c| c == '(' || c == ')')
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().map_err(|_| bad(format!("bad shape in {header}"))))
        .collect::<Result<_, _>>()?;
    Ok((descr.to_string(), shape, data))
}

fn parse_npy(bytes: &[u8]) -> std::io::Result<Array> {
    let (descr, shape, data) = npy_parts(bytes)?;
    let descr = descr.as_str();
    let n: usize = shape.iter().product();
    let chunks = |size: usize| {
        if data.len() < n * size {
            return Err(bad(format!("array data too short for shape {shape:?}")));
        }
        Ok(data[..n * size].chunks_exact(size))
    };
    Ok(match descr {
        "<f4" => Array::F32(shape.clone(), chunks(4)?.map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        "<f8" => {
            Array::F32(shape.clone(), chunks(8)?.map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect())
        }
        "<i8" => Array::I64(shape.clone(), chunks(8)?.map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
        "<i4" => {
            Array::I64(shape.clone(), chunks(4)?.map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect())
        }
        "|b1" => Array::I64(shape.clone(), chunks(1)?.map(|c| (c[0] != 0) as i64).collect()),
        d if d.starts_with("<U") => {
            // UTF-32 code points, padded with zeros
            let chars = chunks(4 * d[2..].parse::<usize>().map_err(|_| bad(format!("bad dtype {d}")))?)?
                .flat_map(|c| c.as_chunks::<4>().0.iter().map(|u| u32::from_le_bytes(*u)).collect::<Vec<_>>())
                .take_while(|&u| u != 0)
                .map(|u| char::from_u32(u).unwrap_or('\u{fffd}'))
                .collect();
            Array::Str(chars)
        }
        d => return Err(bad(format!("unsupported dtype {d}"))),
    })
}

/// Every float array at full float64 precision (read() keeps float32), for checking against Python's float64 maths.
pub fn read_f64(path: &Path) -> std::io::Result<Wide> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(path)?).map_err(|e| bad(format!("{path:?}: {e}")))?;
    let mut out = BTreeMap::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| bad(e.to_string()))?;
        let name = f.name().map_err(|e| bad(e.to_string()))?.trim_end_matches(".npy").to_string();
        let mut bytes = vec![];
        f.read_to_end(&mut bytes)?;
        let (descr, shape, data) = npy_parts(&bytes)?;
        let n: usize = shape.iter().product();
        let vals: Vec<f64> = match descr.as_str() {
            "<f8" => data.as_chunks::<8>().0.iter().take(n).map(|c| f64::from_le_bytes(*c)).collect(),
            "<f4" => data.as_chunks::<4>().0.iter().take(n).map(|c| f32::from_le_bytes(*c) as f64).collect(),
            _ => continue,
        };
        out.insert(name, (shape, vals));
    }
    Ok(out)
}

pub fn read(path: &Path) -> std::io::Result<Npz> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(path)?).map_err(|e| bad(format!("{path:?}: {e}")))?;
    let mut out = Npz::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| bad(e.to_string()))?;
        let name = f.name().map_err(|e| bad(e.to_string()))?.trim_end_matches(".npy").to_string();
        let mut bytes = vec![];
        f.read_to_end(&mut bytes)?;
        out.insert(name, parse_npy(&bytes)?);
    }
    Ok(out)
}

fn npy_bytes(a: &Array) -> Vec<u8> {
    let (descr, shape, data): (String, Vec<usize>, Vec<u8>) = match a {
        Array::F32(s, d) => ("<f4".into(), s.clone(), d.iter().flat_map(|v| v.to_le_bytes()).collect()),
        Array::I64(s, d) => ("<i8".into(), s.clone(), d.iter().flat_map(|v| v.to_le_bytes()).collect()),
        Array::Str(t) => {
            let n = t.chars().count().max(1);
            let mut d: Vec<u8> = t.chars().flat_map(|c| (c as u32).to_le_bytes()).collect();
            d.resize(4 * n, 0);
            (format!("<U{n}"), vec![], d)
        }
    };
    let dims = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    // numpy pads the header with spaces so the data starts on a 64-byte boundary, ending in a newline
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    out.extend(data);
    out
}

/// Write like np.savez (uncompressed), next to the file and swapped in, so a crash never leaves half a file.
pub fn write(path: &Path, arrays: &Npz) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp.npz");
    {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&tmp)?);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored)
            .large_file(true);
        for (name, a) in arrays {
            zip.start_file(format!("{name}.npy"), opts).map_err(|e| bad(e.to_string()))?;
            zip.write_all(&npy_bytes(a))?;
        }
        zip.finish().map_err(|e| bad(e.to_string()))?;
    }
    swap_in(&tmp, path)
}

/// Replace `path` with `tmp`, retrying for a second: on Windows a virus scanner or the app may hold the file briefly.
pub fn swap_in(tmp: &Path, path: &Path) -> std::io::Result<()> {
    for tries in 0..20 {
        match std::fs::rename(tmp, path) {
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && tries < 19 => {
                std::thread::sleep(std::time::Duration::from_millis(50))
            }
            r => return r,
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrays_survive_a_round_trip() {
        let dir = std::env::temp_dir().join(format!("npz-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.npz");
        let mut a = Npz::new();
        a.insert("w0".into(), Array::F32(vec![2, 3], vec![1.0, -2.5, 3.0, 0.0, 1e-30, f32::MAX]));
        a.insert("b0".into(), Array::F32(vec![3], vec![0.5, 0.25, -0.125]));
        a.insert("n_layers".into(), Array::I64(vec![], vec![3]));
        a.insert("meta".into(), Array::Str("{\"timesteps\": 5, \"name\": \"Mond ☾\"}".into()));
        write(&path, &a).unwrap();
        assert_eq!(read(&path).unwrap(), a);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn header_is_numpy_shaped() {
        let b = npy_bytes(&Array::F32(vec![56, 128], vec![0.0; 56 * 128]));
        let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        assert!(
            std::str::from_utf8(&b[10..10 + hlen])
                .unwrap()
                .starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (56, 128), }")
        );
    }
}
