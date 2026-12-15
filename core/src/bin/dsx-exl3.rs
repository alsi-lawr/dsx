//! Prepare just the dense part for DSX's existing FP16 kernels. Original EXL3
//! experts and official FP8 Engram tables remain memory mapped in place.
use anyhow::{Context, Result, ensure};
use dsx_core::{exl3::Matrix, safetensors::SafeTensors};
use serde_json::json;
use std::{collections::BTreeMap, fs, io::Write, path::PathBuf};

fn main() -> Result<()> {
    let dir = PathBuf::from(std::env::args_os().nth(1).context("usage: dsx-exl3 MODEL_DIR")?);
    let st = SafeTensors::open(&dir, &[])?;
    let mut groups = BTreeMap::<String, BTreeMap<usize, Matrix>>::new();
    for key in st.tensors.keys() {
        let Some(p) = key.strip_suffix(".trellis") else { continue };
        if p.contains(".ffn.experts.") {
            continue;
        }
        let (dest, group) = match p.rsplit_once(".slice.") {
            Some((name, i)) => (name, i.parse::<usize>()?),
            None => (p, 0),
        };
        let x = Matrix::read(&st, p)?;
        ensure!(x.k2 == 12, "{p}: expected 6 bpw dense matrices");
        let slices = groups.entry(format!("{dest}.weight")).or_default();
        ensure!(slices.insert(group, x).is_none(), "{p}: duplicate slice");
    }
    ensure!(groups.contains_key("head.weight"), "no EXL3 head");
    let mut header = serde_json::Map::new();
    let mut pos = 0usize;
    for (name, parts) in &groups {
        let x = &parts.first_key_value().unwrap().1;
        ensure!(
            parts.keys().copied().eq(0..parts.len()) && parts.values().all(|m| m.k == x.k && m.n == x.n),
            "{name}: incompatible slices"
        );
        let rows = x.n * parts.len();
        let end = pos + 2 * x.k * rows;
        header.insert(name.clone(), json!({"dtype":"F16","shape":[rows, x.k],"data_offsets":[pos,end]}));
        pos = end;
    }
    let mut prefix = serde_json::to_vec(&header)?;
    prefix.resize(prefix.len().next_multiple_of(8), b' ');
    fs::create_dir_all(dir.join("dsx"))?;
    let path = dir.join("dsx/dense.safetensors");
    let tmp = dir.join(format!("dsx/dense.{}.tmp", std::process::id()));
    let mut out = fs::File::create_new(&tmp)?;
    out.write_all(&(prefix.len() as u64).to_le_bytes())?;
    out.write_all(&prefix)?;
    for (name, parts) in groups {
        eprintln!("{name} ({} slices)", parts.len());
        for x in parts.values() {
            let data = x.expand();
            use half::slice::HalfFloatSliceExt;
            let words = data.as_slice().reinterpret_cast();
            // Safetensors F16 payloads are little-endian.
            #[cfg(not(target_endian = "little"))]
            compile_error!("dsx-exl3 requires a little-endian target");
            out.write_all(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 2) })?;
        }
    }
    out.sync_all()?;
    ensure!(out.metadata()?.len() == (8 + prefix.len() + pos) as u64, "wrong dense cache length");
    fs::rename(tmp, path)?;
    eprintln!("{} dense matrices, {:.2} GB", header.len(), pos as f64 / 1e9);
    Ok(())
}
