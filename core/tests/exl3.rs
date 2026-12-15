use dsx_core::{exl3, safetensors::SafeTensors, t16};
use half::f16;
use std::path::Path;

// These fixtures were written by ExLlamaV3 with DSX's patched codebook, but
// its original tensor-core permutation and 16-bit windows.
#[test]
fn windows_and_positions_match_exllamav3() {
    for (kname, k2) in [("2", 4), ("2.5", 5)] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/data/t16/t16_golden_K{kname}_tc.safetensors"));
        let st = SafeTensors::open_file(&path).unwrap();
        let tr = st.bytes(st.get("trellis").unwrap());
        let inner = st.bytes(st.get("w_inner").unwrap());
        for (idx, tile) in tr.chunks_exact(16 * k2).enumerate() {
            for r in 0..16 {
                for c in 0..16 {
                    let a = 2 * ((idx / 16 * 16 + r) * 256 + (idx % 16) * 16 + c);
                    let v = f16::from_le_bytes([inner[a], inner[a + 1]]).to_f32();
                    assert_eq!(v, t16::value(exl3::state(tile, k2, exl3::position(r, c))));
                }
            }
        }
    }
}

#[test]
fn six_bit_projection_slices_share_one_checked_span() {
    let dir = std::env::temp_dir().join(format!("dsx-packed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("parts.safetensors");
    let mut data = vec![];
    let mut header = serde_json::Map::new();
    for i in 0..2 {
        for (name, dtype, dims, bytes) in [
            ("suh", "F16", vec![128], vec![0; 256]),
            ("svh", "F16", vec![256], vec![0; 512]),
            ("mul1", "I32", vec![1], exl3::MUL.to_le_bytes().to_vec()),
            ("trellis", "I16", vec![8, 16, 96], vec![i; 8 * 16 * 192]),
        ] {
            let start = data.len();
            data.extend(bytes);
            header.insert(
                format!("wo.slice.{i}.{name}"),
                serde_json::json!({
                    "dtype": dtype, "shape": dims, "data_offsets": [start, data.len()]
                }),
            );
        }
    }
    let h = serde_json::to_vec(&header).unwrap();
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend(h);
    file.extend(&data);
    std::fs::write(&path, file).unwrap();
    let mut st = SafeTensors::open_file(&path).unwrap();
    let (ty, bytes, k, n) = exl3::Matrix::packed(&st, "wo", 2).unwrap();
    assert_eq!(ty, dsx_core::gguf::GType::Exl3K6);
    assert_eq!((k, n), (128, 512));
    assert_eq!(bytes.len(), 2 * t16::matrix_bytes(ty, 128, 256));
    assert_eq!(bytes, data);
    assert!(exl3::Matrix::packed(&st, "wo", 3).is_err());
    // A second valid group that aliases the first must never extend the mmap slice.
    for name in ["suh", "svh", "mul1", "trellis"] {
        let t = st.tensors[&format!("wo.slice.0.{name}")].clone();
        st.tensors.insert(format!("wo.slice.1.{name}"), t);
    }
    assert!(exl3::Matrix::packed(&st, "wo", 2).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
