use dsx_core::{exl3, safetensors::SafeTensors, t16};
use half::f16;
use std::path::Path;

// These fixtures were written by ExLlamaV3 with DSX's patched codebook, but
// its original tensor-core permutation and 16-bit windows.
#[test]
fn windows_and_positions_match_exllamav3() {
    for (kname, k2) in [("2", 4), ("2.5", 5)] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/data/t16/t16_golden_K{kname}_tc.safetensors"));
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
