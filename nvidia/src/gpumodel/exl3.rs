//! The main model and the DSpark side GPU both use the same packed output head.
//! A grouped projection selects one complete matrix, including its own scales.
use super::{Arg, DMat, Gpu, Kernel, Result};
use anyhow::ensure;
use std::collections::HashMap;

impl DMat {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exl3_linear(
        &self,
        g: &Gpu,
        kernels: &HashMap<&'static str, Kernel>,
        r0: usize,
        n: usize,
        x: u64,
        ldx: usize,
        y: u64,
        ldy: usize,
        t: usize,
        activations: u64,
        prefill_weights: Option<u64>,
        half_input: bool,
    ) -> Result<()> {
        let k = self.cols;
        let bytes = crate::t16::matrix_bytes(self.ty, k, n);
        ensure!(
            n > 0
                && n % 128 == 0
                && k % 128 == 0
                && r0 % n == 0
                && self.rows % n == 0
                && r0 + n <= self.rows
                && self.buf.bytes == bytes * (self.rows / n),
            "EXL3 dense operation needs one full projection"
        );
        ensure!(
            ldx >= k && ldy >= n && t != 0,
            "invalid EXL3 activation shape"
        );
        ensure!(
            prefill_weights.is_some() || (t <= crate::handoff::MAXT && k <= 32768),
            "EXL3 decode scratch exceeded"
        );
        let w = self.buf.ptr + (bytes * (r0 / n)) as u64;
        let svh = w + (2 * k) as u64;
        let tr = svh + (2 * n + 4) as u64;
        let grid = |width| (((width / 128 * t) as u32).div_ceil(4), 1, 1);
        g.launch(
            kernels["exl3_dense_pre"],
            grid(k),
            128,
            0,
            &[
                Arg::P(x),
                Arg::P(w),
                Arg::P(activations),
                Arg::I(k as i32),
                Arg::I(ldx as i32),
                Arg::I(t as i32),
                Arg::I(half_input as i32),
                Arg::I(prefill_weights.is_some() as i32),
            ],
        )?;
        if let Some(scratch) = prefill_weights {
            g.launch(
                kernels["dequant_exl3_f16"],
                (((k / 16 * (n / 16)) as u32).div_ceil(8), 1, 1),
                256,
                0,
                &[
                    Arg::I(12),
                    Arg::P(tr),
                    Arg::P(scratch),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )?;
            g.gemm_f16(activations, scratch, y, t, k, n, ldy)?;
        } else {
            g.launch(
                kernels["exl3_dense_gemv"],
                ((n / 16) as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(tr),
                    Arg::P(activations),
                    Arg::P(y),
                    Arg::I(k as i32),
                    Arg::I(n as i32),
                    Arg::I(ldy as i32),
                    Arg::I(t as i32),
                ],
            )?;
        }
        g.launch(
            kernels["exl3_dense_post"],
            grid(n),
            128,
            0,
            &[
                Arg::P(y),
                Arg::P(svh),
                Arg::I(n as i32),
                Arg::I(ldy as i32),
                Arg::I(t as i32),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GType;
    use dsx_core::exl3::{MUL, Matrix};
    use half::f16;

    #[test]
    #[ignore = "requires an NVIDIA GPU"]
    fn six_bit_dense_matches_fp16_reference() -> Result<()> {
        let g = Gpu::new(0)?;
        let mut kernels = HashMap::new();
        for name in [
            "exl3_dense_pre",
            "exl3_dense_gemv",
            "dequant_exl3_f16",
            "exl3_dense_post",
        ] {
            kernels.insert(name, g.kernel(name)?);
        }
        let (k, n) = (512, 256);
        let (ldx, ldy) = (k + 32, n + 48);
        let ty = GType::Exl3K6;
        let mut seed = 117u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut raw = vec![];
        for _ in 0..k + n {
            raw.extend(f16::from_f32((next() as f32 - 128.) / 512.).to_le_bytes());
        }
        raw.extend(MUL.to_le_bytes());
        raw.extend((0..crate::t16::trellis_bytes(12, k, n)).map(|_| next()));
        let reference = Matrix::from_packed(&raw, ty, k, n).expand();
        // The second group starts after the first group's complete scale and trellis region.
        let mut groups = vec![0; raw.len()];
        groups.extend(raw);
        let w = DMat {
            buf: g.upload(&groups)?,
            scale: None,
            ty,
            rows: n * 2,
            cols: k,
            act_fp8: false,
            q8r: false,
            q6: None,
        };
        let x: Vec<f32> = (0..ldx * 33)
            .map(|_| (next() as f32 - 128.) / 128.)
            .collect();
        let x32 = g.upload(&x)?;
        let x16 = g.upload(&x.iter().map(|&a| f16::from_f32(a)).collect::<Vec<_>>())?;
        let scratch = g.alloc(k * n * 2)?;
        let a = g.alloc(33 * k * 4)?;
        for (t, prefill, half_input) in [
            (1, false, false),
            (2, false, false),
            (4, false, false),
            (5, false, false),
            (8, false, false),
            (9, true, false),
            (33, true, true),
        ] {
            let y = g.alloc_zeroed(t * ldy * 4)?;
            let input = if half_input { x16.ptr } else { x32.ptr };
            w.exl3_linear(
                &g,
                &kernels,
                n,
                n,
                input,
                ldx,
                y.ptr,
                ldy,
                t,
                a.ptr,
                prefill.then_some(scratch.ptr),
                half_input,
            )?;
            let out = g.download::<f32>(y.ptr, t * ldy)?;
            let (mut error, mut norm) = (0.0, 0.0);
            for (src, dst) in x.chunks_exact(ldx).zip(out.chunks_exact(ldy)) {
                assert!(dst[n..].iter().all(|&v| v == 0.0));
                for (row, &value) in reference.chunks_exact(k).zip(dst) {
                    let want: f32 = row.iter().zip(src).map(|(v, x)| v.to_f32() * x).sum();
                    error += (value - want).powi(2);
                    norm += want * want;
                }
            }
            let rel = (error / norm).sqrt();
            println!(
                "six-bit t={t}, prefill={prefill}, half_input={half_input}, relative L2 {rel}"
            );
            assert!(rel < 0.001);
        }
        Ok(())
    }
}
