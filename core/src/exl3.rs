//! EXL3 mul1. Each packed matrix occupies adjacent suh, svh, mul1 and trellis tensors.
//! The circular streams use tensor-core positions within a tile, unlike DSX T16.
use crate::{gguf::GType, numerics::fwht_blocks, safetensors::SafeTensors};
use anyhow::{Result, ensure};
use half::f16;
use rayon::prelude::*;

pub const MUL: u32 = 0x83dc_d12d;

pub fn value(state: u32) -> f32 {
    let p = state.wrapping_mul(MUL);
    let b = p.to_le_bytes().into_iter().map(u32::from).sum::<u32>();
    f16::from_f32(
        (1024 + b) as f32 * f16::from_bits(0x1eee).to_f32() + f16::from_bits(0xc931).to_f32(),
    )
    .to_f32()
}

pub fn state(tile: &[u8], k2: usize, t: usize) -> u32 {
    let bits = 128 * k2;
    let start = ((t + 1) * k2 / 2 + bits - 16) % bits;
    let word = |i: usize| u32::from_le_bytes(tile[i..i + 4].try_into().unwrap()) as u64;
    let i = (start / 32) * 4;
    (((word(i) << 32 | word((i + 4) % tile.len())) >> (48 - start % 32)) & 65535) as u32
}

pub fn position(r: usize, c: usize) -> usize {
    ((c & 7) << 5) | ((r & 6) << 2) | ((c & 8) >> 1) | ((r & 8) >> 2) | (r & 1)
}

pub struct Matrix<'a> {
    pub k: usize,
    pub n: usize,
    pub k2: usize,
    pub suh: &'a [u8],
    pub svh: &'a [u8],
    pub trellis: &'a [u8],
}

impl<'a> Matrix<'a> {
    pub fn read(st: &'a SafeTensors, prefix: &str) -> Result<Self> {
        let get = |part| st.get(&format!("{prefix}.{part}"));
        let (a, b, m, tr) = (get("suh")?, get("svh")?, get("mul1")?, get("trellis")?);
        ensure!(
            tr.dtype == "I16" && tr.shape.len() == 3 && matches!(tr.shape[2], 32 | 40 | 96),
            "{prefix}: expected 2, 2.5 or 6 bpw EXL3"
        );
        let (k, n, k2) = (tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2] / 8);
        ensure!(
            k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0,
            "{prefix}: unsupported Hadamard dimensions {k}x{n}"
        );
        ensure!(
            a.dtype == "F16" && a.shape == [k] && b.dtype == "F16" && b.shape == [n],
            "{prefix}: invalid scales"
        );
        ensure!(
            m.dtype == "I32" && st.bytes(m) == MUL.to_le_bytes(),
            "{prefix}: expected the EXL3 mul1 codebook"
        );
        let (suh, svh, trellis) = (st.bytes(a), st.bytes(b), st.bytes(tr));
        ensure!(
            suh.len() == 2 * k
                && svh.len() == 2 * n
                && trellis.len() == crate::t16::trellis_bytes(k2, k, n),
            "{prefix}: invalid byte ranges"
        );
        Ok(Self {
            k,
            n,
            k2,
            suh,
            svh,
            trellis,
        })
    }

    /// The grouped output projection is a sequence of equally sized matrices,
    /// each with its own scales and trellis. Prove adjacency in one mmap before
    /// constructing the single slice used for upload.
    pub fn packed(
        st: &'a SafeTensors,
        prefix: &str,
        groups: usize,
    ) -> Result<(GType, &'a [u8], usize, usize)> {
        ensure!(groups > 0, "{prefix}: empty group");
        let name = |i| {
            if groups == 1 {
                prefix.to_owned()
            } else {
                format!("{prefix}.slice.{i}")
            }
        };
        let first = name(0);
        let x = Self::read(st, &first)?;
        let ty = match x.k2 {
            4 => GType::Exl3K2,
            5 => GType::Exl3K25,
            12 => GType::Exl3K6,
            _ => anyhow::bail!("{prefix}: unsupported bit width"),
        };
        let mut region = st.get(&format!("{first}.suh"))?.clone();
        region.end = region.start;
        for i in 0..groups {
            let p = name(i);
            if i > 0 {
                let part = Self::read(st, &p)?;
                ensure!(
                    (part.k, part.n, part.k2) == (x.k, x.n, x.k2),
                    "{p}: mismatched projection slices"
                );
            }
            for part in ["suh", "svh", "mul1", "trellis"] {
                let t = st.get(&format!("{p}.{part}"))?;
                ensure!(
                    t.file == region.file && t.start == region.end,
                    "{p}: noncontiguous EXL3 {part}"
                );
                region.end = t.end;
            }
        }
        Ok((ty, st.bytes(&region), x.k, x.n * groups))
    }

    pub fn from_packed(bytes: &'a [u8], ty: GType, k: usize, n: usize) -> Self {
        let k2 = crate::t16::k2(ty).unwrap();
        let (suh, tail) = bytes.split_at(2 * k);
        let (svh, tail) = tail.split_at(2 * n);
        Self {
            k,
            n,
            k2,
            suh,
            svh,
            trellis: &tail[4..],
        }
    }

    // Expand one 128x128 Hadamard block at a time. Neither the full inner matrix
    // nor a second copy of the routed experts is needed.
    pub fn expand(&self) -> Vec<f16> {
        let (k, n, k2) = (self.k, self.n, self.k2);
        let scales = |b: &[u8]| {
            b.chunks_exact(2)
                .map(|p| f16::from_le_bytes([p[0], p[1]]).to_f32())
                .collect::<Vec<_>>()
        };
        let (a, b) = (scales(self.suh), scales(self.svh));
        let mut out = vec![f16::ZERO; k * n];
        out.par_chunks_mut(k * 128)
            .enumerate()
            .for_each(|(ob, rows)| {
                let mut v = vec![0f32; 128 * 128];
                for ib in 0..k / 128 {
                    for i in 0..8 {
                        for j in 0..8 {
                            let p = ((ib * 8 + i) * (n / 16) + ob * 8 + j) * 16 * k2;
                            let tile = &self.trellis[p..p + 16 * k2];
                            for r in 0..16 {
                                for c in 0..16 {
                                    v[(16 * i + r) * 128 + 16 * j + c] =
                                        value(state(tile, k2, position(r, c)));
                                }
                            }
                        }
                    }
                    fwht_blocks(&mut v);
                    for i in 0..128 {
                        for j in 0..i {
                            v.swap(i * 128 + j, j * 128 + i);
                        }
                    }
                    fwht_blocks(&mut v);
                    for j in 0..128 {
                        for i in 0..128 {
                            rows[j * k + ib * 128 + i] =
                                f16::from_f32(v[j * 128 + i] * a[ib * 128 + i] * b[ob * 128 + j]);
                        }
                    }
                }
            });
        out
    }
}
