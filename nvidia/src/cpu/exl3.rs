//! Decode EXL3 tensor-core tiles in their native order. Each 8-position run
//! contributes four inputs to two outputs, c and c+8.
use super::t16k::{Act, M1_C0, M1_CB, M1_MUL};
use dsx_core::exl3::{position, state};

pub fn scales(m: &[u8], _k2: usize, k: usize, n: usize) -> (&[u8], &[u8]) {
    (&m[..2 * k], &m[2 * k..2 * (k + n)])
}

#[allow(clippy::too_many_arguments)]
pub fn gemv(m: &[u8], k2: usize, k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    let tr = &m[2 * (k + n) + 4..];
    assert!(matches!(k2, 4 | 5) && tr.len() == k * n * k2 / 16);
    assert!(nb0 <= nb1 && nb1 <= n / 16 && g0 < g1 && g1 <= k / 256 && a.x4.len() >= k / 2);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { avx2(tr, k2, n, a, nb0, nb1, out, g0, g1) };
    }
    scalar(tr, k2, n, a, nb0, nb1, out, g0, g1)
}

#[allow(clippy::too_many_arguments)]
fn scalar(tr: &[u8], k2: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    for nb in nb0..nb1 {
        for c in 0..16 {
            let dst = &mut out[(nb - nb0) * 16 + c];
            if g0 == 0 {
                *dst = 0.0;
            }
            for gr in g0..g1 {
                let mut sum = 0;
                for kb in gr * 16..gr * 16 + 16 {
                    let p = (kb * (n / 16) + nb) * 16 * k2;
                    for r in 0..16 {
                        let s = state(&tr[p..p + 16 * k2], k2, position(r, c)).wrapping_mul(M1_MUL);
                        let q = (a.x4[kb * 8 + r / 2] >> (16 * (r % 2))) as i8 as i32;
                        sum += q * s.to_le_bytes().into_iter().map(i32::from).sum::<i32>();
                    }
                }
                *dst += a.d[gr] * (M1_CB * sum as f32 - M1_C0 * a.s[gr] as f32);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2(tr: &[u8], k2: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    use std::arch::x86_64::*;
    let shifts = if k2 == 4 {
        _mm256_setr_epi32(14, 12, 10, 8, 6, 4, 2, 0)
    } else {
        _mm256_setr_epi32(18, 15, 13, 10, 8, 5, 3, 0)
    };
    let lshift = _mm256_sub_epi32(_mm256_set1_epi32(32), shifts);
    let count = 4 * k2;
    for nb in nb0..nb1 {
        let y = &mut out[16 * (nb - nb0)..][..16];
        if g0 == 0 {
            y.fill(0.0);
        }
        for gr in g0..g1 {
            let mut acc = [_mm256_setzero_si256(); 8];
            for kb in 16 * gr..16 * gr + 16 {
                let base = (kb * (n / 16) + nb) * 16 * k2;
                let tile = &tr[base..base + 16 * k2];
                let word = |i: usize| u32::from_le_bytes(tile[4 * i..][..4].try_into().unwrap()) as u64;
                let q = &a.x4[kb * 8..][..8];
                let x: [_; 4] = std::array::from_fn(|i| _mm256_cvtepi8_epi16(_mm_setr_epi32(q[i], q[i + 4], q[i], q[i + 4])));

                for (c, dst) in acc.iter_mut().enumerate() {
                    for (j, &v) in x.iter().enumerate() {
                        let end = (4 * c + j + 1) * 4 * k2;
                        let idx = (end - 1) / 32;
                        let last = word(idx);
                        let prev = word(if idx == 0 { count - 1 } else { idx - 1 });
                        let win = ((prev << 32) | last) >> (32 * (idx + 1) - end);

                        let lo = _mm256_srlv_epi32(_mm256_set1_epi32(win as i32), shifts);
                        let hi = _mm256_sllv_epi32(_mm256_set1_epi32((win >> 32) as i32), lshift);
                        let states = _mm256_and_si256(_mm256_or_si256(hi, lo), _mm256_set1_epi32(65535));
                        let prod = _mm256_mullo_epi32(states, _mm256_set1_epi32(M1_MUL as i32));
                        let sums = _mm256_maddubs_epi16(prod, _mm256_set1_epi8(1));
                        *dst = _mm256_add_epi32(*dst, _mm256_madd_epi16(sums, v));
                    }
                }
            }
            for (c, a8) in acc.into_iter().enumerate() {
                let s = _mm256_hadd_epi32(a8, a8);
                let s = _mm256_hadd_epi32(s, s);
                for (i, val) in [(c, _mm256_extract_epi32::<0>(s)), (c + 8, _mm256_extract_epi32::<4>(s))] {
                    y[i] += a.d[gr] * (M1_CB * val as f32 - M1_C0 * a.s[gr] as f32);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_partial_groups_match_scalar() {
        let (k, n) = (512, 256);
        for k2 in [4, 5] {
            let mut seed = 11u32;
            let mut bytes = vec![0u8; 2 * (k + n) + 4 + k * n * k2 / 16];
            for v in &mut bytes {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 24) as u8;
            }
            let mut a = Act::default();
            let x = (0..k).map(|i| (i as f32 * 0.7).sin()).collect::<Vec<_>>();
            super::super::t16k::prep(&x, &[0, 60].repeat(k), k, &mut a);
            let mut y = vec![0f32; n];
            let mut reference = y.clone();
            scalar(&bytes[2 * (k + n) + 4..], k2, n, &a, 1, 15, &mut reference, 0, 2);
            for g in 0..2 {
                gemv(&bytes, k2, k, n, &a, 1, 15, &mut y, g, g + 1);
            }
            assert_eq!(reference, y);
        }
    }
}
