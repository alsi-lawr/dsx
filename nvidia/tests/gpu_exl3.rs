#![cfg(feature = "cuda")]
use anyhow::Result;
use dsx::{
    cpu::{
        moe::{CpuMoe, ExpertW},
        pool::{Pool, topology},
    },
    experts::{ExpCfg, GpuExperts, RawExpert},
    gguf::GType,
    gpu::{Arg, Gpu},
    t16,
};
use dsx_core::exl3;
use half::f16;
use std::time::Duration;

fn random_matrix(k: usize, n: usize, ty: GType, seed: &mut u32) -> Vec<u8> {
    let mut rand = || {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 24) as u8
    };
    let mut m = vec![];
    for _ in 0..k + n {
        let x = (rand() as f32 - 128.0) / 512.0;
        m.extend(f16::from_f32(x).to_le_bytes());
    }
    m.extend(exl3::MUL.to_le_bytes());
    m.extend((0..t16::trellis_bytes(t16::k2(ty).unwrap(), k, n)).map(|_| rand()));
    m
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn native_prefill_and_decode() -> Result<()> {
    let g = Gpu::new(0)?;
    let (k, n) = (512, 256);
    let mut cpu = CpuMoe::new(Pool::new(&topology().sync_pool(), Duration::from_millis(2)));
    let mut seed = 119u32;
    let x: Vec<_> = (0..k).map(|i| (i as f32 * 0.13).cos() * 0.25).collect();
    for ty in [GType::Exl3K2, GType::Exl3K25] {
        let k2 = t16::k2(ty).unwrap();
        let gate = random_matrix(k, n, ty, &mut seed);
        let up = random_matrix(k, n, ty, &mut seed);
        let down = random_matrix(n, k, ty, &mut seed);
        let cfg = ExpCfg {
            n_layers: 1,
            n_experts: 1,
            inter: n,
            dim: k,
            lim: 10.0,
            rot: 0,
        };
        let store = GpuExperts::build(
            &g,
            cfg,
            &[(
                (0, 0),
                RawExpert {
                    gate: &gate,
                    up: &up,
                    down: &down,
                    gu: ty,
                    dn: ty,
                },
            )],
            true,
        )?;
        let xg = g.upload(&x)?;
        let y = g.alloc(k * 4)?;
        let ids = g.upload(&[0i32])?;
        let w = g.upload(&[0.73f32])?;
        store.run_device_fast(&g, 0, ids.ptr, w.ptr, 1, 1, xg.ptr, y.ptr)?;
        let mut got = vec![0.0f32; k];
        g.dtoh(&mut got, y.ptr)?;
        let mut want = vec![0.0f32; k];
        cpu.forward(
            &[ExpertW {
                gate: &gate,
                up: &up,
                down: &down,
                gu: ty,
                dn: ty,
            }],
            k,
            &x,
            1,
            &[0.73],
            &mut want,
        );
        let rel = got.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / want.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("{ty:?} CPU/GPU decode relative L2 error {rel}");
        assert!(rel < 0.01);
        let mat = exl3::Matrix::from_expert(&gate, ty, k, n);
        let raw = g.upload(mat.trellis)?;
        let inner = g.alloc(2 * k * n)?;
        let (resident, ..) = store.slot_ptrs(0, 0).unwrap();
        for p in [raw.ptr, resident] {
            g.launch(
                g.kernel("dequant_exl3_f16")?,
                ((k * n / 2048) as u32, 1, 1),
                256,
                0,
                &[Arg::I(k2 as i32), Arg::P(p), Arg::P(inner.ptr), Arg::I(n as i32), Arg::I(k as i32)],
            )?;
            let mut result = vec![f16::ZERO; k * n];
            g.dtoh(&mut result, inner.ptr)?;
            for (i, tile) in mat.trellis.chunks_exact(16 * k2).enumerate() {
                for t in 0..256 {
                    let row = (i / (n / 16)) * 16 + (t / 8 % 4) * 2 + (t % 2) + (t / 2 % 2) * 8;
                    let col = (i % (n / 16)) * 16 + t / 32 + (t / 4 % 2) * 8;
                    assert_eq!(result[col * k + row].to_f32(), exl3::value(exl3::state(tile, k2, t)));
                }
            }
        }
    }
    Ok(())
}
