// Config & GPU shader accuracy tests for IQ3_S INT8 DP4A MoE kernels (moen_gu_dp4a, moen_down_dp4a).
// Run GPU test under lock: cargo test --release moe_dp4a -- --ignored --nocapture
use crate::gmodel::{expert_grid, expert_pipe_n, dp4a_pipe};
use crate::gpu::{self, Gpu, Push};

#[test]
fn dp4a_pipe_names_exist_and_excluded_from_spec() {
    for &p in &[
        "moen_gu_dp4a", "moen_gu_dp4a_m3", "moen_gu_dp4a_m4", "moen_gu_dp4a_m5",
        "moen_down_dp4a", "moen_down_dp4a_m3", "moen_down_dp4a_m4", "moen_down_dp4a_m5",
        "moen_gu_dp4a_k4", "moen_gu_dp4a_k4_m4", "moen_gu_dp4a_k5", "moen_gu_dp4a_k5_m4",
        "moen_gu_dp4a_k6", "moen_gu_dp4a_k6_m4", "moen_gu_dp4a_k7", "moen_gu_dp4a_k7_m4",
        "moen_gu_dp4a_k17", "moen_gu_dp4a_k17_m4",
        "moen_down_dp4a_k4", "moen_down_dp4a_k4_m4", "moen_down_dp4a_k5", "moen_down_dp4a_k5_m4",
        "moen_down_dp4a_k6", "moen_down_dp4a_k6_m4", "moen_down_dp4a_k7", "moen_down_dp4a_k7_m4",
    ] {
        assert!(gpu::MOE_DP4A.iter().any(|&(n, _)| n == p), "{p} missing from MOE_DP4A");
        assert!(!gpu::SPEC.iter().any(|&(n, _)| n == p), "{p} should not be in SPEC");
    }
    assert_eq!(dp4a_pipe("moen_gu", 9, 2), "");
    assert_eq!(dp4a_pipe("moen_gu", 8, 9), "");
    assert_eq!(dp4a_pipe("moen_down", 17, 2), "");
    for k in [4u32, 5, 6, 7, 8, 17] {
        assert!(gpu::MOE_DP4A.iter().any(|&(n, _)| n == dp4a_pipe("moen_gu", k, 2)));
    }
    for k in [4u32, 5, 6, 7, 8] {
        assert!(gpu::MOE_DP4A.iter().any(|&(n, _)| n == dp4a_pipe("moen_down", k, 2)));
    }
    let _ = expert_pipe_n("moen_gu", 8, 2);
}

fn rnd(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

fn make_iq3s_matrix(rows: usize, cols: usize, seed: &mut u32, idx_counter: &mut usize) -> Vec<u8> {
    let nb = cols / 256;
    let mut out = vec![0u8; rows * nb * 110];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 110;
            let d = 0.01 + (rnd(seed) % 200) as f32 * 0.0005;
            let db = f32_to_f16_bits(d);
            out[off] = (db & 0xFF) as u8;
            out[off + 1] = (db >> 8) as u8;
            for i in 0..64 {
                let gi = *idx_counter & 511;
                *idx_counter += 1;
                out[off + 2 + i] = (gi & 0xFF) as u8;
                if gi >= 256 {
                    out[off + 66 + (i / 8)] |= 1u8 << (i % 8);
                }
            }
            for i in 0..32 {
                // Cycle through all 16 sign nibbles cleanly.
                let lo = ((*idx_counter + i) & 0xF) as u8;
                let hi = ((*idx_counter + i * 3 + 7) & 0xF) as u8;
                out[off + 74 + i] = lo | (hi << 4);
            }
            for i in 0..4 {
                let sc0 = (rnd(seed) & 0xF) as u8;
                let sc1 = (rnd(seed) & 0xF) as u8;
                out[off + 106 + i] = sc0 | (sc1 << 4);
            }
        }
    }
    out
}

fn iq3s_dot_q8_cpu(w: &[u8], cols: usize, row: usize, xq: &[u32], xd: &[f32]) -> f32 {
    let nb = cols / 256;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let off = (row * nb + b) * 110;
        let dh = u16::from_le_bytes([w[off], w[off + 1]]);
        let d = crate::quant::f16_to_f32(dh);
        for ib in 0..8 {
            let scb = w[off + 106 + (ib >> 1)];
            let sc = if ib & 1 == 0 { scb & 0xF } else { scb >> 4 };
            let db = d * (1 + 2 * sc as i32) as f32;
            let h = w[off + 66 + ib] as usize;
            let mut acc = 0i32;
            for l in 0..4 {
                let qi0 = w[off + 2 + 8 * ib + 2 * l] as usize | (((h >> (2 * l)) & 1) << 8);
                let qi1 = w[off + 3 + 8 * ib + 2 * l] as usize | (((h >> (2 * l + 1)) & 1) << 8);
                let g0 = crate::iqgrid::IQ3S_GRID[qi0];
                let g1 = crate::iqgrid::IQ3S_GRID[qi1];
                let s = w[off + 74 + 4 * ib + l];
                let x0 = xq[(b * 8 + ib) * 8 + 2 * l];
                let x1 = xq[(b * 8 + ib) * 8 + 2 * l + 1];
                for c in 0..4 {
                    let gv0 = ((g0 >> (8 * c)) & 0xFF) as i32;
                    let wv0 = if (s >> c) & 1 != 0 { -gv0 } else { gv0 };
                    let xv0 = ((x0 >> (8 * c)) & 0xFF) as u8 as i8 as i32;
                    acc += wv0 * xv0;
                    let gv1 = ((g1 >> (8 * c)) & 0xFF) as i32;
                    let wv1 = if (s >> (4 + c)) & 1 != 0 { -gv1 } else { gv1 };
                    let xv1 = ((x1 >> (8 * c)) & 0xFF) as u8 as i8 as i32;
                    acc += wv1 * xv1;
                }
            }
            sum += (acc as f32 * xd[b * 8 + ib]) * db;
        }
    }
    sum
}

fn act_fn(g: f32, u: f32, oai: u32, eb_g: f32, eb_u: f32) -> f32 {
    match oai {
        1 => {
            let gg = (g + eb_g).min(7.0);
            let uu = (u + eb_u).clamp(-7.0, 7.0);
            gg / (1.0 + (-1.702 * gg).exp()) * (uu + 1.0)
        }
        2 => 0.5 * g * (1.0 + (0.7978846 * (g + 0.044715 * g * g * g)).tanh()) * u,
        _ => g / (1.0 + (-g).exp()) * u,
    }
}

fn q8_quant_cpu(x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let nsub = x.len() / 32;
    let mut xq = vec![0u32; nsub * 8];
    let mut xd = vec![0.0f32; nsub];
    for sb in 0..nsub {
        let g = &x[sb * 32..(sb + 1) * 32];
        let am = g.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let dd = am / 127.0;
        let inv = if dd > 0.0 { 1.0 / dd } else { 0.0 };
        xd[sb] = dd;
        for w in 0..8 {
            let mut pk = 0u32;
            for c in 0..4 {
                let q = (g[w * 4 + c] * inv).round_ties_even().clamp(-127.0, 127.0) as i32 as i8 as u8 as u32;
                pk |= q << (8 * c);
            }
            xq[sb * 8 + w] = pk;
        }
    }
    (xq, xd)
}

fn rel_l2_and_cos(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite output: {x} vs {y}");
        let d = (x - y) as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let rel = (num / den.max(1e-24)).sqrt() as f32;
    let cos = (dot / (na.sqrt() * nb.sqrt()).max(1e-24)) as f32;
    (rel, cos)
}

fn upload(g: &mut Gpu, bytes: &[u8]) -> (u64, ash::vk::Buffer) {
    let b = g.buffer(bytes.len().max(4) as u64).unwrap();
    g.upload(b.1, 0, bytes).unwrap();
    b
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/opencode/gpu.lock"]
fn moe_dp4a_iq3s_matches_fp32_and_cpu_q8() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.moe_dp4a {
        eprintln!("GPU lacks moe_dp4a support, skipped");
        return;
    }
    let gt = expert_grid();
    let gbytes: Vec<u8> = gt.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (grid_a, _grid_b) = upload(&mut g, &gbytes);

    let mut seed = 42u32;
    let mut gidx = 0usize;
    for (cols, rows, dn_cols, dn_rows) in [(256usize, 256usize, 256usize, 256usize), (2048, 512, 512, 2048)] {
        let gw_b = make_iq3s_matrix(rows, cols, &mut seed, &mut gidx);
        let uw_b = make_iq3s_matrix(rows, cols, &mut seed, &mut gidx);
        let dw_b = make_iq3s_matrix(dn_rows, dn_cols, &mut seed, &mut gidx);
        let (gw_a, _) = upload(&mut g, &gw_b);
        let (uw_a, _) = upload(&mut g, &uw_b);
        let (dw_a, _) = upload(&mut g, &dw_b);

        let max_n = 8usize;
        let mut x = vec![0.0f32; max_n * cols];
        for t in 0..max_n {
            for i in 0..cols {
                // Sub-block 0 of token 0 stays all-zero to test amax == 0.
                if t == 0 && i < 32 {
                    x[t * cols + i] = 0.0;
                } else {
                    let mut v = ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.001;
                if i % 97 == 0 {
                    v *= 3.0;
                }
                    x[t * cols + i] = v;
                }
            }
        }
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (x_a, _) = upload(&mut g, &xbytes);
        let (mq_a, mq_b) = g.buffer((max_n * cols) as u64).unwrap();
        let (md_a, md_b) = g.buffer((max_n * (cols / 32) * 4) as u64).unwrap();
        let (ms_a, _) = g.buffer((max_n * (cols / 32) * 4) as u64).unwrap();
        let total = max_n * cols / 32;
        let pq = Push::new().addr(x_a).addr(mq_a).addr(md_a).addr(ms_a).u32(cols as u32).u32(total as u32).u32(cols as u32);
        g.dispatch("q8rows", &pq, total.div_ceil(32) as u32);
        g.submit_wait().unwrap();
        let mq_cpu: Vec<u32> = g.download_f32(mq_b, 0, max_n * cols / 4).unwrap().into_iter().map(|f| f.to_bits()).collect();
        let md_cpu = g.download_f32(md_b, 0, max_n * cols / 32).unwrap();

        let pairs: Vec<u32> = (0..max_n as u32).collect();
        let pbytes: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (pairs_a, _) = upload(&mut g, &pbytes);
        let pw: Vec<f32> = (0..max_n).map(|i| 0.05 + 0.03 * i as f32).collect();
        let pwbytes: Vec<u8> = pw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (pw_a, _) = upload(&mut g, &pwbytes);
        let eb_len = 2 * rows + cols;
        let eb: Vec<f32> = (0..eb_len).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let ebbytes: Vec<u8> = eb.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (eb_a, _) = upload(&mut g, &ebbytes);

        let (hh_ref_a, hh_ref_b) = g.buffer((max_n * rows * 4) as u64).unwrap();
        let (hh_dp_a, hh_dp_b) = g.buffer((max_n * rows * 4) as u64).unwrap();
        let (o_ref_a, o_ref_b) = g.buffer((max_n * dn_rows * 4) as u64).unwrap();
        let (o_dp_a, o_dp_b) = g.buffer((max_n * dn_rows * 4) as u64).unwrap();

        for (pc, gu_suf, dn_suf) in [
            (3usize, "_m3", "_m3"),
            (4, "_m4", "_m4"),
            (5, "_m5", "_m5"),
            (8, "", ""),
        ] {
            // Item 0 has pc tokens, item 1 is empty trailing item (pc = 0).
            let tab = [
                gw_a as u32, (gw_a >> 32) as u32, uw_a as u32, (uw_a >> 32) as u32, dw_a as u32, (dw_a >> 32) as u32, 0, pc as u32,
                gw_a as u32, (gw_a >> 32) as u32, uw_a as u32, (uw_a >> 32) as u32, dw_a as u32, (dw_a >> 32) as u32, pc as u32, 0,
            ];
            let tbytes: Vec<u8> = tab.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (tab_a, _) = upload(&mut g, &tbytes);

            for oai in [0u32, 1, 2] {
                let p_ref = Push::new().addr(tab_a).addr(x_a).addr(pairs_a).addr(hh_ref_a).u32(cols as u32).u32(rows as u32).addr(grid_a).u32(8).addr(eb_a).u32(oai).u32(0);
                let p_dp = Push::new().addr(tab_a).addr(mq_a).addr(md_a).addr(pairs_a).addr(hh_dp_a).addr(grid_a).addr(eb_a).u32(cols as u32).u32(rows as u32).u32(oai).u32(0);
                let ref_gu_suf = if gu_suf == "_m3" { "" } else { gu_suf };
                let ref_dn_suf = if dn_suf == "_m3" { "" } else { dn_suf };
                g.dispatch2(&format!("moen_gu_k8_cb8{ref_gu_suf}"), &p_ref, rows.div_ceil(8) as u32, 2);
                g.dispatch2(&format!("moen_gu_dp4a{gu_suf}"), &p_dp, rows.div_ceil(8) as u32, 2);
                g.barrier();
                let pd_ref = Push::new().addr(tab_a).addr(hh_dp_a).addr(o_ref_a).addr(pw_a).u32(dn_cols as u32).u32(dn_rows as u32).addr(grid_a).u32(8).addr(eb_a).u32(oai).u32(0);
                let pd_dp = Push::new().addr(tab_a).addr(hh_dp_a).addr(o_dp_a).addr(pw_a).u32(dn_cols as u32).u32(dn_rows as u32).addr(grid_a).u32(8).addr(eb_a).u32(oai).u32(0);
                g.dispatch2(&format!("moen_down_k8_cb8{ref_dn_suf}"), &pd_ref, dn_rows.div_ceil(16) as u32, 2);
                g.dispatch2(&format!("moen_down_dp4a{dn_suf}"), &pd_dp, dn_rows.div_ceil(16) as u32, 2);
                g.submit_wait().unwrap();

                let hh_dp = g.download_f32(hh_dp_b, 0, pc * rows).unwrap();
                // Exact CPU Q8_0 comparison for token 0 row 0..min(rows,32)
                if pc == 3 && cols == 256 {
                    let mut max_rel = 0.0f32;
                    let max_abs = hh_dp[..rows].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                    for r in 0..rows.min(32) {
                        let gg = iq3s_dot_q8_cpu(&gw_b, cols, r, &mq_cpu[0..cols / 4], &md_cpu[0..cols / 32]);
                        let uu = iq3s_dot_q8_cpu(&uw_b, cols, r, &mq_cpu[0..cols / 4], &md_cpu[0..cols / 32]);
                        let want = act_fn(gg, uu, oai, eb[r], eb[rows + r]);
                        let rel_e = (hh_dp[r] - want).abs() / max_abs;
                        max_rel = max_rel.max(rel_e);
                    }
                    assert!(max_rel < 1e-5, "gu CPU Q8 exact mismatch oai={oai}: max_rel={max_rel:.3e}");
                }

                let hh_ref = g.download_f32(hh_ref_b, 0, pc * rows).unwrap();
                let (rel, cos) = rel_l2_and_cos(&hh_dp, &hh_ref);
                let (max_rel_l2, min_cos) = if oai == 1 { (3.0e-2, 0.9995) } else { (1.5e-2, 0.9999) };
                assert!(rel < max_rel_l2 && cos > min_cos, "gu {cols}x{rows} pc={pc} oai={oai}: rel={rel:.4e} cos={cos:.6}");

                let o_ref = g.download_f32(o_ref_b, 0, pc * dn_rows).unwrap();
                let o_dp = g.download_f32(o_dp_b, 0, pc * dn_rows).unwrap();
                // Exact CPU Q8_0 verification for down across all tokens t in 0..pc.
                for t in 0..pc {
                    let (hq_cpu, hd_cpu) = q8_quant_cpu(&hh_dp[t * dn_cols..(t + 1) * dn_cols]);
                    let mut max_rel = 0.0f32;
                    let max_abs = o_dp[t * dn_rows..(t + 1) * dn_rows].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
                    for r in 0..dn_rows.min(32) {
                        let s = iq3s_dot_q8_cpu(&dw_b, dn_cols, r, &hq_cpu, &hd_cpu);
                        let want = pw[t] * (s + if oai == 1 { eb[2 * dn_cols + r] } else { 0.0 });
                        let rel_e = (o_dp[t * dn_rows + r] - want).abs() / max_abs;
                        max_rel = max_rel.max(rel_e);
                    }
                    assert!(max_rel < 2e-4, "down CPU Q8 exact mismatch {dn_cols}x{dn_rows} pc={pc} t={t} oai={oai}: max_rel={max_rel:.3e}");
                }
                let (rel_d, cos_d) = rel_l2_and_cos(&o_dp, &o_ref);
                assert!(rel_d < 3.0e-2 && cos_d > 0.9995, "down {dn_cols}x{dn_rows} pc={pc} oai={oai}: rel={rel_d:.4e} cos={cos_d:.6}");
            }
        }
    }
    eprintln!("moe_dp4a: all IQ3_S shapes/pc/oai passed FP32 + CPU Q8_0 verification!");
}

fn kind_to_ggml(kind: u32) -> (u32, usize) {
    match kind {
        4 => (16, 66),  // IQ2_XXS
        5 => (17, 74),  // IQ2_XS
        6 => (22, 82),  // IQ2_S
        7 => (18, 98),  // IQ3_XXS
        8 => (21, 110), // IQ3_S
        17 => (29, 56), // IQ1_M
        _ => unreachable!(),
    }
}

fn make_iq_matrix(kind: u32, rows: usize, cols: usize, seed: &mut u32) -> Vec<u8> {
    let (_, bsz) = kind_to_ggml(kind);
    let nb = cols / 256;
    let mut out = vec![0u8; rows * nb * bsz];
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * bsz;
            if kind == 17 {
                // Random valid IQ1_M block: words 0..12 random, words 12..14 encode positive f16 scale.
                for i in 0..48 {
                    out[off + i] = (rnd(seed) & 0xFF) as u8;
                }
                let db = f32_to_f16_bits(0.01 + (rnd(seed) % 200) as f32 * 0.0005);
                let sc0 = rnd(seed) & 0x0FFF;
                let sc1 = rnd(seed) & 0x0FFF;
                let sc2 = rnd(seed) & 0x0FFF;
                let sc3 = rnd(seed) & 0x0FFF;
                let w12 = sc0 | (((db & 0xF) as u32) << 12) | (sc1 << 16) | (((db >> 4) as u32 & 0xF) << 28);
                let w13 = sc2 | ((((db >> 8) & 0xF) as u32) << 12) | (sc3 << 16) | ((((db >> 12) & 0xF) as u32) << 28);
                out[off + 48..off + 52].copy_from_slice(&w12.to_le_bytes());
                out[off + 52..off + 56].copy_from_slice(&w13.to_le_bytes());
            } else {
                let db = f32_to_f16_bits(0.01 + (rnd(seed) % 200) as f32 * 0.0005);
                out[off] = (db & 0xFF) as u8;
                out[off + 1] = (db >> 8) as u8;
                for i in 2..bsz {
                    out[off + i] = (rnd(seed) & 0xFF) as u8;
                }
            }
        }
    }
    out
}

fn iq_dot_q8_cpu(kind: u32, w: &[u8], cols: usize, row: usize, xq: &[u32], xd: &[f32]) -> f32 {
    let (ggml_ty, bsz) = kind_to_ggml(kind);
    let nb = cols / 256;
    let mut dq = vec![0.0f32; cols];
    crate::quant::dequantize(ggml_ty, &w[row * nb * bsz..(row + 1) * nb * bsz], cols, &mut dq).unwrap();
    let mut sum = 0.0f32;
    for sb in 0..cols / 32 {
        let s = xd[sb];
        let mut sub = 0.0f32;
        for w8 in 0..8 {
            let pk = xq[sb * 8 + w8];
            for c in 0..4 {
                let xv = ((pk >> (8 * c)) & 0xFF) as u8 as i8 as f32;
                sub += dq[sb * 32 + w8 * 4 + c] * xv;
            }
        }
        sum += sub * s;
    }
    sum
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn moe_dp4a_all_kinds_match_fp32_and_cpu_q8() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.moe_dp4a {
        eprintln!("GPU lacks moe_dp4a support, skipped");
        return;
    }
    let gt = expert_grid();
    let gbytes: Vec<u8> = gt.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (grid_a, _) = upload(&mut g, &gbytes);

    let mut seed = 1337u32;
    let (cols, rows, dn_cols, dn_rows) = (2048usize, 512usize, 512usize, 2048usize);
    let pc = 4usize;
    let mut x = vec![0.0f32; pc * cols];
    for i in 0..x.len() {
        x[i] = ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.001;
    }
    let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (x_a, _) = upload(&mut g, &xbytes);
    let (mq_a, mq_b) = g.buffer((pc * cols) as u64).unwrap();
    let (md_a, md_b) = g.buffer((pc * (cols / 32) * 4) as u64).unwrap();
    let (ms_a, _) = g.buffer((pc * (cols / 32) * 4) as u64).unwrap();
    let total = pc * cols / 32;
    let pq = Push::new().addr(x_a).addr(mq_a).addr(md_a).addr(ms_a).u32(cols as u32).u32(total as u32).u32(cols as u32);
    g.dispatch("q8rows", &pq, total.div_ceil(32) as u32);
    g.submit_wait().unwrap();
    let mq_cpu: Vec<u32> = g.download_f32(mq_b, 0, pc * cols / 4).unwrap().into_iter().map(|f| f.to_bits()).collect();
    let md_cpu = g.download_f32(md_b, 0, pc * cols / 32).unwrap();

    let pairs: Vec<u32> = (0..pc as u32).collect();
    let (pairs_a, _) = upload(&mut g, &pairs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let pw: Vec<f32> = (0..pc).map(|i| 0.1 + 0.05 * i as f32).collect();
    let (pw_a, _) = upload(&mut g, &pw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (eb_a, _) = g.buffer(16).unwrap();

    let (hh_dp_a, hh_dp_b) = g.buffer((pc * rows * 4) as u64).unwrap();
    let (o_dp_a, o_dp_b) = g.buffer((pc * dn_rows * 4) as u64).unwrap();

    // Test every supported gu quant type: IQ2_XXS(4), IQ2_XS(5), IQ2_S(6), IQ3_XXS(7), IQ3_S(8), IQ1_M(17).
    for kind in [4u32, 5, 6, 7, 8, 17] {
        let gw_b = make_iq_matrix(kind, rows, cols, &mut seed);
        let uw_b = make_iq_matrix(kind, rows, cols, &mut seed);
        let (gw_a, _) = upload(&mut g, &gw_b);
        let (uw_a, _) = upload(&mut g, &uw_b);
        let tab = [gw_a as u32, (gw_a >> 32) as u32, uw_a as u32, (uw_a >> 32) as u32, 0, 0, 0, pc as u32];
        let (tab_a, _) = upload(&mut g, &tab.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

        let pipe = dp4a_pipe("moen_gu", kind, pc);
        let p_dp = Push::new().addr(tab_a).addr(mq_a).addr(md_a).addr(pairs_a).addr(hh_dp_a).addr(grid_a).addr(eb_a).u32(cols as u32).u32(rows as u32).u32(0).u32(0);
        g.dispatch2(pipe, &p_dp, rows.div_ceil(8) as u32, 1);
        g.submit_wait().unwrap();
        let hh_dp = g.download_f32(hh_dp_b, 0, pc * rows).unwrap();

        // Compare against exact CPU Q8_0 dot product and exact CPU FP32 reference.
        let mut max_rel_q8 = 0.0f32;
        let mut ref_fp32 = Vec::with_capacity(64);
        let mut got_fp32 = Vec::with_capacity(64);
        for t in 0..pc {
            let max_abs = hh_dp[t * rows..(t + 1) * rows].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let xq_t = &mq_cpu[t * (cols / 4)..(t + 1) * (cols / 4)];
            let xd_t = &md_cpu[t * (cols / 32)..(t + 1) * (cols / 32)];
            let (_, bsz) = kind_to_ggml(kind);
            let (ggml_ty, _) = kind_to_ggml(kind);
            let nb = cols / 256;
            let mut g_dq = vec![0.0f32; cols];
            let mut u_dq = vec![0.0f32; cols];
            for r in 0..16 {
                let gg = iq_dot_q8_cpu(kind, &gw_b, cols, r, xq_t, xd_t);
                let uu = iq_dot_q8_cpu(kind, &uw_b, cols, r, xq_t, xd_t);
                let want = act_fn(gg, uu, 0, 0.0, 0.0);
                max_rel_q8 = max_rel_q8.max((hh_dp[t * rows + r] - want).abs() / max_abs);
                crate::quant::dequantize(ggml_ty, &gw_b[r * nb * bsz..(r + 1) * nb * bsz], cols, &mut g_dq).unwrap();
                crate::quant::dequantize(ggml_ty, &uw_b[r * nb * bsz..(r + 1) * nb * bsz], cols, &mut u_dq).unwrap();
                let gf: f32 = g_dq.iter().zip(&x[t * cols..(t + 1) * cols]).map(|(a, b)| a * b).sum();
                let uf: f32 = u_dq.iter().zip(&x[t * cols..(t + 1) * cols]).map(|(a, b)| a * b).sum();
                ref_fp32.push(act_fn(gf, uf, 0, 0.0, 0.0));
                got_fp32.push(hh_dp[t * rows + r]);
            }
        }
        let (rel_fp, cos_fp) = rel_l2_and_cos(&got_fp32, &ref_fp32);
        eprintln!("  gu   k={kind:2} ({pipe:18}): max_rel_q8={max_rel_q8:.3e} rel_fp32={rel_fp:.3e} cos_fp32={cos_fp:.6}");
        assert!(max_rel_q8 < 2e-4, "gu k={kind} CPU Q8 mismatch: {max_rel_q8:.3e}");
        assert!(cos_fp > 0.9999, "gu k={kind} FP32 cos too low: {cos_fp:.6}");
    }

    // Test every supported down quant type: IQ2_XXS(4), IQ2_XS(5), IQ2_S(6), IQ3_XXS(7), IQ3_S(8).
    let hh_in: Vec<f32> = (0..pc * dn_cols).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.001).collect();
    let (hh_in_a, _) = upload(&mut g, &hh_in.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    for kind in [4u32, 5, 6, 7, 8] {
        let dw_b = make_iq_matrix(kind, dn_rows, dn_cols, &mut seed);
        let (dw_a, _) = upload(&mut g, &dw_b);
        let tab = [0, 0, 0, 0, dw_a as u32, (dw_a >> 32) as u32, 0, pc as u32];
        let (tab_a, _) = upload(&mut g, &tab.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

        let pipe = dp4a_pipe("moen_down", kind, pc);
        let pd = Push::new().addr(tab_a).addr(hh_in_a).addr(o_dp_a).addr(pw_a).u32(dn_cols as u32).u32(dn_rows as u32).addr(grid_a).u32(kind).addr(eb_a).u32(0).u32(0);
        g.dispatch2(pipe, &pd, dn_rows.div_ceil(16) as u32, 1);
        g.submit_wait().unwrap();
        let o_dp = g.download_f32(o_dp_b, 0, pc * dn_rows).unwrap();

        let mut max_rel_q8 = 0.0f32;
        let mut ref_fp32 = Vec::with_capacity(64);
        let mut got_fp32 = Vec::with_capacity(64);
        let (ggml_ty, bsz) = kind_to_ggml(kind);
        let nb = dn_cols / 256;
        let mut d_dq = vec![0.0f32; dn_cols];
        for t in 0..pc {
            let (hq_cpu, hd_cpu) = q8_quant_cpu(&hh_in[t * dn_cols..(t + 1) * dn_cols]);
            let max_abs = o_dp[t * dn_rows..(t + 1) * dn_rows].iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            for r in 0..16 {
                let s = iq_dot_q8_cpu(kind, &dw_b, dn_cols, r, &hq_cpu, &hd_cpu);
                let want = pw[t] * s;
                max_rel_q8 = max_rel_q8.max((o_dp[t * dn_rows + r] - want).abs() / max_abs);
                crate::quant::dequantize(ggml_ty, &dw_b[r * nb * bsz..(r + 1) * nb * bsz], dn_cols, &mut d_dq).unwrap();
                let sf: f32 = d_dq.iter().zip(&hh_in[t * dn_cols..(t + 1) * dn_cols]).map(|(a, b)| a * b).sum();
                ref_fp32.push(pw[t] * sf);
                got_fp32.push(o_dp[t * dn_rows + r]);
            }
        }
        let (rel_fp, cos_fp) = rel_l2_and_cos(&got_fp32, &ref_fp32);
        eprintln!("  down k={kind:2} ({pipe:18}): max_rel_q8={max_rel_q8:.3e} rel_fp32={rel_fp:.3e} cos_fp32={cos_fp:.6}");
        assert!(max_rel_q8 < 2e-4, "down k={kind} CPU Q8 mismatch: {max_rel_q8:.3e}");
        assert!(cos_fp > 0.9999, "down k={kind} FP32 cos too low: {cos_fp:.6}");
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn fuse_glue_matches_unfused_reference() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let mut seed = 777u32;
    let mk = |n: usize, s: &mut u32| -> Vec<f32> {
        (0..n).map(|_| ((rnd(s) % 2001) as f32 - 1000.0) * 0.002).collect()
    };
    let cmp_q8 = |label: &str, y1: &[f32], y2: &[f32], q1: &[u32], q2: &[u32], d1: &[f32], d2: &[f32], s1: &[f32], s2: &[f32]| {
        let mut max_y = 0.0f32;
        for (a, b) in y1.iter().zip(y2.iter()) {
            max_y = max_y.max((a - b).abs());
        }
        let mut max_d = 0.0f32;
        for (a, b) in d1.iter().zip(d2.iter()) {
            max_d = max_d.max((a - b).abs());
        }
        let mut max_s = 0.0f32;
        for (a, b) in s1.iter().zip(s2.iter()) {
            max_s = max_s.max((a - b).abs());
        }
        let mut qdiff = 0usize;
        for (a, b) in q1.iter().zip(q2.iter()) {
            for c in 0..4 {
                let va = ((*a >> (8 * c)) & 0xFF) as u8 as i8 as i32;
                let vb = ((*b >> (8 * c)) & 0xFF) as u8 as i8 as i32;
                qdiff = qdiff.max((va - vb).unsigned_abs() as usize);
            }
        }
        eprintln!("  {label:20}: max_y={max_y:.3e} max_d={max_d:.3e} max_s={max_s:.3e} max_qdiff={qdiff}");
        assert!(max_y < 1e-5, "{label} y mismatch: {max_y:.3e}");
        assert!(max_d < 1e-5, "{label} d mismatch: {max_d:.3e}");
        assert!(max_s < 1e-4, "{label} s mismatch: {max_s:.3e}");
        assert!(qdiff <= 1, "{label} q mismatch: {qdiff}");
    };

    let n = 4usize;
    let eps = 1e-6f32;

    // 1. rmsnorm_q8 (group=2048, n*s=16 rows)
    let (group, rows) = (2048usize, n * 4);
    let x = mk(rows * group, &mut seed);
    let w = mk(group, &mut seed);
    let (xa, _) = upload(&mut g, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (wa, _) = upload(&mut g, &w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (y1a, y1b) = g.buffer((rows * group * 4) as u64).unwrap();
    let (y2a, y2b) = g.buffer((rows * group * 4) as u64).unwrap();
    let nb = rows * group / 32;
    let (q1a, q1b) = g.buffer((nb * 32) as u64).unwrap();
    let (d1a, d1b) = g.buffer((nb * 4) as u64).unwrap();
    let (s1a, s1b) = g.buffer((nb * 4) as u64).unwrap();
    let (q2a, q2b) = g.buffer((nb * 32) as u64).unwrap();
    let (d2a, d2b) = g.buffer((nb * 4) as u64).unwrap();
    let (s2a, s2b) = g.buffer((nb * 4) as u64).unwrap();
    g.dispatch("rmsnorm", &Push::new().addr(xa).addr(wa).addr(y1a).u32(group as u32).u32(group as u32).f32(eps), rows as u32);
    g.barrier();
    g.dispatch("q8rows", &Push::new().addr(y1a).addr(q1a).addr(d1a).addr(s1a).u32(group as u32).u32(nb as u32).u32(group as u32), nb.div_ceil(32) as u32);
    g.dispatch("rmsnorm_q8", &Push::new().addr(xa).addr(wa).addr(y2a).addr(q2a).addr(d2a).addr(s2a).u32(group as u32).u32(group as u32).f32(eps), rows as u32);
    g.submit_wait().unwrap();
    cmp_q8("rmsnorm_q8",
        &g.download_f32(y1b, 0, rows * group).unwrap(), &g.download_f32(y2b, 0, rows * group).unwrap(),
        &g.download_f32(q1b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        &g.download_f32(q2b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        &g.download_f32(d1b, 0, nb).unwrap(), &g.download_f32(d2b, 0, nb).unwrap(),
        &g.download_f32(s1b, 0, nb).unwrap(), &g.download_f32(s2b, 0, nb).unwrap());

    // 2. ew_q8 (op=0 strided 256/260, and op=3 silu_mul 512/512)
    for (label, op, cols, stride, alpha) in [("ew_q8_silu_256/260", 0u32, 256usize, 260usize, 0.25f32), ("ew_q8_swigl_512", 3u32, 512, 512, 1.0)] {
        let a = mk(n * stride, &mut seed);
        let b = mk(n * stride, &mut seed);
        let (aa, _) = upload(&mut g, &a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let (ba, _) = upload(&mut g, &b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let (y1a, y1b) = g.buffer((n * stride * 4) as u64).unwrap();
        let (y2a, y2b) = g.buffer((n * stride * 4) as u64).unwrap();
        let nb = n * (cols / 32);
        let (q1a, q1b) = g.buffer((nb * 32) as u64).unwrap();
        let (d1a, d1b) = g.buffer((nb * 4) as u64).unwrap();
        let (s1a, s1b) = g.buffer((nb * 4) as u64).unwrap();
        let (q2a, q2b) = g.buffer((nb * 32) as u64).unwrap();
        let (d2a, d2b) = g.buffer((nb * 4) as u64).unwrap();
        let (s2a, s2b) = g.buffer((nb * 4) as u64).unwrap();
        g.dispatch("ew", &Push::new().addr(aa).addr(ba).addr(ba).addr(y1a).u32((n * stride) as u32).u32(op).u32(1).f32(alpha), (n * stride).div_ceil(256) as u32);
        g.barrier();
        g.dispatch("q8rows", &Push::new().addr(y1a).addr(q1a).addr(d1a).addr(s1a).u32(cols as u32).u32(nb as u32).u32(stride as u32), nb.div_ceil(32) as u32);
        g.dispatch("ew_q8", &Push::new().addr(aa).addr(ba).addr(y2a).addr(q2a).addr(d2a).addr(s2a).u32(cols as u32).u32(stride as u32).u32(n as u32).u32(op).f32(alpha), nb.div_ceil(8) as u32);
        g.submit_wait().unwrap();
        cmp_q8(label,
            &g.download_f32(y1b, 0, n * stride).unwrap(), &g.download_f32(y2b, 0, n * stride).unwrap(),
            &g.download_f32(q1b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            &g.download_f32(q2b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            &g.download_f32(d1b, 0, nb).unwrap(), &g.download_f32(d2b, 0, nb).unwrap(),
            &g.download_f32(s1b, 0, nb).unwrap(), &g.download_f32(s2b, 0, nb).unwrap());
    }

    // 3. hc_combine_q8 (h=2048, s=4)
    let (h, sc) = (2048usize, 4usize);
    let u = mk(n * sc * h, &mut seed);
    let nv = mk(n * sc * h, &mut seed);
    let (ua, _) = upload(&mut g, &u.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (na, _) = upload(&mut g, &nv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (y1a, y1b) = g.buffer((n * h * 4) as u64).unwrap();
    let (y2a, y2b) = g.buffer((n * h * 4) as u64).unwrap();
    let nb = n * (h / 32);
    let (q1a, q1b) = g.buffer((nb * 32) as u64).unwrap();
    let (d1a, d1b) = g.buffer((nb * 4) as u64).unwrap();
    let (s1a, s1b) = g.buffer((nb * 4) as u64).unwrap();
    let (q2a, q2b) = g.buffer((nb * 32) as u64).unwrap();
    let (d2a, d2b) = g.buffer((nb * 4) as u64).unwrap();
    let (s2a, s2b) = g.buffer((nb * 4) as u64).unwrap();
    g.dispatch("hc_combine", &Push::new().addr(ua).addr(na).addr(y1a).u32(h as u32).u32(sc as u32).u32(n as u32), (n * h).div_ceil(256) as u32);
    g.barrier();
    g.dispatch("q8rows", &Push::new().addr(y1a).addr(q1a).addr(d1a).addr(s1a).u32(h as u32).u32(nb as u32).u32(h as u32), nb.div_ceil(32) as u32);
    g.dispatch("hc_combine_q8", &Push::new().addr(ua).addr(na).addr(y2a).addr(q2a).addr(d2a).addr(s2a).u32(h as u32).u32(sc as u32).u32(n as u32), nb.div_ceil(4) as u32);
    g.submit_wait().unwrap();
    cmp_q8("hc_combine_q8",
        &g.download_f32(y1b, 0, n * h).unwrap(), &g.download_f32(y2b, 0, n * h).unwrap(),
        &g.download_f32(q1b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        &g.download_f32(q2b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        &g.download_f32(d1b, 0, nb).unwrap(), &g.download_f32(d2b, 0, nb).unwrap(),
        &g.download_f32(s1b, 0, nb).unwrap(), &g.download_f32(s2b, 0, nb).unwrap());

    // 4. gated_norm_q8 (vh=32, d=128 -> cols=4096)
    let (vh, hd) = (32usize, 128usize);
    let cols = vh * hd;
    let o = mk(n * cols, &mut seed);
    let gw = mk(hd, &mut seed);
    let z = mk(n * cols, &mut seed);
    let (oa, _) = upload(&mut g, &o.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (gwa, _) = upload(&mut g, &gw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (za, _) = upload(&mut g, &z.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (y1a, y1b) = g.buffer((n * cols * 4) as u64).unwrap();
    let (y2a, y2b) = g.buffer((n * cols * 4) as u64).unwrap();
    let nb = n * (cols / 32);
    let (q1a, q1b) = g.buffer((nb * 32) as u64).unwrap();
    let (d1a, d1b) = g.buffer((nb * 4) as u64).unwrap();
    let (s1a, s1b) = g.buffer((nb * 4) as u64).unwrap();
    let (q2a, q2b) = g.buffer((nb * 32) as u64).unwrap();
    let (d2a, d2b) = g.buffer((nb * 4) as u64).unwrap();
    let (s2a, s2b) = g.buffer((nb * 4) as u64).unwrap();
    g.dispatch("gated_norm", &Push::new().addr(oa).addr(gwa).addr(za).addr(y1a).u32(hd as u32).f32(eps).u32(vh as u32).u32(cols as u32).u32(cols as u32).u32(1), (n * vh) as u32);
    g.barrier();
    g.dispatch("q8rows", &Push::new().addr(y1a).addr(q1a).addr(d1a).addr(s1a).u32(cols as u32).u32(nb as u32).u32(cols as u32), nb.div_ceil(32) as u32);
    g.dispatch("gated_norm_q8", &Push::new().addr(oa).addr(gwa).addr(za).addr(y2a).addr(q2a).addr(d2a).addr(s2a).u32(hd as u32).f32(eps).u32(vh as u32).u32(cols as u32).u32(cols as u32).u32(1), (n * vh) as u32);
    g.submit_wait().unwrap();
    cmp_q8("gated_norm_q8",
        &g.download_f32(y1b, 0, n * cols).unwrap(), &g.download_f32(y2b, 0, n * cols).unwrap(),
        &g.download_f32(q1b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        &g.download_f32(q2b, 0, nb * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        &g.download_f32(d1b, 0, nb).unwrap(), &g.download_f32(d2b, 0, nb).unwrap(),
        &g.download_f32(s1b, 0, nb).unwrap(), &g.download_f32(s2b, 0, nb).unwrap());
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn attn_dense_part_matches_gqa_g256() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let mut seed = 909u32;
    let mk = |n: usize, s: &mut u32| -> Vec<f32> {
        (0..n).map(|_| ((rnd(s) % 2001) as f32 - 1000.0) * 0.002).collect()
    };
    let (sub, nkv, hd, group, nh) = (4usize, 2usize, 256usize, 8usize, 16usize);
    let (t_len, nkmax, split) = (170usize, 200usize, 64usize);
    let ns = (t_len + sub).div_ceil(split);
    let hw = hd / 4 + hd / 64; // Q8 KV words per (row, kv head)
    let scale = 1.0 / (hd as f32).sqrt();

    let q = mk(sub * nh * hd, &mut seed);
    let gate = mk(sub * nh * hd, &mut seed);
    let (qa, _) = upload(&mut g, &q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (gatea, _) = upload(&mut g, &gate.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let kv_words = sub * nkmax * nkv * hw;
    let mut kg = vec![0u32; kv_words];
    let mut vg = vec![0u32; kv_words];
    for r in 0..sub * nkmax * nkv {
        for w in 0..hd / 4 {
            kg[r * hw + w] = rnd(&mut seed) | (rnd(&mut seed) << 8);
            vg[r * hw + w] = rnd(&mut seed) | (rnd(&mut seed) << 8);
        }
        for w in hd / 4..hw {
            let s0 = f32_to_f16_bits(0.01 + (rnd(&mut seed) % 50) as f32 * 0.001) as u32;
            let s1 = f32_to_f16_bits(0.01 + (rnd(&mut seed) % 50) as f32 * 0.001) as u32;
            kg[r * hw + w] = s0 | (s1 << 16);
            vg[r * hw + w] = s0 | (s1 << 16);
        }
    }
    let (kga, _) = upload(&mut g, &kg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (vga, _) = upload(&mut g, &vg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (o1a, o1b) = g.buffer((sub * nh * hd * 4) as u64).unwrap();
    let (o2a, o2b) = g.buffer((sub * nh * hd * 4) as u64).unwrap();
    let (parta, _) = g.buffer((sub * nh * ns * (hd + 2) * 4) as u64).unwrap();

    let p_ref = Push::new()
        .addr(qa).addr(gatea).addr(kga).addr(vga).addr(o1a).addr(o1a)
        .u32(t_len as u32).u32(nkv as u32).u32(hd as u32).u32(group as u32).u32(512u32)
        .f32(scale).u32(nh as u32).u32(1u32).u32(0u32).u32(0u32).u32(nkmax as u32)
        .addr(kga).u32(0u32);
    g.dispatch("attn_gqa_g256", &p_ref, (sub * nkv) as u32);

    let p_new = Push::new()
        .addr(qa).addr(parta).addr(kga).addr(vga)
        .u32(t_len as u32).u32(nkv as u32).u32(hd as u32).u32(group as u32).u32(nkmax as u32)
        .f32(scale).u32(1u32).u32(split as u32).u32(ns as u32).u32(nh as u32);
    g.dispatch2("attn_dense_part", &p_new, (nkv * ns) as u32, sub as u32);
    g.barrier();
    let toff = nh * hd;
    let poff = nh * ns * (hd + 2);
    let p_comb = Push::new()
        .addr(parta).addr(gatea).addr(o2a).u32(hd as u32).u32(ns as u32)
        .addr(parta).u32(0u32).u32(poff as u32).u32(toff as u32);
    g.dispatch2("attn_comb", &p_comb, nh as u32, sub as u32);
    g.submit_wait().unwrap();

    let o1 = g.download_f32(o1b, 0, sub * nh * hd).unwrap();
    let o2 = g.download_f32(o2b, 0, sub * nh * hd).unwrap();
    let mut max_abs = 0.0f32;
    for (a, b) in o1.iter().zip(o2.iter()) {
        assert!(a.is_finite() && b.is_finite());
        max_abs = max_abs.max((a - b).abs());
    }
    let (rel, cos) = rel_l2_and_cos(&o2, &o1);
    eprintln!("  attn_dense_part     : max_abs={max_abs:.3e} rel={rel:.3e} cos={cos:.6}");
    assert!(max_abs < 1e-5 && cos > 0.999999, "attn_dense_part mismatch: max_abs={max_abs:.3e} cos={cos:.6}");
}

// ---------- Wave 3 GPU Accuracy Tests ----------

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_dtopk16_matches_top_of() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let rows = 4usize;
    for &(dv, parts) in &[(65_536usize, 32u32), (248_320usize, 64u32)] {
        let mut seed = 1337u32 ^ (dv as u32);
        let mut lg = vec![0f32; rows * dv];
        for r in 0..rows {
            for c in 0..dv {
                lg[r * dv + c] = ((rnd(&mut seed) % 20001) as f32 - 10000.0) * 0.001;
            }
            // Inject deliberate ties (exact equal values) and extreme values.
            let tie_val = 12.5f32;
            for &pos in &[3usize, 1024, dv / 2, dv - 7] {
                lg[r * dv + pos] = tie_val;
            }
            if r == 1 {
                lg[r * dv + 17] = 15.0;
                lg[r * dv + dv - 1] = 15.0;
                lg[r * dv + 4096] = 15.0;
            }
            if r == 2 {
                // All negative row.
                for c in 0..dv {
                    lg[r * dv + c] = -10.0 - ((rnd(&mut seed) % 5000) as f32) * 0.001;
                }
                lg[r * dv + 99] = -0.0f32;
                lg[r * dv + 100] = 0.0f32;
            }
        }
        let (xa, _) = upload(&mut g, &lg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let (pa, _) = g.buffer((rows * parts as usize * 16 * 8) as u64).unwrap();
        let (da, db) = g.buffer((rows * 16 * 8) as u64).unwrap();
        g.dispatch2("dtopk16_part", &Push::new().addr(xa).addr(pa).u32(dv as u32).u32(parts), parts, rows as u32);
        g.barrier();
        g.dispatch("dtopk16_merge", &Push::new().addr(pa).addr(da).u32(parts), rows as u32);
        g.submit_wait().unwrap();
        let raw = g.download_f32(db, 0, rows * 16 * 2).unwrap();
        for r in 0..rows {
            let want = crate::model::top_of(&lg[r * dv..(r + 1) * dv], 16);
            for k in 0..16 {
                let got_id = raw[(r * 16 + k) * 2].to_bits();
                let got_val = raw[(r * 16 + k) * 2 + 1];
                let (want_id, want_val) = want[k];
                assert_eq!(
                    (got_id, got_val.to_bits()),
                    (want_id, want_val.to_bits()),
                    "dtopk16 mismatch dv={dv} row={r} k={k}: got=({got_id}, {got_val}) want=({want_id}, {want_val})"
                );
            }
        }
        eprintln!("  dtopk16 dv={dv:6} parts={parts:2} : exact 100% match (incl. ties & -0.0/+0.0)");
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_attn_batch_dp4a_matches_ref() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.attn_dp4a {
        eprintln!("attn_batch_dp4a unavailable, skipped");
        return;
    }
    let mut seed = 4242u32;
    let mk = |n: usize, s: &mut u32| -> Vec<f32> {
        (0..n).map(|_| ((rnd(s) % 2001) as f32 - 1000.0) * 0.002).collect()
    };
    let (sub, nkv, hd, group, nh) = (4usize, 2usize, 256usize, 8usize, 16usize);
    let (nsel, pos0, split) = (64usize, 500usize, 64usize);
    let ns = (nsel * 4 + 4).div_ceil(split);
    let hw = hd / 4 + hd / 64;
    let scale = 1.0 / (hd as f32).sqrt();
    let pool_slots = 128usize;

    let q = mk(sub * nh * hd, &mut seed);
    let gate = mk(sub * nh * hd, &mut seed);
    let (qa, _) = upload(&mut g, &q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (gatea, _) = upload(&mut g, &gate.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let mut remap = vec![0u32; sub * (nsel + 1)];
    for v in &mut remap {
        *v = rnd(&mut seed) % (pool_slots as u32);
    }
    let (remapa, _) = upload(&mut g, &remap.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let kv_words = pool_slots * 4 * nkv * hw;
    let mut kg = vec![0u32; kv_words];
    let mut vg = vec![0u32; kv_words];
    for r in 0..pool_slots * 4 * nkv {
        for w in 0..hd / 4 {
            kg[r * hw + w] = rnd(&mut seed) | (rnd(&mut seed) << 8);
            vg[r * hw + w] = rnd(&mut seed) | (rnd(&mut seed) << 8);
        }
        for w in hd / 4..hw {
            let s0 = f32_to_f16_bits(0.01 + (rnd(&mut seed) % 50) as f32 * 0.001) as u32;
            let s1 = f32_to_f16_bits(0.01 + (rnd(&mut seed) % 50) as f32 * 0.001) as u32;
            kg[r * hw + w] = s0 | (s1 << 16);
            vg[r * hw + w] = s0 | (s1 << 16);
        }
    }
    let (kga, _) = upload(&mut g, &kg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (vga, _) = upload(&mut g, &vg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (part1a, _) = g.buffer((sub * nh * ns * (hd + 2) * 4) as u64).unwrap();
    let (part2a, _) = g.buffer((sub * nh * ns * (hd + 2) * 4) as u64).unwrap();
    let (o1a, o1b) = g.buffer((sub * nh * hd * 4) as u64).unwrap();
    let (o2a, o2b) = g.buffer((sub * nh * hd * 4) as u64).unwrap();
    let toff = nh * hd;
    let poff = nh * ns * (hd + 2);

    let p1 = Push::new()
        .addr(qa).addr(part1a).addr(kga).addr(vga).addr(remapa)
        .u32(pos0 as u32).u32(nkv as u32).u32(hd as u32).u32(group as u32).u32(nsel as u32)
        .f32(scale).u32(1u32).u32(split as u32).u32(ns as u32).u32(nh as u32);
    g.dispatch2("attn_batch_part", &p1, (nkv * ns) as u32, sub as u32);
    let p2 = Push::new()
        .addr(qa).addr(part2a).addr(kga).addr(vga).addr(remapa)
        .u32(pos0 as u32).u32(nkv as u32).u32(hd as u32).u32(group as u32).u32(nsel as u32)
        .f32(scale).u32(1u32).u32(split as u32).u32(ns as u32).u32(nh as u32);
    g.dispatch2("attn_batch_dp4a", &p2, (nkv * ns) as u32, sub as u32);
    g.barrier();
    g.dispatch2("attn_comb", &Push::new().addr(part1a).addr(gatea).addr(o1a).u32(hd as u32).u32(ns as u32).addr(part1a).u32(0u32).u32(poff as u32).u32(toff as u32), nh as u32, sub as u32);
    g.dispatch2("attn_comb", &Push::new().addr(part2a).addr(gatea).addr(o2a).u32(hd as u32).u32(ns as u32).addr(part2a).u32(0u32).u32(poff as u32).u32(toff as u32), nh as u32, sub as u32);
    g.submit_wait().unwrap();

    let o1 = g.download_f32(o1b, 0, sub * nh * hd).unwrap();
    let o2 = g.download_f32(o2b, 0, sub * nh * hd).unwrap();
    let (rel, cos) = rel_l2_and_cos(&o2, &o1);
    eprintln!("  attn_batch_dp4a     : rel={rel:.3e} cos={cos:.6}");
    assert!(cos > 0.9999 && rel < 0.02, "attn_batch_dp4a mismatch: rel={rel:.3e} cos={cos:.6}");
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_kvc_lookup_fast_matches_3phase() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (p_cap, nsel, sub, nblk, lidx, s_cap) = (1024usize, 128usize, 4usize, 2048usize, 1u32, 4104usize);
    let slots = sub * (nsel + 1);
    let mut seed = 7777u32;
    let mut sel = vec![0u32; sub * nsel];
    for t in 0..sub {
        for j in 0..nsel {
            // Mix duplicates and fresh blocks to stress claiming + overflow.
            sel[t * nsel + j] = (rnd(&mut seed) % 600) + if j % 5 == 0 { 0 } else { 100 };
        }
    }
    let blkver = vec![1u32; 4 * nblk];
    let (sela, _) = upload(&mut g, &sel.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (bva, _) = upload(&mut g, &blkver.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

    let mut run_pair = |fast: bool| -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let (metaa, metab) = g.buffer((4 * p_cap * 4) as u64).unwrap();
        let (tasksa, tasksb) = g.buffer((4 * s_cap * 8) as u64).unwrap();
        let (cnta, cntb) = g.buffer(16).unwrap();
        let (remapa, remapb) = g.buffer((slots * 4) as u64).unwrap();
        g.fill_zero(metab, (4 * p_cap * 4) as u64);
        g.barrier();
        let mut all_remap = Vec::new();
        let mut all_cnt = Vec::new();
        let mut all_meta = Vec::new();
        let mut all_tasks = Vec::new();
        for step in 1u32..=3u32 {
            let tlen = 2000u32 + step;
            let pin = step;
            if fast {
                let ip = Push::new()
                    .addr(sela).addr(metaa).addr(bva).addr(tasksa).addr(cnta).addr(remapa)
                    .u32(slots as u32).u32(nsel as u32).u32(tlen).u32(nblk as u32).u32(lidx)
                    .u32(p_cap as u32).u32(s_cap as u32).u32(pin).u32(step).u32(0);
                g.dispatch("kvc_lookup_fast", &ip, 1);
                g.barrier();
            } else {
                g.fill_zero(cntb, 12);
                g.barrier();
                for phase in 0..3u32 {
                    let ip = Push::new()
                        .addr(sela).addr(metaa).addr(bva).addr(tasksa).addr(cnta).addr(remapa)
                        .u32(slots as u32).u32(nsel as u32).u32(tlen).u32(nblk as u32).u32(lidx)
                        .u32(p_cap as u32).u32(s_cap as u32).u32(pin).u32(step).u32(phase);
                    g.dispatch("kvc_lookup", &ip, (slots as u32).div_ceil(256));
                    g.barrier();
                }
            }
            g.submit_wait().unwrap();
            let rm = g.download_f32(remapb, 0, slots).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let cn = g.download_f32(cntb, 0, 3).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let mt = g.download_f32(metab, 0, 4 * p_cap).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let ntask = cn[0] as usize;
            let ts = g.download_f32(tasksb, 0, ntask * 2).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            all_remap.extend(rm);
            all_cnt.extend(cn);
            all_meta.extend(mt);
            all_tasks.extend(ts);
        }
        let mt_last = all_meta[2 * 4 * p_cap..].to_vec();
        (all_remap, all_cnt, mt_last, all_meta, all_tasks)
    };
    let (r_ref, c_ref, _m_ref, _am_ref, _at_ref) = run_pair(false);
    let (r_new, c_new, _m_new, am_new, at_new) = run_pair(true);
    // Verify exact semantic invariants on every step (matching kvc_lookup.comp semantics;
    // note both 3-phase kvc_lookup and 1-WG kvc_lookup_fast allow concurrent phase-1
    // claims of the same gid into distinct ways, which copy the same block validly):
    //  1) partial block slots match ref identically
    //  2) every non-partial remap[idx] points to either a valid cached way (tag==gid+1 && ver==gen && pin==step+1)
    //     or an overflow slot in [P+ZT, P+ZT+ovf)
    //  3) every overflow slot and every freshly-populated way is copied by a task entry (slot, b)
    //  4) steady-state task/overflow counts match ref identically
    let mut task_off = 0usize;
    let mut copied_cached = std::collections::HashSet::new();
    for step in 0..3usize {
        let base = step * slots;
        let m_step = &am_new[step * 4 * p_cap..(step + 1) * 4 * p_cap];
        let ntask = c_new[step * 3] as usize;
        let ovf = c_new[step * 3 + 1];
        let t_step = &at_new[task_off..task_off + ntask * 2];
        task_off += ntask * 2;
        let mut step_tasks = std::collections::HashMap::new();
        for k in 0..ntask {
            let sl = t_step[k * 2];
            let bl = t_step[k * 2 + 1];
            step_tasks.insert(sl, bl);
            if sl < p_cap as u32 {
                copied_cached.insert((sl, bl));
            }
        }
        for idx in 0..slots {
            let tk = idx / (nsel + 1);
            let jj = idx - tk * (nsel + 1);
            let ns = r_new[base + idx];
            if jj == nsel {
                assert_eq!(r_ref[base + idx], ns, "partial slot mismatch at step={step} tk={tk}");
            } else {
                let b = sel[tk * nsel + jj];
                if ns < p_cap as u32 {
                    let gid = lidx * nblk as u32 + b;
                    assert_eq!(m_step[ns as usize], gid + 1, "bad cache tag at step={step} slot={ns}");
                    assert_eq!(m_step[p_cap + ns as usize], 1, "bad cache ver at step={step} slot={ns}");
                    assert_eq!(m_step[3 * p_cap + ns as usize], (step + 1) as u32, "bad cache pin at step={step} slot={ns}");
                    assert!(copied_cached.contains(&(ns, b)), "cached slot {ns} for blk {b} never copied at step={step}");
                } else {
                    assert!(ns >= p_cap as u32 + 8 && ns < p_cap as u32 + 8 + ovf, "bad overflow slot {ns} (ovf={ovf}) at step={step}");
                    assert_eq!(step_tasks.get(&ns), Some(&b), "overflow slot {ns} missing/wrong copy task for blk {b} at step={step}");
                }
            }
        }
    }
    assert_eq!(c_new[6..9], c_ref[6..9], "steady-state cnt mismatch: ref={c_ref:?} new={c_new:?}");
    eprintln!("  kvc_lookup_fast     : exact tag/ver/pin/task/remap invariants all steps (ref={c_ref:?}, new={c_new:?})");
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_route_share1_matches_route1_plus_share1() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (n, ne, nu, h, layer, seq) = (4usize, 256usize, 8usize, 2048usize, 3usize, 11u32);
    let ts = 8 + 8 * nu;
    let zsm_stride = (32 + h + 31) & !31;
    let mut seed = 2027u32;
    let lg: Vec<f32> = (0..n * ne).map(|_| ((rnd(&mut seed) % 4001) as f32 - 2000.0) * 0.003).collect();
    let m: Vec<f32> = (0..n * h).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
    let sg_w: Vec<f32> = (0..h).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
    let bias: Vec<f32> = (0..(layer + 1) * ne).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.0005).collect();
    let mut slot_of = vec![u32::MAX; (layer + 1) * ne];
    for e in 0..ne {
        if rnd(&mut seed) % 3 != 0 {
            slot_of[layer * ne + e] = e as u32;
        }
    }
    let slot_addr: Vec<u32> = (0..ne).flat_map(|e| {
        let a = 0x1000_0000u64 + (e as u64) * 0x10000;
        [a as u32, (a >> 32) as u32]
    }).collect();
    let (lga, _) = upload(&mut g, &lg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (ma, _) = upload(&mut g, &m.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (sga, _) = upload(&mut g, &sg_w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (biasa, _) = upload(&mut g, &bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (sofa, _) = upload(&mut g, &slot_of.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (saa, _) = upload(&mut g, &slot_addr.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

    let (tab1a, tab1b) = g.buffer((n * ts * 4) as u64).unwrap();
    let (zsm1a, zsm1b) = g.buffer((n * zsm_stride * 4) as u64).unwrap();
    let (o1a, o1b) = g.buffer(704 * 4).unwrap();
    let (tab2a, tab2b) = g.buffer((n * ts * 4) as u64).unwrap();
    let (zsm2a, zsm2b) = g.buffer((n * zsm_stride * 4) as u64).unwrap();
    let (o2a, o2b) = g.buffer(704 * 4).unwrap();
    let (inda, indb) = g.buffer(64).unwrap();
    g.fill_zero(zsm1b, (n * zsm_stride * 4) as u64);
    g.fill_zero(zsm2b, (n * zsm_stride * 4) as u64);
    g.fill_zero(o1b, 704 * 4);
    g.fill_zero(o2b, 704 * 4);
    g.barrier();

    let (off_up, off_dn, lam, prot, mode, scale) = (0x1000u32, 0x2000u32, 0.2f32, 0x5555_5555u32, 33u32 | 2u32, 2.5f32);
    // Exact fp16-representable values for bit-identical boundary comparison.
    let (share, cap) = (0.25f32, 0.5f32);
    let share_cap = (crate::quant::f32_to_f16(share) as u32) | ((crate::quant::f32_to_f16(cap) as u32) << 16);
    let (gx_gu, gx_dn) = (16u32, 32u32);

    let p_r1 = Push::new()
        .addr(lga).addr(ma).addr(sofa).addr(saa).addr(tab1a).addr(sga)
        .u32(ne as u32).u32(nu as u32).u32(layer as u32).u32(h as u32)
        .u32(seq).u32(off_up).u32(off_dn).u32(ts as u32).u32(zsm_stride as u32)
        .f32(lam).u32(prot).addr(biasa).u32(mode).f32(scale).f32(share).f32(cap).addr(zsm1a);
    g.dispatch("route1", &p_r1, n as u32);
    g.barrier();
    g.dispatch("share1", &Push::new().addr(tab1a).addr(o1a).u32(n as u32).u32(nu as u32).u32(ts as u32), 1);

    let p_rs = Push::new()
        .addr(lga).addr(ma).addr(sofa).addr(saa).addr(tab2a).addr(sga)
        .addr(biasa).addr(zsm2a).addr(o2a).addr(inda)
        .u32((ne as u32) | ((nu as u32) << 16))
        .u32((layer as u32) | ((h as u32) << 16))
        .u32(seq).u32(off_up).u32(off_dn)
        .u32((ts as u32) | ((zsm_stride as u32) << 16))
        .f32(lam).u32(prot)
        .u32(mode | ((n as u32) << 16))
        .f32(scale).u32(share_cap)
        .u32(gx_gu | (gx_dn << 16));
    g.dispatch("route_share1", &p_rs, 1);
    g.submit_wait().unwrap();

    let t1: Vec<u32> = g.download_f32(tab1b, 0, n * ts).unwrap().into_iter().map(f32::to_bits).collect();
    let t2: Vec<u32> = g.download_f32(tab2b, 0, n * ts).unwrap().into_iter().map(f32::to_bits).collect();
    let z1: Vec<u32> = g.download_f32(zsm1b, 0, n * zsm_stride).unwrap().into_iter().map(f32::to_bits).collect();
    let z2: Vec<u32> = g.download_f32(zsm2b, 0, n * zsm_stride).unwrap().into_iter().map(f32::to_bits).collect();
    let o1: Vec<u32> = g.download_f32(o1b, 0, 704).unwrap().into_iter().map(f32::to_bits).collect();
    let o2: Vec<u32> = g.download_f32(o2b, 0, 704).unwrap().into_iter().map(f32::to_bits).collect();
    let ind: Vec<u32> = g.download_f32(indb, 0, 6).unwrap().into_iter().map(f32::to_bits).collect();

    let mut max_sg = 0.0f32;
    for tk in 0..n {
        let nh1 = t1[tk * ts];
        assert_eq!(nh1, t2[tk * ts], "nh mismatch tok {tk}");
        assert_eq!(t1[tk * ts + 1], t2[tk * ts + 1], "now mismatch tok {tk}");
        let sg1 = f32::from_bits(t1[tk * ts + 2]);
        let sg2 = f32::from_bits(t2[tk * ts + 2]);
        max_sg = max_sg.max((sg1 - sg2).abs());
        assert!((sg1 - sg2).abs() < 1e-4, "sg mismatch tok {tk}: {sg1} vs {sg2}");
        for j in 8..(8 + nh1 as usize * 8) {
            assert_eq!(t1[tk * ts + j], t2[tk * ts + j], "tab mismatch tok {tk} idx {j}");
        }
        assert_eq!(&z1[tk * zsm_stride..(tk + 1) * zsm_stride], &z2[tk * zsm_stride..(tk + 1) * zsm_stride], "zsm mismatch tok {tk}");
    }
    let mut total_uniq = 0u32;
    for item in 0..64 {
        if (o1[item * 8 + 7] & 0xFFFF) != 0 {
            total_uniq += 1;
        }
    }
    assert_eq!(o1, o2, "share1 o[0..704] mismatch");
    assert_eq!(ind, vec![gx_gu, total_uniq, 1, gx_dn, total_uniq, 1], "ind mismatch: {ind:?}");
    eprintln!("  route_share1        : exact tab/zsm/o[0..704]/ind[0..6] match (total={total_uniq}, max_sg={max_sg:.2e})");
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_moen_dp4a_multirow_all_kinds() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.moe_dp4a {
        eprintln!("moe_dp4a unavailable, skipped");
        return;
    }
    let (h, ff, pc) = (2048usize, 512usize, 4usize);
    let gt = expert_grid();
    let (grida, _) = upload(&mut g, &gt.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let mut seed = 8888u32;
    let x: Vec<f32> = (0..pc * h).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
    let (xa, _) = upload(&mut g, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (xqa, _) = g.buffer((pc * h) as u64).unwrap();
    let (xda, _) = g.buffer((pc * (h / 32) * 4) as u64).unwrap();
    let (xsa, _) = g.buffer((pc * (h / 32) * 4) as u64).unwrap();
    g.dispatch("q8rows", &Push::new().addr(xa).addr(xqa).addr(xda).addr(xsa).u32(h as u32).u32((pc * h / 32) as u32).u32(h as u32), (pc * h / 32).div_ceil(32) as u32);
    let pairs: Vec<u32> = (0..pc as u32).collect();
    let pw: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1];
    let (pairsa, _) = upload(&mut g, &pairs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (pwa, _) = upload(&mut g, &pw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (eba, _) = g.buffer(16).unwrap();

    for &k in &[4u32, 5, 6, 7, 8, 17] {
        let gw = make_iq_matrix(k, ff, h, &mut seed);
        let uw = make_iq_matrix(k, ff, h, &mut seed);
        let (gwa, _) = upload(&mut g, &gw);
        let (uwa, _) = upload(&mut g, &uw);
        let tab: [u32; 8] = [gwa as u32, (gwa >> 32) as u32, uwa as u32, (uwa >> 32) as u32, 0, 0, 0, pc as u32];
        let (taba, _) = upload(&mut g, &tab.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let p = Push::new().addr(taba).addr(xqa).addr(xda).addr(pairsa).addr(0).addr(grida).addr(eba).u32(h as u32).u32(ff as u32).u32(0).u32(0);
        let _ = p;
        let run_gu = |g: &mut Gpu, rpw: u32| -> Vec<f32> {
            let (ha, hb) = g.buffer((pc * ff * 4) as u64).unwrap();
            let pipe = crate::gmodel::dp4a_pipe_rows("moen_gu", k, pc, rpw);
            let p = Push::new().addr(taba).addr(xqa).addr(xda).addr(pairsa).addr(ha).addr(grida).addr(eba).u32(h as u32).u32(ff as u32).u32(0).u32(0);
            g.dispatch2(pipe, &p, (ff as u32).div_ceil(rpw), 1);
            g.submit_wait().unwrap();
            g.download_f32(hb, 0, pc * ff).unwrap()
        };
        let y_ref = run_gu(&mut g, 8);
        for &rpw in &[32u32, 64u32] {
            let y_new = run_gu(&mut g, rpw);
            let (rel, cos) = rel_l2_and_cos(&y_new, &y_ref);
            eprintln!("  moen_gu_dp4a k={k:2} r{rpw:2} : rel={rel:.3e} cos={cos:.6}");
            assert!(rel < 2e-4 && cos > 0.9999, "moen_gu_dp4a k={k} r{rpw} mismatch: rel={rel:.3e} cos={cos:.6}");
        }
        if k == 17 {
            continue;
        }
        let dw = make_iq_matrix(k, h, ff, &mut seed);
        let (dwa, _) = upload(&mut g, &dw);
        let dtab: [u32; 8] = [0, 0, 0, 0, dwa as u32, (dwa >> 32) as u32, 0, pc as u32];
        let (dtaba, _) = upload(&mut g, &dtab.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let (hha, _) = upload(&mut g, &y_ref.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let run_dn = |g: &mut Gpu, rpw: u32| -> Vec<f32> {
            let (oa, ob) = g.buffer((pc * h * 4) as u64).unwrap();
            let pipe = crate::gmodel::dp4a_pipe_rows("moen_down", k, pc, rpw);
            let p = Push::new().addr(dtaba).addr(hha).addr(oa).addr(pwa).u32(ff as u32).u32(h as u32).addr(grida).u32(k).addr(eba).u32(0).u32(0);
            g.dispatch2(pipe, &p, (h as u32).div_ceil(rpw), 1);
            g.submit_wait().unwrap();
            g.download_f32(ob, 0, pc * h).unwrap()
        };
        let o_ref = run_dn(&mut g, 16);
        for &rpw in &[64u32, 128u32] {
            let o_new = run_dn(&mut g, rpw);
            let (rel, cos) = rel_l2_and_cos(&o_new, &o_ref);
            eprintln!("  moen_dn_dp4a k={k:2} r{rpw:3}: rel={rel:.3e} cos={cos:.6}");
            assert!(rel < 2e-4 && cos > 0.9999, "moen_down_dp4a k={k} r{rpw} mismatch: rel={rel:.3e} cos={cos:.6}");
        }
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_gdn_step_lazy_and_replay_bit_exact() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (d, kh, vh, n_tok) = (128usize, 4usize, 8usize, 5usize);
    let qkv_stride = 2 * kh * d + vh * d;
    let ba_stride = 2 * vh;
    let o_stride = vh * d;
    let state_len = vh * d * d;
    let mut seed = 5150u32;
    let mk = |n: usize, sc: f32, s: &mut u32| -> Vec<f32> {
        (0..n).map(|_| ((rnd(s) % 2001) as f32 - 1000.0) * sc).collect()
    };
    let s0 = mk(state_len, 0.001, &mut seed);
    let qkv = mk(n_tok * qkv_stride, 0.01, &mut seed);
    let ba = mk(n_tok * ba_stride, 0.005, &mut seed);
    let a_neg: Vec<f32> = (0..vh).map(|i| -0.05 - 0.01 * i as f32).collect();
    let dt = mk(vh, 0.001, &mut seed);

    let (qkva, _) = upload(&mut g, &qkv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (baa, _) = upload(&mut g, &ba.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (ana, _) = upload(&mut g, &a_neg.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (dta, _) = upload(&mut g, &dt.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

    // Reference: gdn_step with checkpoints for t = 0..n_tok-2.
    let (sr_a, sr_b) = upload(&mut g, &s0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (ck_a, ck_b) = g.buffer(((n_tok - 1) * state_len * 4) as u64).unwrap();
    let (or_a, or_b) = g.buffer((n_tok * o_stride * 4) as u64).unwrap();
    let p_ref = Push::new()
        .addr(sr_a).addr(qkva).addr(baa).addr(ana).addr(dta).addr(or_a)
        .u32(d as u32).u32(kh as u32).u32(vh as u32).u32(n_tok as u32)
        .u32(qkv_stride as u32).u32(ba_stride as u32).u32(o_stride as u32)
        .addr(ck_a).u32(0u32).u32((n_tok - 1) as u32).u32(state_len as u32);
    g.dispatch("gdn_step", &p_ref, (vh * d / 32) as u32);

    // Lazy: reads s0 (preserved), writes final state to sb, saves qkv/ba for n_tok - 1 steps.
    let (sl_in_a, sl_in_b) = upload(&mut g, &s0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (sl_out_a, sl_out_b) = g.buffer((state_len * 4) as u64).unwrap();
    let (ol_a, ol_b) = g.buffer((n_tok * o_stride * 4) as u64).unwrap();
    let (sq_a, _) = g.buffer(((n_tok - 1) * qkv_stride * 4) as u64).unwrap();
    let (sb_a, _) = g.buffer(((n_tok - 1) * ba_stride * 4) as u64).unwrap();
    let p_lazy = Push::new()
        .addr(sl_in_a).addr(sl_out_a).addr(qkva).addr(baa).addr(ana).addr(dta).addr(ol_a).addr(sq_a).addr(sb_a)
        .u32(d as u32).u32(kh as u32).u32(vh as u32).u32(n_tok as u32)
        .u32(qkv_stride as u32).u32(ba_stride as u32).u32(o_stride as u32).u32((n_tok - 1) as u32);
    g.dispatch("gdn_step_lazy", &p_lazy, (vh * d / 32) as u32);
    g.submit_wait().unwrap();

    let o_ref = g.download_f32(or_b, 0, n_tok * o_stride).unwrap();
    let o_lazy = g.download_f32(ol_b, 0, n_tok * o_stride).unwrap();
    assert_eq!(o_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), o_lazy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "gdn_step_lazy output not bit-exact!");

    let s_in_after = g.download_f32(sl_in_b, 0, state_len).unwrap();
    assert_eq!(s0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), s_in_after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "gdn_step_lazy clobbered state_in!");

    let s_ref_final = g.download_f32(sr_b, 0, state_len).unwrap();
    let s_lazy_final = g.download_f32(sl_out_b, 0, state_len).unwrap();
    assert_eq!(s_ref_final.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), s_lazy_final.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "gdn_step_lazy final state not bit-exact!");

    let (rep_a, rep_b) = g.buffer((state_len * 4) as u64).unwrap();
    for acc in 0..(n_tok - 1) {
        let p_rep = Push::new()
            .addr(sl_in_a).addr(rep_a).addr(sq_a).addr(sb_a).addr(ana).addr(dta)
            .u32(d as u32).u32(kh as u32).u32(vh as u32).u32((acc + 1) as u32)
            .u32(qkv_stride as u32).u32(ba_stride as u32);
        g.dispatch("gdn_replay", &p_rep, (vh * d / 32) as u32);
        g.submit_wait().unwrap();
        let ck_ref = g.download_f32(ck_b, (acc * state_len * 4) as u64, state_len).unwrap();
        let ck_rep = g.download_f32(rep_b, 0, state_len).unwrap();
        let mut max_abs = 0.0f32;
        for (a, b) in ck_ref.iter().zip(ck_rep.iter()) {
            max_abs = max_abs.max((a - b).abs());
            assert_eq!(a.to_bits(), b.to_bits(), "gdn_replay acc={acc} not bit-exact: {a} vs {b}");
        }
        assert_eq!(max_abs, 0.0);
    }
    eprintln!("  gdn_lazy + replay   : bit-exact max_abs=0.0 for o, full accept, and acc=0..{}", n_tok - 2);
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_kqv_iq4xs_and_q4kg_match_ref() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.dot8 {
        eprintln!("dot8 unavailable, skipped");
        return;
    }
    let mut seed = 31415u32;
    let (rows, cols, n) = (32usize, 2048usize, 4usize);
    let nb = cols / 32;
    let x: Vec<f32> = (0..n * cols).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
    let (xa, _) = upload(&mut g, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (xqa, _) = g.buffer((n * cols) as u64).unwrap();
    let (xda, _) = g.buffer((n * nb * 4) as u64).unwrap();
    let (xsa, _) = g.buffer((n * nb * 4) as u64).unwrap();
    g.dispatch("q8rows", &Push::new().addr(xa).addr(xqa).addr(xda).addr(xsa).u32(cols as u32).u32((n * nb) as u32).u32(cols as u32), (n * nb).div_ceil(32) as u32);
    g.barrier();

    // 1. kqv_iq4xs across lpr = 64, 128, 256 (subgroupShuffle register LUT).
    let nsup = cols / 256;
    let mut iq_bytes = vec![0u8; rows * nsup * 136];
    for r in 0..rows {
        for b in 0..nsup {
            let off = (r * nsup + b) * 136;
            let db = f32_to_f16_bits(0.01 + (rnd(&mut seed) % 50) as f32 * 0.001);
            iq_bytes[off..off + 2].copy_from_slice(&db.to_le_bytes());
            let sh = rnd(&mut seed) & 0xFFFF;
            iq_bytes[off + 2..off + 4].copy_from_slice(&(sh as u16).to_le_bytes());
            for j in 0..4 {
                iq_bytes[off + 4 + j] = (rnd(&mut seed) & 0xFF) as u8;
            }
            for j in 0..128 {
                iq_bytes[off + 8 + j] = (rnd(&mut seed) & 0xFF) as u8;
            }
        }
    }
    let mut w_fp32 = vec![0f32; rows * cols];
    crate::quant::dequantize(23, &iq_bytes, rows * cols, &mut w_fp32).unwrap();
    let mut ref_iq = vec![0f32; n * rows];
    for t in 0..n {
        for r in 0..rows {
            let mut s = 0.0f32;
            for c in 0..cols {
                s += w_fp32[r * cols + c] * x[t * cols + c];
            }
            ref_iq[t * rows + r] = s;
        }
    }
    let (wa, _) = upload(&mut g, &iq_bytes);
    for &(lpr, name) in &[(64u32, "kqv_iq4xs_l64_n4"), (128u32, "kqv_iq4xs_l128_n4"), (256u32, "kqv_iq4xs_l256_n4")] {
        let Some(&(_, spv)) = gpu::KQV.iter().find(|&&(p, _)| p == name) else {
            continue;
        };
        let _ = g.add_pipeline(name, spv);
        let (ya, yb) = g.buffer((n * rows * 4) as u64).unwrap();
        let p = Push::new().addr(wa).addr(xqa).addr(xda).addr(xsa).addr(ya)
            .u32(cols as u32).u32(rows as u32).u32(n as u32).u32(rows as u32).u32(0u32).u32(0u32).f32(1.0);
        g.dispatch(name, &p, (rows as u32).div_ceil(256 / lpr));
        g.submit_wait().unwrap();
        let got = g.download_f32(yb, 0, n * rows).unwrap();
        let (rel, cos) = rel_l2_and_cos(&got, &ref_iq);
        eprintln!("  {name:19}: rel={rel:.3e} cos={cos:.6}");
        assert!(cos > 0.9999 && rel < 0.02, "{name} mismatch: rel={rel:.3e} cos={cos:.6}");
    }

    // 2. q4kg with LPR=32 (CL=32 subgroupAdd path) and LPR=64.
    let mut q4_bytes = vec![0u8; rows * nsup * 144];
    for r in 0..rows {
        for b in 0..nsup {
            let off = (r * nsup + b) * 144;
            let d = f32_to_f16_bits(0.01 + (rnd(&mut seed) % 50) as f32 * 0.001);
            let dm = f32_to_f16_bits(0.01 + (rnd(&mut seed) % 50) as f32 * 0.001);
            q4_bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
            q4_bytes[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
            for j in 4..144 {
                q4_bytes[off + j] = (rnd(&mut seed) & 0xFF) as u8;
            }
        }
    }
    let mut w4_fp32 = vec![0f32; rows * cols];
    crate::quant::dequantize(12, &q4_bytes, rows * cols, &mut w4_fp32).unwrap();
    let mut ref_q4 = vec![0f32; n * rows];
    for t in 0..n {
        for r in 0..rows {
            let mut s = 0.0f32;
            for c in 0..cols {
                s += w4_fp32[r * cols + c] * x[t * cols + c];
            }
            ref_q4[t * rows + r] = s;
        }
    }
    let (w4a, _) = upload(&mut g, &q4_bytes);
    for &(lpr, name) in &[(32u32, "q4kg_l32_n4"), (64u32, "q4kg_l64_n4")] {
        let (ya, yb) = g.buffer((n * rows * 4) as u64).unwrap();
        let p = Push::new().addr(w4a).addr(0u64).addr(xqa).addr(xda).addr(xsa).addr(ya)
            .u32(cols as u32).u32(rows as u32).u32(n as u32).u32(rows as u32);
        g.dispatch(name, &p, (rows as u32).div_ceil(256 / lpr));
        g.submit_wait().unwrap();
        let got = g.download_f32(yb, 0, n * rows).unwrap();
        let (rel, cos) = rel_l2_and_cos(&got, &ref_q4);
        eprintln!("  {name:19}: rel={rel:.3e} cos={cos:.6}");
        assert!(cos > 0.9999 && rel < 0.02, "{name} mismatch: rel={rel:.3e} cos={cos:.6}");
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w3_ring_f16_drope_and_dattn_match_f32() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let (nh, nkv, hd, window, ring, n_ctx, n_q) = (16usize, 2usize, 128usize, 256usize, 4096usize, 180usize, 4usize);
    let mask = (ring - 1) as u32;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut seed = 6060u32;
    let mk = |n: usize, s: &mut u32| -> Vec<f32> {
        (0..n).map(|_| ((rnd(s) % 2001) as f32 - 1000.0) * 0.002).collect()
    };
    let k_src = mk(n_ctx * nkv * hd, &mut seed);
    let v_src = mk(n_ctx * nkv * hd, &mut seed);
    let q_src = mk(n_q * nh * hd, &mut seed);
    let mut rope = vec![0f32; n_ctx * hd];
    for t in 0..n_ctx {
        for i in 0..hd / 2 {
            let freq = (1e7f64).powf(-2.0 * i as f64 / hd as f64);
            let (sn, cs) = (t as f64 * freq).sin_cos();
            rope[t * hd + i] = cs as f32;
            rope[t * hd + hd / 2 + i] = sn as f32;
        }
    }
    let (ka, _) = upload(&mut g, &k_src.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (va, _) = upload(&mut g, &v_src.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (qa, _) = upload(&mut g, &q_src.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (ra, _) = upload(&mut g, &rope.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

    let (rk32, _) = g.buffer((ring * nkv * hd * 4) as u64).unwrap();
    let (rv32, _) = g.buffer((ring * nkv * hd * 4) as u64).unwrap();
    let (rk16, _) = g.buffer((ring * nkv * hd * 2) as u64).unwrap();
    let (rv16, _) = g.buffer((ring * nkv * hd * 2) as u64).unwrap();

    let pr32 = Push::new().addr(ka).addr(va).addr(rk32).addr(rv32).addr(ra)
        .u32(nkv as u32).u32(hd as u32).u32(0u32).u32(mask).u32(1u32).u32((nkv * hd) as u32).u32((nkv * hd) as u32);
    let pr16 = Push::new().addr(ka).addr(va).addr(rk16).addr(rv16).addr(ra)
        .u32(nkv as u32).u32(hd as u32).u32(0u32).u32(mask).u32(1u32).u32((nkv * hd) as u32).u32((nkv * hd) as u32);
    g.dispatch("drope", &pr32, (n_ctx * nkv) as u32);
    g.dispatch("drope_f16", &pr16, (n_ctx * nkv) as u32);
    g.barrier();

    let pos0 = n_ctx - n_q;
    let ns = (pos0 + n_q).min(window).div_ceil(64);
    let (part32, _) = g.buffer((n_q * nh * ns * (hd + 2) * 4) as u64).unwrap();
    let (part16, _) = g.buffer((n_q * nh * ns * (hd + 2) * 4) as u64).unwrap();
    let (o32a, o32b) = g.buffer((n_q * nh * hd * 4) as u64).unwrap();
    let (o16a, o16b) = g.buffer((n_q * nh * hd * 4) as u64).unwrap();
    let (od32a, od32b) = g.buffer((n_q * nh * hd * 4) as u64).unwrap();
    let (od16a, od16b) = g.buffer((n_q * nh * hd * 4) as u64).unwrap();

    // Split attention: dattn_part vs dattn_part_f16
    g.dispatch2("dattn_part", &Push::new().addr(qa).addr(rk32).addr(rv32).addr(part32).u32(pos0 as u32).u32(nh as u32).u32(nkv as u32).u32((nh / nkv) as u32).u32(window as u32).u32(mask).f32(scale).u32(ns as u32), (n_q * nkv) as u32, ns as u32);
    g.dispatch2("dattn_part_f16", &Push::new().addr(qa).addr(rk16).addr(rv16).addr(part16).u32(pos0 as u32).u32(nh as u32).u32(nkv as u32).u32((nh / nkv) as u32).u32(window as u32).u32(mask).f32(scale).u32(ns as u32), (n_q * nkv) as u32, ns as u32);
    // Non-split attention: dattn vs dattn_f16
    g.dispatch("dattn", &Push::new().addr(qa).addr(rk32).addr(rv32).addr(od32a).u32(pos0 as u32).u32(nh as u32).u32(nkv as u32).u32(hd as u32).u32(window as u32).u32(mask).f32(scale), (n_q * nkv) as u32);
    g.dispatch("dattn_f16", &Push::new().addr(qa).addr(rk16).addr(rv16).addr(od16a).u32(pos0 as u32).u32(nh as u32).u32(nkv as u32).u32(hd as u32).u32(window as u32).u32(mask).f32(scale), (n_q * nkv) as u32);
    g.barrier();
    g.dispatch("attn_join", &Push::new().addr(part32).addr(part32).addr(o32a).u32(hd as u32).u32(ns as u32).u32(0u32), (n_q * nh) as u32);
    g.dispatch("attn_join", &Push::new().addr(part16).addr(part16).addr(o16a).u32(hd as u32).u32(ns as u32).u32(0u32), (n_q * nh) as u32);
    g.submit_wait().unwrap();

    let (o32, o16) = (g.download_f32(o32b, 0, n_q * nh * hd).unwrap(), g.download_f32(o16b, 0, n_q * nh * hd).unwrap());
    let (od32, od16) = (g.download_f32(od32b, 0, n_q * nh * hd).unwrap(), g.download_f32(od16b, 0, n_q * nh * hd).unwrap());
    let (rel_p, cos_p) = rel_l2_and_cos(&o16, &o32);
    let (rel_d, cos_d) = rel_l2_and_cos(&od16, &od32);
    eprintln!("  dattn_part_f16      : rel={rel_p:.3e} cos={cos_p:.6}");
    eprintln!("  dattn_f16           : rel={rel_d:.3e} cos={cos_d:.6}");
    assert!(cos_p > 0.9999 && rel_p < 1e-2, "dattn_part_f16 mismatch: rel={rel_p:.3e} cos={cos_p:.6}");
    assert!(cos_d > 0.9999 && rel_d < 1e-2, "dattn_f16 mismatch: rel={rel_d:.3e} cos={cos_d:.6}");
}

fn make_mv_q8_weight(g: &mut Gpu, rows: usize, cols: usize, seed: &mut u32) -> (gpu::GpuWeight, Vec<u8>, Vec<f32>) {
    let nb = cols / 32;
    let mut qs = vec![0u8; rows * cols];
    let mut sc = vec![0.0f32; rows * nb];
    for r in 0..rows {
        for b in 0..nb {
            let s = 0.002 + (rnd(seed) % 200) as f32 * 0.0001;
            sc[r * nb + b] = s;
            for i in 0..32 {
                let q = ((rnd(seed) % 255) as i32 - 127) as i8;
                qs[r * cols + b * 32 + i] = q as u8;
            }
        }
    }
    let (qa, _) = upload(g, &qs);
    let scb: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (sa, _) = upload(g, &scb);
    (gpu::GpuWeight { kind: "mv_q8", qs: qa, sc: sa, rows, cols }, qs, sc)
}

fn q8_max_diff(a: &[u32], b: &[u32]) -> i32 {
    let mut mx = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        for k in 0..4 {
            let vx = ((x >> (8 * k)) & 0xFF) as u8 as i8 as i32;
            let vy = ((y >> (8 * k)) & 0xFF) as u8 as i8 as i32;
            mx = mx.max((vx - vy).abs());
        }
    }
    mx
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w4_hc_up_combine_q8_matches_ref() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.dot8 || !g.w4_fuse || g.mvi_q == 0 {
        eprintln!("GPU lacks w4_fuse support, skipped");
        return;
    }
    let mut seed = 7001u32;
    let sc = 4usize;
    for (cols, h) in [(256usize, 2048usize), (128usize, 256usize)] {
        let rows = sc * h;
        let (w, _, _) = make_mv_q8_weight(&mut g, rows, cols, &mut seed);
        for &n in &[1usize, 4, 5, 8] {
            let x: Vec<f32> = (0..n * cols).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
            let norm_in: Vec<f32> = (0..n * sc * h).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
            let (xa, _) = upload(&mut g, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let (na, _) = upload(&mut g, &norm_in.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

            let (ua, _) = g.buffer((n * rows * 4) as u64).unwrap();
            let (yr_a, yr_b) = g.buffer((n * h * 4) as u64).unwrap();
            let (qr_a, qr_b) = g.buffer((n * (h / 32) * 8 * 4) as u64).unwrap();
            let (dr_a, dr_b) = g.buffer((n * (h / 32) * 4) as u64).unwrap();
            let (sr_a, sr_b) = g.buffer((n * (h / 32) * 4) as u64).unwrap();

            let (yf_a, yf_b) = g.buffer((n * h * 4) as u64).unwrap();
            let (qf_a, qf_b) = g.buffer((n * (h / 32) * 8 * 4) as u64).unwrap();
            let (df_a, df_b) = g.buffer((n * (h / 32) * 4) as u64).unwrap();
            let (sf_a, sf_b) = g.buffer((n * (h / 32) * 4) as u64).unwrap();

            // Reference: mm (mm_int8 when available, else FP32 mv_q8) + hc_combine_q8
            let (xq, xd) = g.mvi_quant(xa, cols, cols, n);
            let used_mvi = gpu::mm_int8(&mut g, &w, xa, ua, n, cols);
            if !used_mvi {
                gpu::mm(&mut g, &w, xa, ua, n, cols);
            }
            g.barrier();
            let pr = Push::new().addr(ua).addr(na).addr(yr_a).addr(qr_a).addr(dr_a).addr(sr_a)
                .u32(h as u32).u32(sc as u32).u32(n as u32);
            g.dispatch("hc_combine_q8", &pr, (n * (h / 32)).div_ceil(4) as u32);
            g.barrier();

            // Fused: hc_up_combine_q8
            let pf = Push::new().addr(w.qs).addr(w.sc).addr(xq).addr(xd).addr(na).addr(yf_a).addr(qf_a).addr(df_a).addr(sf_a)
                .u32(cols as u32).u32(h as u32).u32(sc as u32).u32(n as u32);
            g.dispatch("hc_up_combine_q8", &pf, (h / 32) as u32);
            g.submit_wait().unwrap();

            let yr = g.download_f32(yr_b, 0, n * h).unwrap();
            let yf = g.download_f32(yf_b, 0, n * h).unwrap();
            let (rel, cos) = rel_l2_and_cos(&yf, &yr);
            let max_y = yr.iter().zip(yf.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let qr = g.download_f32(qr_b, 0, n * (h / 32) * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let qf = g.download_f32(qf_b, 0, n * (h / 32) * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let qdiff = q8_max_diff(&qr, &qf);
            let dr = g.download_f32(dr_b, 0, n * (h / 32)).unwrap();
            let df = g.download_f32(df_b, 0, n * (h / 32)).unwrap();
            let sr = g.download_f32(sr_b, 0, n * (h / 32)).unwrap();
            let sf = g.download_f32(sf_b, 0, n * (h / 32)).unwrap();
            let max_d = dr.iter().zip(df.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let max_s = sr.iter().zip(sf.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let ref_max_y = yr.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            let ref_max_d = dr.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            let ref_max_s = sr.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            eprintln!("  hc_up_combine_q8 {rows}x{cols} n={n}: max_y={max_y:.3e} rel={rel:.3e} cos={cos:.7} qdiff={qdiff} max_d={max_d:.3e} max_s={max_s:.3e}");
            if used_mvi {
                assert!(rel < 1e-4 && max_y / ref_max_y < 1e-4 && cos > 0.99999 && qdiff <= 1 && max_d / ref_max_d < 1e-4 && max_s / ref_max_s < 1e-4);
            } else {
                // FP32 activation reference vs Q8_0 DP4A fused kernel
                assert!(rel < 1e-2 && cos > 0.9999 && qdiff <= 3);
            }
        }
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w4_hc_down_ew_q8_matches_ref() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.dot8 || !g.w4_fuse || g.mvi_q == 0 {
        eprintln!("GPU lacks w4_fuse support, skipped");
        return;
    }
    let mut seed = 7002u32;
    let (cols, rows, qcols, alpha) = (8192usize, 260usize, 256usize, 0.25f32);
    let (w, _, _) = make_mv_q8_weight(&mut g, rows, cols, &mut seed);
    for &n in &[1usize, 4, 5, 8] {
        let x: Vec<f32> = (0..n * cols).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
        let (xa, _) = upload(&mut g, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

        let (ar_a, ar_b) = g.buffer((n * rows * 4) as u64).unwrap();
        let (yr_a, yr_b) = g.buffer((n * rows * 4) as u64).unwrap();
        let (qr_a, qr_b) = g.buffer((n * (qcols / 32) * 8 * 4) as u64).unwrap();
        let (dr_a, dr_b) = g.buffer((n * (qcols / 32) * 4) as u64).unwrap();
        let (sr_a, sr_b) = g.buffer((n * (qcols / 32) * 4) as u64).unwrap();

        let (af_a, af_b) = g.buffer((n * rows * 4) as u64).unwrap();
        let (yf_a, yf_b) = g.buffer((n * rows * 4) as u64).unwrap();
        let (qf_a, qf_b) = g.buffer((n * (qcols / 32) * 8 * 4) as u64).unwrap();
        let (df_a, df_b) = g.buffer((n * (qcols / 32) * 4) as u64).unwrap();
        let (sf_a, sf_b) = g.buffer((n * (qcols / 32) * 4) as u64).unwrap();

        let (xq, xd) = g.mvi_quant(xa, cols, cols, n);
        assert!(gpu::mm_int8(&mut g, &w, xa, ar_a, n, cols));
        g.barrier();
        let pr = Push::new().addr(ar_a).addr(ar_a).addr(yr_a).addr(qr_a).addr(dr_a).addr(sr_a)
            .u32(qcols as u32).u32(rows as u32).u32(n as u32).u32(0u32).f32(alpha);
        g.dispatch("ew_q8", &pr, (n * (qcols / 32)).div_ceil(8) as u32);
        g.barrier();

        let pf = Push::new().addr(w.qs).addr(w.sc).addr(xq).addr(xd).addr(af_a).addr(yf_a).addr(qf_a).addr(df_a).addr(sf_a)
            .u32(cols as u32).u32(rows as u32).u32(qcols as u32).u32(n as u32).f32(alpha);
        g.dispatch("hc_down_ew_q8", &pf, rows.div_ceil(32) as u32);
        g.submit_wait().unwrap();

        let ar = g.download_f32(ar_b, 0, n * rows).unwrap();
        let af = g.download_f32(af_b, 0, n * rows).unwrap();
        let yr = g.download_f32(yr_b, 0, n * rows).unwrap();
        let yf = g.download_f32(yf_b, 0, n * rows).unwrap();
        let max_a = ar.iter().zip(af.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let (_, cos_a) = rel_l2_and_cos(&af, &ar);
        let mut max_y = 0.0f32;
        for t in 0..n {
            for r in 0..rows {
                let idx = t * rows + r;
                let expect = if r < qcols {
                    yr[idx]
                } else {
                    let av = af[idx] * alpha;
                    av / (1.0 + (-av).exp())
                };
                max_y = max_y.max((yf[idx] - expect).abs());
            }
        }
        let qr = g.download_f32(qr_b, 0, n * (qcols / 32) * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let qf = g.download_f32(qf_b, 0, n * (qcols / 32) * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let qdiff = q8_max_diff(&qr, &qf);
        let dr = g.download_f32(dr_b, 0, n * (qcols / 32)).unwrap();
        let df = g.download_f32(df_b, 0, n * (qcols / 32)).unwrap();
        let sr = g.download_f32(sr_b, 0, n * (qcols / 32)).unwrap();
        let sf = g.download_f32(sf_b, 0, n * (qcols / 32)).unwrap();
        let max_d = dr.iter().zip(df.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let max_s = sr.iter().zip(sf.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("  hc_down_ew_q8 {rows}x{cols} n={n}: max_a={max_a:.3e} cos_a={cos_a:.7} max_y={max_y:.3e} qdiff={qdiff} max_d={max_d:.3e} max_s={max_s:.3e}");
        assert!(max_a < 1e-4 && cos_a > 0.99999 && max_y < 1e-4 && qdiff <= 1 && max_d < 1e-5 && max_s < 1e-4);
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w4_shexp_gu_ew_q8_matches_ref() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    if !g.dot8 || !g.w4_fuse || g.mvi_q == 0 {
        eprintln!("GPU lacks w4_fuse support, skipped");
        return;
    }
    let mut seed = 7003u32;
    let (cols, rows) = (2048usize, 512usize);
    let (wg, _, _) = make_mv_q8_weight(&mut g, rows, cols, &mut seed);
    let (wu, _, _) = make_mv_q8_weight(&mut g, rows, cols, &mut seed);
    for &n in &[1usize, 4, 5, 8] {
        let x: Vec<f32> = (0..n * cols).map(|_| ((rnd(&mut seed) % 2001) as f32 - 1000.0) * 0.002).collect();
        let (xa, _) = upload(&mut g, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());

        let (ga, _) = g.buffer((n * rows * 4) as u64).unwrap();
        let (ua, _) = g.buffer((n * rows * 4) as u64).unwrap();
        let (yr_a, yr_b) = g.buffer((n * rows * 4) as u64).unwrap();
        let (qr_a, qr_b) = g.buffer((n * (rows / 32) * 8 * 4) as u64).unwrap();
        let (dr_a, dr_b) = g.buffer((n * (rows / 32) * 4) as u64).unwrap();
        let (sr_a, sr_b) = g.buffer((n * (rows / 32) * 4) as u64).unwrap();

        let (yf_a, yf_b) = g.buffer((n * rows * 4) as u64).unwrap();
        let (qf_a, qf_b) = g.buffer((n * (rows / 32) * 8 * 4) as u64).unwrap();
        let (df_a, df_b) = g.buffer((n * (rows / 32) * 4) as u64).unwrap();
        let (sf_a, sf_b) = g.buffer((n * (rows / 32) * 4) as u64).unwrap();

        let (xq, xd) = g.mvi_quant(xa, cols, cols, n);
        assert!(gpu::mm_int8(&mut g, &wg, xa, ga, n, cols));
        assert!(gpu::mm_int8(&mut g, &wu, xa, ua, n, cols));
        g.barrier();
        let pr = Push::new().addr(ga).addr(ua).addr(yr_a).addr(qr_a).addr(dr_a).addr(sr_a)
            .u32(rows as u32).u32(rows as u32).u32(n as u32).u32(3u32).f32(1.0);
        g.dispatch("ew_q8", &pr, (n * (rows / 32)).div_ceil(8) as u32);
        g.barrier();

        let pf = Push::new().addr(wg.qs).addr(wg.sc).addr(wu.qs).addr(wu.sc).addr(xq).addr(xd).addr(yf_a).addr(qf_a).addr(df_a).addr(sf_a)
            .u32(cols as u32).u32(rows as u32).u32(n as u32);
        g.dispatch("shexp_gu_ew_q8", &pf, (rows / 32) as u32);
        g.submit_wait().unwrap();

        let yr = g.download_f32(yr_b, 0, n * rows).unwrap();
        let yf = g.download_f32(yf_b, 0, n * rows).unwrap();
        let (rel, cos) = rel_l2_and_cos(&yf, &yr);
        let max_y = yr.iter().zip(yf.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let qr = g.download_f32(qr_b, 0, n * (rows / 32) * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let qf = g.download_f32(qf_b, 0, n * (rows / 32) * 8).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let qdiff = q8_max_diff(&qr, &qf);
        let dr = g.download_f32(dr_b, 0, n * (rows / 32)).unwrap();
        let df = g.download_f32(df_b, 0, n * (rows / 32)).unwrap();
        let sr = g.download_f32(sr_b, 0, n * (rows / 32)).unwrap();
        let sf = g.download_f32(sf_b, 0, n * (rows / 32)).unwrap();
        let max_d = dr.iter().zip(df.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let max_s = sr.iter().zip(sf.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        let ref_max_y = yr.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let ref_max_d = dr.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let ref_max_s = sr.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        eprintln!("  shexp_gu_ew_q8 {rows}x{cols} n={n}: max_y={max_y:.3e} (rel_max={:.3e}) rel={rel:.3e} cos={cos:.7} qdiff={qdiff} max_d={max_d:.3e} max_s={max_s:.3e}", max_y / ref_max_y);
        assert!(rel < 1e-5 && max_y / ref_max_y < 1e-5 && cos > 0.99999 && qdiff <= 1 && max_d / ref_max_d < 1e-5 && max_s / ref_max_s < 1e-5);
    }
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/apsis-gpu.lock"]
fn w4_kvc_copy_fast_matches_new() {
    let Ok(mut g) = Gpu::new(gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    let mut seed = 7004u32;
    let (pt, n_pages, max_slots) = (64usize, 4usize, 80usize);
    for (n_kv, hw) in [(2usize, 136usize), (1usize, 13usize)] {
        let rw = n_kv * hw;
        let total = 4 * rw;
        let page_words = pt * rw;
        let mut kc_ptrs = Vec::with_capacity(n_pages * 2);
        let mut vc_ptrs = Vec::with_capacity(n_pages * 2);
        let mut _keep = Vec::new();
        for _ in 0..n_pages {
            let kdata: Vec<u8> = (0..page_words * 4).map(|_| (rnd(&mut seed) & 0xFF) as u8).collect();
            let vdata: Vec<u8> = (0..page_words * 4).map(|_| (rnd(&mut seed) & 0xFF) as u8).collect();
            let (ka, kb) = upload(&mut g, &kdata);
            let (va, vb) = upload(&mut g, &vdata);
            kc_ptrs.push(ka as u32);
            kc_ptrs.push((ka >> 32) as u32);
            vc_ptrs.push(va as u32);
            vc_ptrs.push((va >> 32) as u32);
            _keep.push((kb, vb));
        }
        let (kca, _) = upload(&mut g, &kc_ptrs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let (vca, _) = upload(&mut g, &vc_ptrs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let n_blk = n_pages * pt / 4;
        for &ntask in &[1usize, 7, 15, 16, 17, 63, 64] {
            let mut tasks = Vec::with_capacity(ntask * 2);
            for t in 0..ntask {
                let slot = ((t * 7 + 3) % max_slots) as u32;
                let blk = ((t * 11 + 5) % n_blk) as u32;
                tasks.push(slot);
                tasks.push(blk);
            }
            let (ta, _) = upload(&mut g, &tasks.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let (ca, _) = upload(&mut g, &[ntask as u32, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            let dst_words = max_slots * total;
            let (kr_a, kr_b) = g.buffer((dst_words * 4) as u64).unwrap();
            let (vr_a, vr_b) = g.buffer((dst_words * 4) as u64).unwrap();
            let (kf_a, kf_b) = g.buffer((dst_words * 4) as u64).unwrap();
            let (vf_a, vf_b) = g.buffer((dst_words * 4) as u64).unwrap();
            g.fill_zero(kr_b, (dst_words * 4) as u64);
            g.fill_zero(vr_b, (dst_words * 4) as u64);
            g.fill_zero(kf_b, (dst_words * 4) as u64);
            g.fill_zero(vf_b, (dst_words * 4) as u64);
            g.barrier();
            let pr = Push::new().addr(kca).addr(vca).addr(kr_a).addr(vr_a).addr(ta).addr(ca)
                .u32(pt as u32).u32(n_kv as u32).u32(hw as u32);
            let pf = Push::new().addr(kca).addr(vca).addr(kf_a).addr(vf_a).addr(ta).addr(ca)
                .u32(pt as u32).u32(n_kv as u32).u32(hw as u32);
            g.dispatch("kvc_copy_t64", &pr, 128);
            g.dispatch("kvc_copy_fast", &pf, 128);
            g.submit_wait().unwrap();
            let kr = g.download_f32(kr_b, 0, dst_words).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let vr = g.download_f32(vr_b, 0, dst_words).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let kf = g.download_f32(kf_b, 0, dst_words).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let vf = g.download_f32(vf_b, 0, dst_words).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(kf, kr, "K mismatch for n_kv={n_kv} hw={hw} ntask={ntask}");
            assert_eq!(vf, vr, "V mismatch for n_kv={n_kv} hw={hw} ntask={ntask}");
        }
        eprintln!("  kvc_copy_fast n_kv={n_kv} hw={hw}: exact byte-for-byte match for all task counts");
    }
}
