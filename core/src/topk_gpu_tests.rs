// GPU parity for LMX_TOPK_COMPACT: legacy split radix vs compact/refine/select.
// Run under the GPU lock: cargo test --release topk_gpu -- --ignored --nocapture
use crate::gpu::{Gpu, Push};

const NSEL: usize = 512;
const CAP: usize = 4096;

fn rnd(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}

fn upload_u32(g: &mut Gpu, v: &[u32]) -> (u64, ash::vk::Buffer) {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    let b = g.buffer(bytes.len() as u64).unwrap();
    g.upload(b.1, 0, &bytes).unwrap();
    b
}

fn download_u32(g: &mut Gpu, buf: ash::vk::Buffer, n: usize) -> Vec<u32> {
    g.download_f32(buf, 0, n).unwrap().into_iter().map(|f| f.to_bits()).collect()
}

fn legacy_run(g: &mut Gpu, sc: &[f32], pos0: usize, stride: usize, pcount: usize) -> (Vec<u32>, Vec<u32>) {
    let (sc_a, _) = upload_u32(g, &sc.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let (ha, hb) = upload_u32(g, &vec![0u32; 64 * 4096]);
    let (sa, sb) = upload_u32(g, &vec![0u32; 64 * 8]);
    let (la, lb) = upload_u32(g, &vec![0u32; 64 * NSEL]);
    for &(round, shift, bits) in &[(0u32, 20u32, 12u32), (1, 8, 12), (2, 0, 8)] {
        let p = Push::new().addr(sc_a).addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32).u32(pcount as u32).u32(shift).u32(bits).u32(round);
        g.dispatch2("itopk_hist", &p, pcount as u32, 1);
        g.barrier();
        let p = Push::new().addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(pcount as u32).u32(shift).u32(bits).u32(round);
        g.dispatch("itopk_merge", &p, 1);
        g.barrier();
    }
    let p = Push::new().addr(sc_a).addr(la).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_select", &p, 1);
    g.barrier();
    g.submit_wait().unwrap();
    let _ = (hb, sb, lb);
    (download_u32(g, sb, 8), download_u32(g, lb, NSEL))
}

fn compact_run(g: &mut Gpu, sc: &[f32], pos0: usize, stride: usize, pcount: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (sc_a, _) = upload_u32(g, &sc.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let (ha, _) = upload_u32(g, &vec![0u32; 64 * 4096]);
    let (sa, sb) = upload_u32(g, &vec![0u32; 64 * 8]);
    let (ca, _) = upload_u32(g, &vec![0u32; 64 * CAP * 2]);
    let (la, lb) = upload_u32(g, &vec![0u32; 64 * NSEL]);
    let p = Push::new().addr(sc_a).addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32).u32(pcount as u32).u32(20).u32(12).u32(0);
    g.dispatch2("itopk_hist", &p, pcount as u32, 1);
    g.barrier();
    let p = Push::new().addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(pcount as u32).u32(20).u32(12).u32(0);
    g.dispatch("itopk_merge", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sc_a).addr(sa).addr(ca).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_compact", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sa).addr(ca).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_refine", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(ca).addr(la).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_select_compact", &p, 1);
    g.barrier();
    g.submit_wait().unwrap();
    (download_u32(g, sb, 8), download_u32(g, lb, NSEL), vec![])
}

fn compact_run_par(g: &mut Gpu, sc: &[f32], pos0: usize, stride: usize, pcount: usize, cp: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (sc_a, _) = upload_u32(g, &sc.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let (ha, _) = upload_u32(g, &vec![0u32; 64 * 4096]);
    let (sa, sb) = upload_u32(g, &vec![0u32; 64 * 8]);
    let (ca, cb_buf) = upload_u32(g, &vec![0u32; 64 * CAP * 2]);
    let (la, lb) = upload_u32(g, &vec![0u32; 64 * NSEL]);
    let p = Push::new().addr(sc_a).addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32).u32(pcount as u32).u32(20).u32(12).u32(0);
    g.dispatch2("itopk_hist", &p, pcount as u32, 1);
    g.barrier();
    let p = Push::new().addr(ha).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(pcount as u32).u32(20).u32(12).u32(0);
    g.dispatch("itopk_merge", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sc_a).addr(sa).addr(ha).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32).u32(cp);
    g.dispatch2("itopk_compact_cnt", &p, cp, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sc_a).addr(sa).addr(ha).addr(ca).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32).u32(cp);
    g.dispatch2("itopk_compact_scat", &p, cp, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sa).addr(ca).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_refine", &p, 1);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(ca).addr(la).addr(sa).u32(pos0 as u32).u32(NSEL as u32).u32(stride as u32);
    g.dispatch("itopk_select_compact", &p, 1);
    g.barrier();
    g.submit_wait().unwrap();
    let state = download_u32(g, sb, 8);
    let cnt = state[4] as usize;
    let cands = if state[5] == 0 { download_u32(g, cb_buf, cnt * 2) } else { Vec::new() };
    (state, download_u32(g, lb, NSEL), cands)
}

fn check_case(g: &mut Gpu, name: &str, sc: &[f32], cb: usize, stride: usize) {
    let pos0 = cb * 4;
    let (ls, lsel) = legacy_run(g, sc, pos0, stride, 8);
    let (cs, csel, _) = compact_run(g, sc, pos0, stride, 8);
    let (ps, psel, pcands) = compact_run_par(g, sc, pos0, stride, 8, 16);
    assert_eq!(&cs[0..3], &ls[0..3], "{name}: threshold/mask/want differ legacy={:?} compact={:?}", &ls[0..3], &cs[0..3]);
    assert_eq!(cs[3], 1, "{name}: ready flag");
    assert_eq!(&ps[0..6], &cs[0..6], "{name}: par state {:?} != single state {:?}", &ps[0..6], &cs[0..6]);
    if ps[5] == 0 {
        for w in pcands.chunks_exact(2).collect::<Vec<_>>().windows(2) {
            assert!(w[0][0] < w[1][0], "{name}: par cands not strictly ascending: {} >= {}", w[0][0], w[1][0]);
        }
    }
    let mut a = lsel.clone();
    let mut b = csel.clone();
    let mut c = psel.clone();
    a.sort_unstable();
    b.sort_unstable();
    c.sort_unstable();
    assert_eq!(a, b, "{name}: selected sets differ (single)");
    assert_eq!(a, c, "{name}: selected sets differ (par P=16)");
    eprintln!("{name}: thr={:#x} keep_eq={} cand={} ovf={}", ps[0], ps[2], ps[4], ps[5]);
}

#[test]
#[ignore = "Vulkan shader test; run under flock /tmp/opencode/gpu.lock"]
fn topk_compact_matches_legacy_on_gpu() {
    let Ok(mut g) = Gpu::new(crate::gpu::test_gpu_index()) else {
        eprintln!("no Vulkan device, skipped");
        return;
    };
    // Normal distribution: random positive scores with varied exponents.
    let mut seed = 0x1234_5678u32;
    let cb = 2000usize;
    let stride = 2048usize;
    let mut sc: Vec<f32> = (0..stride).map(|_| {
        let r = rnd(&mut seed);
        let x = (r as f32 / u32::MAX as f32) * 8.0;
        if r & 3 == 0 { x * x * 0.25 } else { x }
    }).collect();
    for x in sc.iter_mut() { *x = x.max(0.0); }
    check_case(&mut g, "random", &sc, cb, stride);

    // Ties at the threshold (not enough for overflow): half distinct, many equal.
    let mut sc2 = vec![0f32; 4096];
    for (i, x) in sc2.iter_mut().enumerate().take(4096) {
        *x = if i < 600 { (i as f32) * 0.01 + 1.0 } else { 1.0 };
    }
    let _ = &mut sc2;
    check_case(&mut g, "ties-small", &sc2[..3000], 3000, 3000);

    // All-equal overflow: candidate bin > CAP triggers full-cb fallback.
    let oval = vec![0.5f32; 6000];
    check_case(&mut g, "overflow-all-equal", &oval, 6000, 6000);

    // All-zero scores.
    let zeros = vec![0f32; 3000];
    check_case(&mut g, "zeros", &zeros, 3000, 3000);

    // Large long-context case (cb > 4096, triggers P=16 parallel compaction) with odd stride.
    let mut seed2 = 0xdead_beefu32;
    let cb_big = 12000usize;
    let stride_big = 12003usize;
    let sc_big: Vec<f32> = (0..stride_big).map(|_| {
        let r = rnd(&mut seed2);
        let x = (r as f32 / u32::MAX as f32) * 16.0;
        if r & 3 == 0 { x * x * 0.25 } else { x }
    }).collect();
    check_case(&mut g, "large-12k-odd-stride", &sc_big, cb_big, stride_big);

    // Very large case with multi-token batch stride=20001 (mirrors idx_nblk=65537).
    let cb_huge = 20000usize;
    let stride_huge = 20001usize;
    let sc_huge: Vec<f32> = (0..stride_huge).map(|_| {
        let r = rnd(&mut seed2);
        (r as f32 / u32::MAX as f32) * 32.0
    }).collect();
    check_case(&mut g, "huge-20k-odd-stride", &sc_huge, cb_huge, stride_huge);

    // Multi-token batch (m_n=4) with odd stride=12001 so tk=1,2,3 have base%4 in {1,2,3}.
    let m_n = 4usize;
    let cb0 = 12000usize;
    let st_m = 12001usize;
    let pos_m = cb0 * 4;
    let mut sc_m = vec![0f32; m_n * st_m];
    for tk in 0..m_n {
        let cbt = (pos_m + tk) >> 2;
        for b in 0..cbt {
            let r = rnd(&mut seed2);
            sc_m[tk * st_m + b] = (r as f32 / u32::MAX as f32) * 16.0;
        }
    }
    let (sc_a, _) = upload_u32(&mut g, &sc_m.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    let (ha, _) = upload_u32(&mut g, &vec![0u32; 64 * 4096]);
    let (sa, sb) = upload_u32(&mut g, &vec![0u32; 64 * 8]);
    let (c1a, c1b) = upload_u32(&mut g, &vec![0u32; 64 * CAP * 2]);
    let (c2a, c2b) = upload_u32(&mut g, &vec![0u32; 64 * CAP * 2]);
    let (l1a, l1b) = upload_u32(&mut g, &vec![0u32; 64 * NSEL]);
    let (l2a, l2b) = upload_u32(&mut g, &vec![0u32; 64 * NSEL]);
    let pc = 8u32;
    let p = Push::new().addr(sc_a).addr(ha).addr(sa).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32).u32(pc).u32(20).u32(12).u32(0);
    g.dispatch2("itopk_hist", &p, pc, m_n as u32);
    g.barrier();
    let p = Push::new().addr(ha).addr(sa).u32(pos_m as u32).u32(NSEL as u32).u32(pc).u32(20).u32(12).u32(0);
    g.dispatch("itopk_merge", &p, m_n as u32);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sc_a).addr(sa).addr(c1a).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32);
    g.dispatch("itopk_compact", &p, m_n as u32);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sa).addr(c1a).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32);
    g.dispatch("itopk_refine", &p, m_n as u32);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(c1a).addr(l1a).addr(sa).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32);
    g.dispatch("itopk_select_compact", &p, m_n as u32);
    g.barrier();
    // Re-run round 0 -> parallel P=16 compact
    let p = Push::new().addr(sc_a).addr(ha).addr(sa).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32).u32(pc).u32(20).u32(12).u32(0);
    g.dispatch2("itopk_hist", &p, pc, m_n as u32);
    g.barrier();
    let p = Push::new().addr(ha).addr(sa).u32(pos_m as u32).u32(NSEL as u32).u32(pc).u32(20).u32(12).u32(0);
    g.dispatch("itopk_merge", &p, m_n as u32);
    g.barrier();
    let cp = 16u32;
    let p = Push::new().addr(sc_a).addr(sc_a).addr(sa).addr(ha).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32).u32(cp);
    g.dispatch2("itopk_compact_cnt", &p, cp, m_n as u32);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sc_a).addr(sa).addr(ha).addr(c2a).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32).u32(cp);
    g.dispatch2("itopk_compact_scat", &p, cp, m_n as u32);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(sa).addr(c2a).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32);
    g.dispatch("itopk_refine", &p, m_n as u32);
    g.barrier();
    let p = Push::new().addr(sc_a).addr(c2a).addr(l2a).addr(sa).u32(pos_m as u32).u32(NSEL as u32).u32(st_m as u32);
    g.dispatch("itopk_select_compact", &p, m_n as u32);
    g.barrier();
    g.submit_wait().unwrap();
    let states = download_u32(&mut g, sb, m_n * 8);
    let sel1 = download_u32(&mut g, l1b, m_n * NSEL);
    let sel2 = download_u32(&mut g, l2b, m_n * NSEL);
    for tk in 0..m_n {
        let cnt = states[tk * 8 + 4] as usize;
        let ovf = states[tk * 8 + 5];
        if ovf == 0 {
            let ca = download_u32(&mut g, c1b, tk * CAP * 2 + cnt * 2);
            let cb = download_u32(&mut g, c2b, tk * CAP * 2 + cnt * 2);
            assert_eq!(
                &ca[tk * CAP * 2..],
                &cb[tk * CAP * 2..],
                "multi-tok tk={tk}: par cands differ from single-WG"
            );
        }
        assert_eq!(
            &sel1[tk * NSEL..(tk + 1) * NSEL],
            &sel2[tk * NSEL..(tk + 1) * NSEL],
            "multi-tok tk={tk}: sel differs"
        );
    }
    eprintln!("multi-tok-4-odd-stride: exact byte-for-byte match across all 4 alignment phases");
}
