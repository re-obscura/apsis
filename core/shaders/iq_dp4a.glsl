// Shared IQ INT8 DP4A helpers (requires GL_EXT_integer_dot_product and tile.glsl).
// Supports DP4A_KIND = 4 (IQ2_XXS), 5 (IQ2_XS), 6 (IQ2_S), 7 (IQ3_XXS), 8 (IQ3_S), 17 (IQ1_M).
#ifndef DP4A_KIND
#define DP4A_KIND 8
#endif

#if DP4A_KIND == 4
#define DP4A_CB_LEN 512u
#define DP4A_CB_OFF 0u
#define DP4A_DUAL_SCALE 0
#elif DP4A_KIND == 5
#define DP4A_CB_LEN 1024u
#define DP4A_CB_OFF G2XS
#define DP4A_DUAL_SCALE 1
#elif DP4A_KIND == 6
#define DP4A_CB_LEN 2048u
#define DP4A_CB_OFF G2S
#define DP4A_DUAL_SCALE 1
#elif DP4A_KIND == 7
#define DP4A_CB_LEN 256u
#define DP4A_CB_OFF G3XXS
#define DP4A_DUAL_SCALE 0
#elif DP4A_KIND == 8
#define DP4A_CB_LEN 512u
#define DP4A_CB_OFF G3S
#define DP4A_DUAL_SCALE 0
#elif DP4A_KIND == 17
#define DP4A_CB_LEN 1024u
#define DP4A_CB_OFF 4356u
#define DP4A_DUAL_SCALE 1
#endif

shared uint cb8[DP4A_CB_LEN];

void dp4a_load_cb(U32 grid, uint tid, uint wg_size) {
    for (uint i = tid; i < DP4A_CB_LEN; i += wg_size) {
        cb8[i] = grid.v[DP4A_CB_OFF + i];
    }
}

int dp4a_sign4(uint g, uint s4) {
    uint add1 = (s4 * 0x00204081u) & 0x01010101u;
    return int((g ^ (add1 * 255u)) + add1);
}

struct Dp4aSub {
    float db0;
#if DP4A_DUAL_SCALE
    float db1;
#endif
    uint h;
    uint q01;
    uint q23;
    uint sw;
};

#if DP4A_KIND == 17
float dp4a_iq1m_d(U32 w, uint blk) {
    uint a = w.v[(blk >> 2) + 12u];
    uint b = w.v[(blk >> 2) + 13u];
    return unpackHalf2x16(((a >> 12) & 15u) | ((a >> 24) & 0xF0u) | ((b >> 4) & 0xF00u) | ((b >> 16) & 0xF000u)).x;
}

uint dp4a_iq1m_sc(U32 w, uint blk, uint ib) {
    return (w.v[(blk >> 2) + 12u + (ib >> 2)] >> (16u * ((ib >> 1) & 1u) + 6u * (ib & 1u))) & 63u;
}
#endif

// Load two adjacent 2-byte-aligned u32 words without double-fetching the overlapping middle word.
void dp4a_rw2(U32 w, uint o, out uint r0, out uint r1) {
    uint wi = o >> 2u;
    uint a = w.v[wi];
    uint b = w.v[wi + 1u];
    if ((o & 3u) == 0u) {
        r0 = a;
        r1 = b;
    } else {
        uint c = w.v[wi + 2u];
        r0 = (a >> 16u) | (b << 16u);
        r1 = (b >> 16u) | (c << 16u);
    }
}

void dp4a_load_sub(U32 w, uint cols, uint row, uint j, out Dp4aSub s) {
    uint ib = j & 7u;
#if DP4A_KIND == 8
    // Coalesced, branchless 110-byte IQ3_S superblock load across the 8 aligned lanes ib=0..7.
    // All 110 bytes fit in words bw+0..bw+27 for both even (blk%4==0) and odd (blk%4==2) blocks.
    // Issues 4 u32 loads/lane (down from 6-8 divergent loads) with zero warp divergence.
    uint blk_sb = row * (cols >> 8u) + (j >> 3u);
    uint bw = (blk_sb * 110u) >> 2u;
    bool odd = (blk_sb & 1u) != 0u;
    uint base = gl_SubgroupInvocationID & ~7u;
    uint meta_off = (ib == 0u) ? 0u : (ib < 4u) ? (15u + ib) : (ib == 4u ? 26u : 27u);
    uint meta = w.v[bw + meta_off];
    uint qa = w.v[bw + (odd ? 1u : 0u) + 2u * ib];
    uint qb = w.v[bw + (odd ? 2u : 1u) + 2u * ib];
    uint swa = w.v[bw + (odd ? 19u : 18u) + ib];
    uint next_ib = base + ((ib + 1u) & 7u);
    uint w0 = subgroupShuffle(meta, base);
    uint w16 = subgroupShuffle(meta, base + 1u);
    uint w17 = subgroupShuffle(meta, base + 2u);
    uint w18 = subgroupShuffle(meta, base + 3u);
    uint w26 = subgroupShuffle(meta, base + 4u);
    uint w27 = subgroupShuffle(meta, base + 5u);
    uint qn = subgroupShuffle(qa, next_ib);
    uint swn = subgroupShuffle(swa, next_ib);
    uint qc = (ib == 7u) ? w16 : qn;
    uint swb = (ib == 7u) ? w26 : swn;
    float d = unpackHalf2x16(odd ? (w0 >> 16u) : (w0 & 0xFFFFu)).x;
    uint scw = odd ? w27 : ((w26 >> 16u) | (w27 << 16u));
    s.db0 = d * float(1u + 2u * ((scw >> (4u * ib)) & 0xFu));
    uint h_lo = (ib < 4u) ? w16 : w17;
    uint h_hi = (ib < 4u) ? w17 : w18;
    uint hw = odd ? h_hi : ((h_lo >> 16u) | (h_hi << 16u));
    s.h = (hw >> (8u * (ib & 3u))) & 0xFFu;
    s.q01 = odd ? qa : ((qa >> 16u) | (qb << 16u));
    s.q23 = odd ? qb : ((qb >> 16u) | (qc << 16u));
    s.sw = odd ? swa : ((swa >> 16u) | (swb << 16u));
#elif DP4A_KIND == 7
    uint blk = row * ((cols >> 8) * 98u) + (j >> 3) * 98u;
    float d = unpackHalf2x16(rh(w, blk)).x;
    uint aux = rw(w, blk + 66u + 4u * ib);
    s.db0 = d * (0.5 + float(aux >> 28)) * 0.5;
    s.h = 0u;
    dp4a_rw2(w, blk + 2u + 8u * ib, s.q01, s.q23);
    s.sw = aux;
#elif DP4A_KIND == 4
    uint blk = row * ((cols >> 8) * 66u) + (j >> 3) * 66u;
    float d = unpackHalf2x16(rh(w, blk)).x;
    uint q = blk + 2u + 8u * ib;
    uint ss;
    dp4a_rw2(w, q, s.q01, ss);
    s.db0 = d * (0.5 + float(ss >> 28)) * 0.25;
    s.h = 0u;
    s.q23 = 0u;
    s.sw = ss;
#elif DP4A_KIND == 5
    uint blk = row * ((cols >> 8) * 74u) + (j >> 3) * 74u;
    float d = unpackHalf2x16(rh(w, blk)).x;
    uint sc = rb(w, blk + 66u + ib);
    s.db0 = d * (0.5 + float(sc & 15u)) * 0.25;
    s.db1 = d * (0.5 + float(sc >> 4u)) * 0.25;
    s.h = 0u;
    dp4a_rw2(w, blk + 2u + 8u * ib, s.q01, s.q23);
    s.sw = 0u;
#elif DP4A_KIND == 6
    uint blk = row * ((cols >> 8) * 82u) + (j >> 3) * 82u;
    float d = unpackHalf2x16(rh(w, blk)).x;
    uint sc = rb(w, blk + 74u + ib);
    s.db0 = d * (0.5 + float(sc & 15u)) * 0.25;
    s.db1 = d * (0.5 + float(sc >> 4u)) * 0.25;
    s.h = rb(w, blk + 66u + ib);
    s.q01 = rw(w, blk + 2u + 4u * ib);
    s.q23 = 0u;
    s.sw = rw(w, blk + 34u + 4u * ib);
#elif DP4A_KIND == 17
    uint blk = row * ((cols >> 8) * 56u) + (j >> 3) * 56u;
    uint bw = blk >> 2u;
    float d = dp4a_iq1m_d(w, blk);
    uint sc = dp4a_iq1m_sc(w, blk, ib);
    s.db0 = d * float(2u * (sc & 7u) + 1u) * 0.125;
    s.db1 = d * float(2u * ((sc >> 3u) & 7u) + 1u) * 0.125;
    s.h = (w.v[bw + 8u + (ib >> 1u)] >> (16u * (ib & 1u))) & 0xFFFFu;
    s.q01 = w.v[bw + ib];
    s.q23 = 0u;
    s.sw = 0u;
#endif
}

void dp4a_part_q(uint l, Dp4aSub st, out int sq0, out int sq1) {
#if DP4A_KIND == 8
    uint qw = l < 2u ? st.q01 : st.q23;
    uint qsh = (l & 1u) * 16u;
    uint lo = cb8[((qw >> qsh) & 0xFFu) | ((st.h << (8u - 2u * l)) & 256u)];
    uint hi = cb8[((qw >> (qsh + 8u)) & 0xFFu) | ((st.h << (7u - 2u * l)) & 256u)];
    uint s = (st.sw >> (8u * l)) & 0xFFu;
    sq0 = dp4a_sign4(lo, s & 0xFu);
    sq1 = dp4a_sign4(hi, s >> 4u);
#elif DP4A_KIND == 7
    uint qw = l < 2u ? st.q01 : st.q23;
    uint qsh = (l & 1u) * 16u;
    uint lo = cb8[(qw >> qsh) & 0xFFu];
    uint hi = cb8[(qw >> (qsh + 8u)) & 0xFFu];
    uint s = ks((st.sw >> (7u * l)) & 127u);
    sq0 = dp4a_sign4(lo, s & 0xFu);
    sq1 = dp4a_sign4(hi, s >> 4u);
#elif DP4A_KIND == 4
    uint gi = 2u * ((st.q01 >> (8u * l)) & 0xFFu);
    uint lo = cb8[gi];
    uint hi = cb8[gi + 1u];
    uint s = ks((st.sw >> (7u * l)) & 127u);
    sq0 = dp4a_sign4(lo, s & 0xFu);
    sq1 = dp4a_sign4(hi, s >> 4u);
#elif DP4A_KIND == 5
    uint qv = ((l < 2u ? st.q01 : st.q23) >> (16u * (l & 1u))) & 0xFFFFu;
    uint gi = 2u * (qv & 511u);
    uint lo = cb8[gi];
    uint hi = cb8[gi + 1u];
    uint s = ks(qv >> 9u);
    sq0 = dp4a_sign4(lo, s & 0xFu);
    sq1 = dp4a_sign4(hi, s >> 4u);
#elif DP4A_KIND == 6
    uint gi = 2u * (((st.q01 >> (8u * l)) & 0xFFu) | ((st.h << (8u - 2u * l)) & 0x300u));
    uint lo = cb8[gi];
    uint hi = cb8[gi + 1u];
    uint s = (st.sw >> (8u * l)) & 0xFFu;
    sq0 = dp4a_sign4(lo, s & 0xFu);
    sq1 = dp4a_sign4(hi, s >> 4u);
#elif DP4A_KIND == 17
    uint hv = (st.h >> (4u * l)) & 0xFu;
    uint gi = ((st.q01 >> (8u * l)) & 0xFFu) | ((hv & 7u) << 8u);
    uint g = (cb8[gi >> 1u] >> (16u * (gi & 1u))) & 0xFFFFu;
    uint q0 = ((g & 3u) << 3u) | ((g & 0xCu) << 9u) | ((g & 0x30u) << 15u) | ((g & 0xC0u) << 21u);
    uint q1 = ((g & 0x300u) >> 5u) | ((g & 0xC00u) << 1u) | ((g & 0x3000u) << 7u) | ((g & 0xC000u) << 13u);
    uint sub = (hv & 8u) != 0u ? 0x09090909u : 0x07070707u;
    sq0 = int(((q0 | 0x80808080u) - sub) ^ 0x80808080u);
    sq1 = int(((q1 | 0x80808080u) - sub) ^ 0x80808080u);
#endif
}
