#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require

// Q6_K GEMV: one lane owns one 32-weight sub-block of a row and keeps its
// activation quants for all tokens in registers across rows.  The 32 ql bytes
// and 32 qh bytes are fetched with 16-byte aligned U4 loads (a 2-byte-aligned
// row start of 210*B bytes is handled by a register shift of the aligned
// vectors), then expanded SWAR-style into 8 DP4A words.
//
// Wave 4A optimizations (exact same Q6_K buffer layout and ABI):
//   - LPR <= 32: eliminates shared `red` buffer and all barriers; LPR == 32
//     uses direct subgroupAdd() warp reduction (0 barriers, 0 smem).
//   - LPR > 32: double-buffered `red[2]` reduces barriers from 2/step to 1/step.
//   - All weight loads (ql, qh, d, sc) hoisted upfront for full MLP before
//     SWAR unpack and dotPacked4x8EXT.
//   - Exploits exact even alignment of Q6_K d and sc bytes (row_bytes % 2 == 0,
//     co % 32 == 0) to drop the unreachable dsh > 16 branch and second load.
layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };

layout(push_constant) uniform P {
    U32 w;
    F32 sc;
    U32 xq;
    F32 xd;
    F32 y;
    uint cols;
    uint rows;
    uint n_tok;
    uint y_stride;
} p;

#ifndef NT_TOK
#define NT_TOK 8u
#endif
#ifndef LPR
#define LPR 64u
#endif

const uint NT = NT_TOK;
const uint RPS = 256u / LPR;
const uint CL = LPR < 32u ? LPR : 32u;
const uint CPR = LPR / CL;

const uint RED_BUFS = LPR > 32u ? 2u : 1u;
const uint RED_LEN = LPR > 32u ? (256u / CL) * NT : 1u;
shared float red[RED_BUFS][RED_LEN];

// Right-shift the 256-bit concat (a, b) by (ws * 32 + bs) bits, branchless.
uvec4 sh128(uvec4 a, uvec4 b, uint ws, uint bs) {
    bool s2 = (ws & 2u) != 0u;
    bool s1 = (ws & 1u) != 0u;
    uvec4 x = mix(a, uvec4(a.z, a.w, b.x, b.y), bvec4(s2));
    uvec4 y = mix(b, uvec4(b.z, b.w, 0u, 0u), bvec4(s2));
    uvec4 lo = mix(x, uvec4(x.y, x.z, x.w, y.x), bvec4(s1));
    uvec4 y2 = mix(y, uvec4(y.y, y.z, y.w, 0u), bvec4(s1));
    uvec4 hi = uvec4(lo.y, lo.z, lo.w, y2.x);
    uvec4 r = (lo >> bs) | (hi << ((32u - bs) & 31u));
    return mix(r, lo, bvec4(bs == 0u));
}

uint pack_q6(uint ql, uint qh, uint nib, uint qhs) {
    uint q = ((ql >> nib) & 0x0F0F0F0Fu) | (((qh >> qhs) & 0x03030303u) << 4u);
    // q holds 4 six-bit unsigned values; XOR 0x20 makes them six-bit signed,
    // then sign-extend to bytes with a carry-free ((t & 0x20) * 6) == 0xC0.
    uint t = q ^ 0x20202020u;
    return t | ((t & 0x20202020u) * 6u);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid % LPR;
    uint rj = tid / LPR;
    uint nb = p.cols / 32u;
    uint nt = min(p.n_tok, NT);
    uvec4 xw0[NT];
    uvec4 xw1[NT];
    float xs[NT];
    U4 xq4 = U4(p.xq);
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        bool ok = t < nt;
        uint qb = (t * (p.cols / 4u) + lane * 8u) >> 2u;
        xw0[t] = ok ? xq4.v[qb] : uvec4(0u);
        xw1[t] = ok ? xq4.v[qb + 1u] : uvec4(0u);
        xs[t] = ok ? p.xd.v[t * nb + lane] : 0.0;
    }
    uint c0 = lane * 32u;
    uint sbase = (c0 / 256u) * 210u;
    uint co = c0 % 256u;
    uint hf = co >> 7u;
    uint oo = co - hf * 128u;
    uint g = oo >> 5u;
    uint nib = (g & 2u) != 0u ? 4u : 0u;
    uint qhs = 2u * g;
    uint row_bytes = (p.cols / 256u) * 210u;
    uint steps = (p.rows + RPS - 1u) / RPS;
    U4 w4 = U4(p.w);

    // Precompute lane-constant relative offsets within each super-block.
    uint ql_off = sbase + hf * 64u + (g & 1u) * 32u;
    uint qh_off = sbase + 128u + hf * 32u;
    uint d_off  = sbase + 208u;
    uint sc_off = sbase + 192u + (co >> 4u);
    uint dqh    = (qh_off - ql_off) >> 4u;

    uint buf = 0u;
    for (uint st = gl_WorkGroupID.x; st < steps; st += gl_NumWorkGroups.x) {
        uint row = st * RPS + rj;
        float acc[NT];
        if (row < p.rows) {
            uint rbase = row * row_bytes;
            uint qlb = rbase + ql_off;
            uint b4 = qlb >> 4u;
            uint ws = (qlb & 15u) >> 2u;
            uint bs = (qlb & 3u) * 8u;
            uint dbyte = rbase + d_off;
            uint scb = rbase + sc_off;

            // Hoist all 8 global loads back-to-back for maximum MLP.
            uvec4 a0 = w4.v[b4];
            uvec4 a1 = w4.v[b4 + 1u];
            uvec4 a2 = w4.v[b4 + 2u];
            uvec4 b0 = w4.v[b4 + dqh];
            uvec4 b1 = w4.v[b4 + dqh + 1u];
            uvec4 b2 = w4.v[b4 + dqh + 2u];
            uint d_raw = p.w.v[dbyte >> 2u];
            uint sc_raw = p.w.v[scb >> 2u];

            uvec4 ql0 = sh128(a0, a1, ws, bs);
            uvec4 ql1 = sh128(a1, a2, ws, bs);
            uvec4 qh0 = sh128(b0, b1, ws, bs);
            uvec4 qh1 = sh128(b1, b2, ws, bs);

            uint wq[8];
            wq[0] = pack_q6(ql0.x, qh0.x, nib, qhs);
            wq[1] = pack_q6(ql0.y, qh0.y, nib, qhs);
            wq[2] = pack_q6(ql0.z, qh0.z, nib, qhs);
            wq[3] = pack_q6(ql0.w, qh0.w, nib, qhs);
            wq[4] = pack_q6(ql1.x, qh1.x, nib, qhs);
            wq[5] = pack_q6(ql1.y, qh1.y, nib, qhs);
            wq[6] = pack_q6(ql1.z, qh1.z, nib, qhs);
            wq[7] = pack_q6(ql1.w, qh1.w, nib, qhs);

            // Both d (2B) and sc (2B) are strictly 2-byte aligned inside a single u32.
            float dr = unpackHalf2x16((d_raw >> ((dbyte & 3u) * 8u)) & 0xFFFFu).x;
            uint scw = sc_raw >> ((scb & 3u) * 8u);
            float sr0 = float(bitfieldExtract(int(scw), 0, 8));
            float sr1 = float(bitfieldExtract(int(scw), 8, 8));

            [[unroll]] for (uint t = 0u; t < NT; t++) {
                int d0 = dotPacked4x8EXT(int(wq[0]), int(xw0[t].x)) + dotPacked4x8EXT(int(wq[1]), int(xw0[t].y))
                       + dotPacked4x8EXT(int(wq[2]), int(xw0[t].z)) + dotPacked4x8EXT(int(wq[3]), int(xw0[t].w));
                int d1 = dotPacked4x8EXT(int(wq[4]), int(xw1[t].x)) + dotPacked4x8EXT(int(wq[5]), int(xw1[t].y))
                       + dotPacked4x8EXT(int(wq[6]), int(xw1[t].z)) + dotPacked4x8EXT(int(wq[7]), int(xw1[t].w));
                acc[t] = (float(d0) * sr0 + float(d1) * sr1) * dr * xs[t];
            }
        } else {
            [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = 0.0;
        }
        if (LPR >= 32u) {
            [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = subgroupAdd(acc[t]);
        } else {
            [[unroll]] for (uint t = 0u; t < NT; t++) acc[t] = subgroupClusteredAdd(acc[t], CL);
        }
        if (CPR == 1u) {
            if (lane == 0u && row < p.rows) {
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    if (t < nt) p.y.v[t * p.y_stride + row] = acc[t];
                }
            }
        } else {
            if ((tid % CL) == 0u) {
                [[unroll]] for (uint t = 0u; t < NT; t++) red[buf][(tid / CL) * NT + t] = acc[t];
            }
            barrier();
            if (tid < RPS * NT) {
                uint r2 = tid / NT;
                uint t = tid - r2 * NT;
                uint orow = st * RPS + r2;
                float sum = 0.0;
                [[unroll]] for (uint c = 0u; c < CPR; c++) sum += red[buf][(r2 * CPR + c) * NT + t];
                if (orow < p.rows && t < nt) p.y.v[t * p.y_stride + orow] = sum;
            }
            buf ^= 1u;
        }
    }
}
