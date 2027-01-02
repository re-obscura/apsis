#extension GL_EXT_buffer_reference : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_basic : require

// Drafter sliding-window ring attention (split-KV partial pass).
// Wave 3 upgrades:
//   - 4 lanes per key coalesced K loads (all 64 keys in 1 pass, K loaded ONCE for all G=8 heads)
//   - subgroupClusteredAdd(acc, 4u)
//   - Fused warp-per-head softmax via subgroupMax + subgroupAdd (1 barrier instead of 3)
//   - Vectorized coalesced P.V (32 lanes/row, 8 key-groups in parallel)
//   - Optional #define RING_F16 1: FP16 packed ring KV via packHalf2x16/unpackHalf2x16
//     (halves ring VRAM and BW; no shaderFloat16 device feature required!)
//
// Dispatch: (nb * nkv, ns, 1)
// Output `part` layout is unchanged so attn_join.comp runs unmodified.

layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U2 { uvec2 v[]; };

layout(push_constant) uniform P {
    V4 q;
#ifdef RING_F16
    U4 rk;          // uvec4-packed fp16 K ring: 16 uvec4 per (slot, kvh) row (HD=128)
    U2 rv;          // uvec2-packed fp16 V ring: 32 uvec2 per (slot, kvh) row (HD=128)
#else
    V4 rk;          // fp32 K ring: 32 vec4 per (slot, kvh) row (HD=128)
    V4 rv;          // fp32 V ring: 32 vec4 per (slot, kvh) row (HD=128)
#endif
    F32 part;
    uint pos0;
    uint nh;
    uint nkv;
    uint group;
    uint window;
    uint ring_mask;
    float scale;
    uint ns;
} p;

const uint G = 8u;
const uint TK = 64u;
const uint HD = 128u;

shared vec4 qs[G * 32u];
shared float ps[G * TK];
// 2 heads x 8 key-groups x 128 floats = 8 KB scratch for P.V reduction.
shared float pv_red[2u * 8u * HD];

void main() {
    uint t = gl_WorkGroupID.x / p.nkv;
    uint kvh = gl_WorkGroupID.x - t * p.nkv;
    uint sp = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    uint pos = p.pos0 + t;
    uint k0 = pos + 1u > p.window ? pos + 1u - p.window : 0u;
    uint nk = pos + 1u - k0;
    uint j0 = sp * TK;
    uint cnt = nk > j0 ? min(TK, nk - j0) : 0u;
    uint h0 = t * p.nh + kvh * p.group;
    uint stride = p.ns * (HD + 2u);
    uint pb = h0 * stride + sp * (HD + 2u);
    if (cnt == 0u) {
        if (tid < p.group) {
            p.part.v[pb + tid * stride] = -3.0e38;
            p.part.v[pb + tid * stride + 1u] = 0.0;
        }
        return;
    }

    if (tid < p.group * 32u) {
        qs[tid] = p.q.v[h0 * 32u + tid];
    }
    barrier();

    // Q.K: 4 lanes per key => 256/4 = 64 keys in a single pass.
    // Adjacent lanes read consecutive vec4 (FP32) or uvec4 (FP16) words (100% coalesced).
    uint jj = tid >> 2u;
    uint kl = tid & 3u;
    bool valid = jj < cnt;
    float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    float a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
    if (valid) {
        uint slot = (k0 + j0 + jj) & p.ring_mask;
#ifdef RING_F16
        uint kb = (slot * p.nkv + kvh) * 16u;
        for (uint i = kl; i < 16u; i += 4u) {
            uvec4 kw = p.rk.v[kb + i];
            vec4 x0 = vec4(unpackHalf2x16(kw.x), unpackHalf2x16(kw.y));
            vec4 x1 = vec4(unpackHalf2x16(kw.z), unpackHalf2x16(kw.w));
            uint qi = i * 2u;
            a0 += dot(x0, qs[0u * 32u + qi]) + dot(x1, qs[0u * 32u + qi + 1u]);
            a1 += dot(x0, qs[1u * 32u + qi]) + dot(x1, qs[1u * 32u + qi + 1u]);
            a2 += dot(x0, qs[2u * 32u + qi]) + dot(x1, qs[2u * 32u + qi + 1u]);
            a3 += dot(x0, qs[3u * 32u + qi]) + dot(x1, qs[3u * 32u + qi + 1u]);
            a4 += dot(x0, qs[4u * 32u + qi]) + dot(x1, qs[4u * 32u + qi + 1u]);
            a5 += dot(x0, qs[5u * 32u + qi]) + dot(x1, qs[5u * 32u + qi + 1u]);
            a6 += dot(x0, qs[6u * 32u + qi]) + dot(x1, qs[6u * 32u + qi + 1u]);
            a7 += dot(x0, qs[7u * 32u + qi]) + dot(x1, qs[7u * 32u + qi + 1u]);
        }
#else
        uint kb = (slot * p.nkv + kvh) * 32u;
        for (uint i = kl; i < 32u; i += 4u) {
            vec4 x = p.rk.v[kb + i];
            a0 += dot(x, qs[0u * 32u + i]);
            a1 += dot(x, qs[1u * 32u + i]);
            a2 += dot(x, qs[2u * 32u + i]);
            a3 += dot(x, qs[3u * 32u + i]);
            a4 += dot(x, qs[4u * 32u + i]);
            a5 += dot(x, qs[5u * 32u + i]);
            a6 += dot(x, qs[6u * 32u + i]);
            a7 += dot(x, qs[7u * 32u + i]);
        }
#endif
    }
    a0 = subgroupClusteredAdd(a0, 4u);
    a1 = subgroupClusteredAdd(a1, 4u);
    a2 = subgroupClusteredAdd(a2, 4u);
    a3 = subgroupClusteredAdd(a3, 4u);
    a4 = subgroupClusteredAdd(a4, 4u);
    a5 = subgroupClusteredAdd(a5, 4u);
    a6 = subgroupClusteredAdd(a6, 4u);
    a7 = subgroupClusteredAdd(a7, 4u);
    if (kl == 0u) {
        ps[0u * TK + jj] = valid ? a0 * p.scale : -3.0e38;
        ps[1u * TK + jj] = valid ? a1 * p.scale : -3.0e38;
        ps[2u * TK + jj] = valid ? a2 * p.scale : -3.0e38;
        ps[3u * TK + jj] = valid ? a3 * p.scale : -3.0e38;
        ps[4u * TK + jj] = valid ? a4 * p.scale : -3.0e38;
        ps[5u * TK + jj] = valid ? a5 * p.scale : -3.0e38;
        ps[6u * TK + jj] = valid ? a6 * p.scale : -3.0e38;
        ps[7u * TK + jj] = valid ? a7 * p.scale : -3.0e38;
    }
    barrier();

    // Fused warp-per-head softmax max, exp, and sum (1 barrier).
    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    float v0 = lane < cnt ? ps[warp * TK + lane] : -3.0e38;
    float v1 = (lane + 32u) < cnt ? ps[warp * TK + lane + 32u] : -3.0e38;
    float mx = subgroupMax(max(v0, v1));
    float e0 = lane < cnt ? exp(v0 - mx) : 0.0;
    float e1 = (lane + 32u) < cnt ? exp(v1 - mx) : 0.0;
    ps[warp * TK + lane] = e0;
    ps[warp * TK + lane + 32u] = e1;
    float ls = subgroupAdd(e0 + e1);
    if (lane == 0u && warp < p.group) {
        p.part.v[pb + warp * stride] = mx;
        p.part.v[pb + warp * stride + 1u] = ls;
    }
    barrier();

    // Vectorized coalesced P.V: 1 warp (32 lanes) per V row (4 dims/lane), 8 key-groups.
    vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
    vec4 acc4 = vec4(0.0), acc5 = vec4(0.0), acc6 = vec4(0.0), acc7 = vec4(0.0);
    for (uint k = warp; k < cnt; k += 8u) {
        uint vb = (((k0 + j0 + k) & p.ring_mask) * p.nkv + kvh) * 32u + lane;
#ifdef RING_F16
        uvec2 vw = p.rv.v[vb];
        vec4 vv = vec4(unpackHalf2x16(vw.x), unpackHalf2x16(vw.y));
#else
        vec4 vv = p.rv.v[vb];
#endif
        acc0 += ps[0u * TK + k] * vv;
        acc1 += ps[1u * TK + k] * vv;
        acc2 += ps[2u * TK + k] * vv;
        acc3 += ps[3u * TK + k] * vv;
        acc4 += ps[4u * TK + k] * vv;
        acc5 += ps[5u * TK + k] * vv;
        acc6 += ps[6u * TK + k] * vv;
        acc7 += ps[7u * TK + k] * vv;
    }

    for (uint hb = 0u; hb < p.group; hb += 2u) {
        vec4 p0 = vec4(0.0), p1 = vec4(0.0);
        if (hb == 0u)      { p0 = acc0; p1 = acc1; }
        else if (hb == 2u) { p0 = acc2; p1 = acc3; }
        else if (hb == 4u) { p0 = acc4; p1 = acc5; }
        else               { p0 = acc6; p1 = acc7; }
        uint base0 = warp * HD + lane * 4u;
        uint base1 = 8u * HD + base0;
        pv_red[base0]      = p0.x; pv_red[base0 + 1u] = p0.y;
        pv_red[base0 + 2u] = p0.z; pv_red[base0 + 3u] = p0.w;
        pv_red[base1]      = p1.x; pv_red[base1 + 1u] = p1.y;
        pv_red[base1 + 2u] = p1.z; pv_red[base1 + 3u] = p1.w;
        barrier();
        if (tid < HD) {
            float s0 = pv_red[tid] + pv_red[HD + tid] + pv_red[2u * HD + tid] + pv_red[3u * HD + tid]
                     + pv_red[4u * HD + tid] + pv_red[5u * HD + tid] + pv_red[6u * HD + tid] + pv_red[7u * HD + tid];
            float s1 = pv_red[8u * HD + tid] + pv_red[9u * HD + tid] + pv_red[10u * HD + tid] + pv_red[11u * HD + tid]
                     + pv_red[12u * HD + tid] + pv_red[13u * HD + tid] + pv_red[14u * HD + tid] + pv_red[15u * HD + tid];
            p.part.v[pb + hb * stride + 2u + tid] = s0;
            if (hb + 1u < p.group) {
                p.part.v[pb + (hb + 1u) * stride + 2u + tid] = s1;
            }
        }
        if (hb + 2u < p.group) {
            barrier();
        }
    }
}
