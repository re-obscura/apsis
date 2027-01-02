#extension GL_EXT_buffer_reference : require

// Drafter sliding-window ring attention (non-split pass).
// Optional #define RING_F16 1: FP16 packed ring KV via unpackHalf2x16
// (halves ring VRAM and BW; no shaderFloat16 device feature required).

layout(local_size_x = 256) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };

layout(push_constant) uniform P {
    F32 q;
#ifdef RING_F16
    U32 rk;         // fp16-packed K ring: hd/2 u32 words per (slot, kvh) row
    U32 rv;         // fp16-packed V ring: hd/2 u32 words per (slot, kvh) row
#else
    F32 rk;
    F32 rv;
#endif
    F32 o;
    uint pos0;
    uint nh;
    uint nkv;
    uint hd;
    uint window;
    uint ring_mask;
    float scale;
} p;

const uint G = 8u;
const uint TK = 64u;

shared float qs[G * 128u];
shared float ps[G * TK];
shared float mrun[G];
shared float lrun[G];
shared float alpha[G];

void main() {
    uint t = gl_WorkGroupID.x / p.nkv;
    uint kvh = gl_WorkGroupID.x - t * p.nkv;
    uint tid = gl_LocalInvocationID.x;
    uint pos = p.pos0 + t;
    uint k0 = pos + 1u > p.window ? pos + 1u - p.window : 0u;
    uint nk = pos + 1u - k0;
    uint h0 = kvh * G;
    for (uint i = tid; i < G * p.hd; i += 256u) {
        uint hh = i / p.hd;
        uint d = i - hh * p.hd;
        qs[hh * 128u + d] = p.q.v[(t * p.nh + h0 + hh) * p.hd + d];
    }
    if (tid < G) {
        mrun[tid] = -3.0e38;
        lrun[tid] = 0.0;
    }
    barrier();
    float acc[G];
    for (uint hh = 0u; hh < G; hh++) acc[hh] = 0.0;
    uint jj = tid % TK;
    uint hp = tid / TK;
#ifdef RING_F16
    uint hd2 = p.hd >> 1u;
#endif
    for (uint j0 = 0u; j0 < nk; j0 += TK) {
        uint cnt = min(TK, nk - j0);
        float s0 = -3.0e38;
        float s1 = -3.0e38;
        if (jj < cnt) {
            uint slot = (k0 + j0 + jj) & p.ring_mask;
            uint ha = 2u * hp;
            float a0 = 0.0;
            float a1 = 0.0;
#ifdef RING_F16
            uint kb = (slot * p.nkv + kvh) * hd2;
            for (uint i = 0u; i < hd2; i++) {
                vec2 kk = unpackHalf2x16(p.rk.v[kb + i]);
                uint di = i * 2u;
                a0 += qs[ha * 128u + di] * kk.x + qs[ha * 128u + di + 1u] * kk.y;
                a1 += qs[(ha + 1u) * 128u + di] * kk.x + qs[(ha + 1u) * 128u + di + 1u] * kk.y;
            }
#else
            uint kb = (slot * p.nkv + kvh) * p.hd;
            for (uint i = 0u; i < p.hd; i++) {
                float kk = p.rk.v[kb + i];
                a0 += qs[ha * 128u + i] * kk;
                a1 += qs[(ha + 1u) * 128u + i] * kk;
            }
#endif
            s0 = a0 * p.scale;
            s1 = a1 * p.scale;
        }
        ps[(2u * hp) * TK + jj] = s0;
        ps[(2u * hp + 1u) * TK + jj] = s1;
        barrier();
        if (tid < G) {
            float mx = mrun[tid];
            for (uint k = 0u; k < cnt; k++) mx = max(mx, ps[tid * TK + k]);
            alpha[tid] = exp(mrun[tid] - mx);
            mrun[tid] = mx;
        }
        barrier();
        for (uint i = tid; i < G * TK; i += 256u) {
            uint hh = i / TK;
            uint k = i - hh * TK;
            ps[i] = k < cnt ? exp(ps[i] - mrun[hh]) : 0.0;
        }
        barrier();
        if (tid < G) {
            float s = 0.0;
            for (uint k = 0u; k < cnt; k++) s += ps[tid * TK + k];
            lrun[tid] = lrun[tid] * alpha[tid] + s;
        }
        for (uint hh = 0u; hh < G; hh++) acc[hh] *= alpha[hh];
        if (tid < p.hd) {
            for (uint k = 0u; k < cnt; k++) {
                uint slot = (k0 + j0 + k) & p.ring_mask;
#ifdef RING_F16
                uint vw = p.rv.v[(slot * p.nkv + kvh) * hd2 + (tid >> 1u)];
                vec2 vp = unpackHalf2x16(vw);
                float v = (tid & 1u) == 0u ? vp.x : vp.y;
#else
                float v = p.rv.v[(slot * p.nkv + kvh) * p.hd + tid];
#endif
                for (uint hh = 0u; hh < G; hh++) acc[hh] += ps[hh * TK + k] * v;
            }
        }
        barrier();
    }
    if (tid < p.hd) {
        for (uint hh = 0u; hh < G; hh++) p.o.v[(t * p.nh + h0 + hh) * p.hd + tid] = acc[hh] / lrun[hh];
    }
}
