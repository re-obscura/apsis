#extension GL_EXT_buffer_reference : require

// Drafter RoPE + ring KV write.
// Optional #define RING_F16 1: packs K/V pairs into fp16 u32 words via packHalf2x16
// (no shaderFloat16 device feature required). When p.write == 0, Q rotation remains FP32.

layout(local_size_x = 64) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };

layout(push_constant) uniform P {
    F32 src;
    F32 vsrc;
#ifdef RING_F16
    U32 rk;         // fp16-packed K ring: hd/2 u32 words per (slot, head) row
    U32 rv;         // fp16-packed V ring: hd/2 u32 words per (slot, head) row
#else
    F32 rk;
    F32 rv;
#endif
    F32 rope;
    uint n_heads;
    uint hd;
    uint pos0;
    uint ring_mask;
    uint write;
    uint src_stride;
    uint v_stride;
} p;

void main() {
    uint t = gl_WorkGroupID.x / p.n_heads;
    uint hh = gl_WorkGroupID.x - t * p.n_heads;
    uint half_d = p.hd / 2u;
    uint sb = t * p.src_stride + hh * p.hd;
    uint rb = t * p.hd;
#ifdef RING_F16
    uint dst2 = (((p.pos0 + t) & p.ring_mask) * p.n_heads + hh) * half_d;
    if (p.write == 0u) {
        for (uint i = gl_LocalInvocationID.x; i < half_d; i += 64u) {
            float c = p.rope.v[rb + i];
            float s = p.rope.v[rb + half_d + i];
            float x1 = p.src.v[sb + i];
            float x2 = p.src.v[sb + half_d + i];
            p.src.v[sb + i] = x1 * c - x2 * s;
            p.src.v[sb + half_d + i] = x2 * c + x1 * s;
        }
    } else {
        uint vb = t * p.v_stride + hh * p.hd;
        for (uint i = 2u * gl_LocalInvocationID.x; i < half_d; i += 128u) {
            float c0 = p.rope.v[rb + i];
            float s0 = p.rope.v[rb + half_d + i];
            float x10 = p.src.v[sb + i];
            float x20 = p.src.v[sb + half_d + i];
            float y10 = x10 * c0 - x20 * s0;
            float y20 = x20 * c0 + x10 * s0;

            float c1 = p.rope.v[rb + i + 1u];
            float s1 = p.rope.v[rb + half_d + i + 1u];
            float x11 = p.src.v[sb + i + 1u];
            float x21 = p.src.v[sb + half_d + i + 1u];
            float y11 = x11 * c1 - x21 * s1;
            float y21 = x21 * c1 + x11 * s1;

            p.rk.v[dst2 + (i >> 1u)] = packHalf2x16(vec2(y10, y11));
            p.rk.v[dst2 + ((half_d + i) >> 1u)] = packHalf2x16(vec2(y20, y21));
            p.rv.v[dst2 + (i >> 1u)] = packHalf2x16(vec2(p.vsrc.v[vb + i], p.vsrc.v[vb + i + 1u]));
            p.rv.v[dst2 + ((half_d + i) >> 1u)] = packHalf2x16(vec2(p.vsrc.v[vb + half_d + i], p.vsrc.v[vb + half_d + i + 1u]));
        }
    }
#else
    uint dst = (((p.pos0 + t) & p.ring_mask) * p.n_heads + hh) * p.hd;
    for (uint i = gl_LocalInvocationID.x; i < half_d; i += 64u) {
        float c = p.rope.v[rb + i];
        float s = p.rope.v[rb + half_d + i];
        float x1 = p.src.v[sb + i];
        float x2 = p.src.v[sb + half_d + i];
        float y1 = x1 * c - x2 * s;
        float y2 = x2 * c + x1 * s;
        if (p.write == 0u) {
            p.src.v[sb + i] = y1;
            p.src.v[sb + half_d + i] = y2;
        } else {
            p.rk.v[dst + i] = y1;
            p.rk.v[dst + half_d + i] = y2;
            uint vb = t * p.v_stride + hh * p.hd;
            p.rv.v[dst + i] = p.vsrc.v[vb + i];
            p.rv.v[dst + half_d + i] = p.vsrc.v[vb + half_d + i];
        }
    }
#endif
}
