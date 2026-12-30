#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ void e4m3x4_to_f16x2_pair(unsigned w, unsigned& lo, unsigned& hi) {
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w >> 16), __NV_E4M3);
    lo = (unsigned) h0.x | ((unsigned) h0.y << 16);
    hi = (unsigned) h1.x | ((unsigned) h1.y << 16);
}
__device__ __forceinline__ float ue8m0_scale_f32(unsigned byte) {
    // UE8M0 code 0 is 2^-127 (a subnormal FP32 value), not zero.
    // The weight reader already normalizes reserved code 255 to code 0.
    return __uint_as_float(byte == 0u ? 0x00400000u : byte << 23);
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ void e2m1x4_to_f16x2_pair(unsigned w, unsigned& lo, unsigned& hi) {
    constexpr unsigned short mag[8] = {0x0000,0x3800,0x3c00,0x3e00,0x4000,0x4200,0x4400,0x4600};
    unsigned d[4];
    for (int j = 0; j < 4; ++j) {
        const unsigned code = (w >> (8*j+2)) & 15u;
        d[j] = ((code & 8u) << 12) | mag[code & 7u];
    }
    lo = d[0] | (d[1] << 16); hi = d[2] | (d[3] << 16);
}
#endif
// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    if constexpr (BF4) {
        // Each lane supplies one scale in its low byte. The K step selects the lane within the group.
        constexpr unsigned short scale_byte = 0, scale_lane = KS;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(scale_byte), "h"(scale_lane));
    } else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#else
    const int lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const unsigned sfa0_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 0);
    const unsigned sfa1_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 1);
    const unsigned sfb0_w = __shfl_sync(0xffffffffu, sfb, ((tig << 3) | (BF4 ? KS : 0)));
    const unsigned sfb1_w = __shfl_sync(0xffffffffu, sfb, ((tig << 3) | 4 | (BF4 ? KS : 0)));
    const float sa0 = ue8m0_scale_f32((sfa0_w >> (8 * KS)) & 0xFFu);
    const float sa1 = ue8m0_scale_f32((sfa1_w >> (8 * KS)) & 0xFFu);
    const float sb0 = ue8m0_scale_f32((sfb0_w >> (BF4 ? 0 : 8 * KS)) & 0xFFu);
    const float sb1 = ue8m0_scale_f32((sfb1_w >> (BF4 ? 0 : 8 * KS)) & 0xFFu);
    unsigned a0l, a0h, a1l, a1h, b0l, b0h;
    e4m3x4_to_f16x2_pair(a[0], a0l, a0h);
    e4m3x4_to_f16x2_pair(a[1], a1l, a1h);
    if constexpr (BF4) e2m1x4_to_f16x2_pair(b0, b0l, b0h);
    else e4m3x4_to_f16x2_pair(b0, b0l, b0h);
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                 : "r"(a0l), "r"(a1l), "r"(a0h), "r"(a1h), "r"(b0l), "r"(b0h));
    unsigned a2l, a2h, a3l, a3h, b1l, b1h;
    e4m3x4_to_f16x2_pair(a[2], a2l, a2h);
    e4m3x4_to_f16x2_pair(a[3], a3l, a3h);
    if constexpr (BF4) e2m1x4_to_f16x2_pair(b1, b1l, b1h);
    else e4m3x4_to_f16x2_pair(b1, b1l, b1h);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                 : "r"(a2l), "r"(a3l), "r"(a2h), "r"(a3h), "r"(b1l), "r"(b1h));
    c[0] += t0 * (sa0 * sb0);
    c[1] += t1 * (sa0 * sb1);
    c[2] += t2 * (sa1 * sb0);
    c[3] += t3 * (sa1 * sb1);
#endif
}
