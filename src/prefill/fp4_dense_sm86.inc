// Ampere (sm_86) / Ada (sm_89) NVFP4 dense GEMM + SwiGLU using exact E2M1*UE4M3 -> FP16 + m16n8k16 FP16 Tensor Cores.
constexpr int kSm86BT = 64, kSm86BR = 64, kSm86BK = 32, kSm86Ld = 40;

struct Params {
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const uint8_t* b_codes[2];
    const uint8_t* b_scales[2];
    const float* gs;
    const float* ws[2];
    float* dst;
    __nv_bfloat16* hdst;
    float* amax;
    int64_t ld;
    int rows, K, tokens, tok_tiles;
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
};

__device__ __forceinline__ uint8_t f32_to_e2m1_rn_d(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint8_t sign = (uint8_t) ((bits >> 28) & 8u);
    const float a = fabsf(v);
    uint8_t c;
    if (!(a > 0.25f)) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.5f) c = 4u;
    else if (a < 3.5f) c = 5u;
    else if (a <= 5.0f) c = 6u;
    else c = 7u;
    return sign | c;
}

__device__ __forceinline__ void decode_nvfp4_16(const uint8_t* code8, uint8_t sc_byte, uint16_t* dst16) {
    constexpr uint16_t kMag[8] = {0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    const __half_raw hs = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc_byte & 0x7Fu), __NV_E4M3);
    const __half2 sc2 = __half2(hs, hs);
    const uint2 cw = *reinterpret_cast<const uint2*>(code8);
    uint32_t out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b0 = (cw.x >> (8 * i)) & 0xFFu;
        const unsigned lo0 = ((b0 & 8u) << 12) | kMag[b0 & 7u];
        const unsigned hi0 = (((b0 >> 4) & 8u) << 12) | kMag[(b0 >> 4) & 7u];
        const unsigned p0 = lo0 | (hi0 << 16);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&p0), sc2);
        out[i] = *reinterpret_cast<const uint32_t*>(&h0);

        const unsigned b1 = (cw.y >> (8 * i)) & 0xFFu;
        const unsigned lo1 = ((b1 & 8u) << 12) | kMag[b1 & 7u];
        const unsigned hi1 = (((b1 >> 4) & 8u) << 12) | kMag[(b1 >> 4) & 7u];
        const unsigned p1 = lo1 | (hi1 << 16);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&p1), sc2);
        out[4 + i] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *reinterpret_cast<uint4*>(dst16) = make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ void mma_f16_d(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                          unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void atomic_max_pos_float(float* addr, float val) {
    if (val <= 0.0f) return;
    atomicMax(reinterpret_cast<unsigned*>(addr), __float_as_uint(val));
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
__global__ void __launch_bounds__(128, 2) kernel_sm86(const Params p) {
    __shared__ __align__(16) uint16_t sa[kSm86BT][kSm86Ld];
    __shared__ __align__(16) uint16_t sb[kSm86BR][kSm86Ld];

    const int tile_idx = (int) blockIdx.x;
    const int tt = tile_idx % p.tok_tiles;
    const int rt = tile_idx / p.tok_tiles;
    const int t0 = tt * kSm86BT;
    const int r0 = rt * kSm86BR;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tig = lane & 3;

    float acc0[2][4][4] = {};
    float acc1[2][4][4] = {};

    const int n_k256 = p.K >> 8;
    const int n_k64 = p.K >> 6;

    for (int k0 = 0; k0 < p.K; k0 += kSm86BK) {
        // 128 threads load 64 rows x 2 groups of 16 values = 128 groups (1 group per thread!)
        const int row = tid >> 1;
        const int g_in = tid & 1;
        const int g = (k0 >> 4) + g_in;

        // Load activation group
        if (t0 + row < p.tokens) {
            const int t = t0 + row;
            const int64_t a_sc_idx = ((int64_t) (t >> 8) * n_k256 + (g >> 4)) * 4096 + (t & 255) * 16 + (g & 15);
            decode_nvfp4_16(p.a_codes + (size_t) t * (p.K >> 1) + g * 8, p.a_scales[a_sc_idx], &sa[row][g_in * 16]);
        } else {
            *reinterpret_cast<uint4*>(&sa[row][g_in * 16]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sa[row][g_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }

        // Load weight 0 group
        if (r0 + row < p.rows) {
            const int r = r0 + row;
            const int64_t w_sc_idx = ((int64_t) (r >> 7) * n_k64 + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
            decode_nvfp4_16(p.b_codes[0] + (size_t) r * (p.K >> 1) + g * 8, p.b_scales[0][w_sc_idx], &sb[row][g_in * 16]);
        } else {
            *reinterpret_cast<uint4*>(&sb[row][g_in * 16]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sb[row][g_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            unsigned af[2][4], bf[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = wm * 32 + mt * 16 + group;
                af[mt][0] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 2 * tig]);
                af[mt][1] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 2 * tig]);
                af[mt][2] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 8 + 2 * tig]);
                af[mt][3] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 8 + 2 * tig]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = wn * 32 + nt * 8 + group;
                bf[nt][0] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 2 * tig]);
                bf[nt][1] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 8 + 2 * tig]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    mma_f16_d(acc0[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
        }
        __syncthreads();

        if constexpr (SWIGLU) {
            if (r0 + row < p.rows) {
                const int r = r0 + row;
                const int64_t w_sc_idx = ((int64_t) (r >> 7) * n_k64 + (g >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
                decode_nvfp4_16(p.b_codes[1] + (size_t) r * (p.K >> 1) + g * 8, p.b_scales[1][w_sc_idx], &sb[row][g_in * 16]);
            } else {
                *reinterpret_cast<uint4*>(&sb[row][g_in * 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sb[row][g_in * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16;
                unsigned af[2][4], bf[4][2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int m0 = wm * 32 + mt * 16 + group;
                    af[mt][0] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 2 * tig]);
                    af[mt][1] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 2 * tig]);
                    af[mt][2] = *reinterpret_cast<const unsigned*>(&sa[m0][ko + 8 + 2 * tig]);
                    af[mt][3] = *reinterpret_cast<const unsigned*>(&sa[m0 + 8][ko + 8 + 2 * tig]);
                }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int n0 = wn * 32 + nt * 8 + group;
                    bf[nt][0] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 2 * tig]);
                    bf[nt][1] = *reinterpret_cast<const unsigned*>(&sb[n0][ko + 8 + 2 * tig]);
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                        mma_f16_d(acc1[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
            }
            __syncthreads();
        }
    }

    const float ws0 = *p.ws[0];
    const float ws1 = SWIGLU ? *p.ws[1] : 0.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tm0 = t0 + wm * 32 + mt * 16 + group;
        const int tm1 = tm0 + 8;
        const float gs0 = tm0 < p.tokens ? p.gs[tm0] : 0.0f;
        const float gs1 = tm1 < p.tokens ? p.gs[tm1] : 0.0f;
        float row_max0 = 0.0f, row_max1 = 0.0f;
        if constexpr (SWIGLU && F32) {
            for (int half = 0; half < 2; ++half) {
                const int t = half ? tm1 : tm0;
                if (t >= p.tokens) continue;
                const float g = half ? gs1 : gs0;
                float v[4][2];
                for (int nt = 0; nt < 4; ++nt) {
                    for (int e = 0; e < 2; ++e) {
                        const float gg = __fmul_rn(acc0[mt][nt][2 * half + e], __fmul_rn(g, ws0));
                        const float uu = __fmul_rn(acc1[mt][nt][2 * half + e], __fmul_rn(g, ws1));
                        v[nt][e] = __fmul_rn(kernels::silu_quotient(gg), uu);
                    }
                }
                const int o0 = r0 + wn * 32 + 2 * tig;
                if (!p.q_codes) {
                    for (int nt = 0; nt < 4; ++nt)
                        *reinterpret_cast<float2*>(p.dst + (int64_t) t * p.ld + o0 + 8 * nt) = make_float2(v[nt][0], v[nt][1]);
                    continue;
                }
                const float qg = *p.q_g, raw_inv_g = qg > 0.f ? 1.f / qg : 0.f;
                const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.f;
                for (int grp = 0; grp < 2; ++grp) {
                    float m = 0.f;
                    for (int f = 2 * grp; f < 2 * grp + 2; ++f)
                        m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                    const unsigned mask = __activemask();
                    m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
                    const auto sb = __nv_cvt_float_to_fp8(m * inv_g * (1.f / 6.f), __NV_SATFINITE, __NV_E4M3);
                    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                    const float sd_g = sd * qg, raw_inv = sd_g > 0.f ? 1.f / sd_g : 0.f;
                    const float inv = isfinite(raw_inv) ? raw_inv : 0.f;
                    uint32_t w[2];
                    for (int k = 0; k < 2; ++k) {
                        const int f = 2 * grp + k;
                        const unsigned c = f32_to_e2m1_rn_d(v[f][0] * inv) | (f32_to_e2m1_rn_d(v[f][1] * inv) << 4);
                        w[k] = c << (8 * tig);
                        w[k] |= __shfl_xor_sync(mask, w[k], 1);
                        w[k] |= __shfl_xor_sync(mask, w[k], 2);
                    }
                    const int b = (r0 + wn * 32) / 16 + grp;
                    if (tig == grp) {
                        *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                        p.q_scales[((int64_t) (t / kBT) * (p.q_cols / 256) + b / 16) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] = sb;
                    }
                }
                if (o0 == 0) p.q_gs[t] = qg;
            }
            continue;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rn = r0 + wn * 32 + nt * 8 + 2 * tig;
            if (rn >= p.rows) continue;
            if constexpr (SWIGLU) {
                if (tm0 < p.tokens) {
                    const float g0 = acc0[mt][nt][0] * (gs0 * ws0), u0 = acc1[mt][nt][0] * (gs0 * ws1);
                    const float g1 = acc0[mt][nt][1] * (gs0 * ws0), u1 = acc1[mt][nt][1] * (gs0 * ws1);
                    const __nv_bfloat16 h0 = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
                    const __nv_bfloat16 h1 = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
                    p.hdst[(size_t) tm0 * p.ld + rn] = h0;
                    p.hdst[(size_t) tm0 * p.ld + rn + 1] = h1;
                    if (p.amax) row_max0 = fmaxf(row_max0, fmaxf(fabsf(__bfloat162float(h0)), fabsf(__bfloat162float(h1))));
                }
                if (tm1 < p.tokens) {
                    const float g2 = acc0[mt][nt][2] * (gs1 * ws0), u2 = acc1[mt][nt][2] * (gs1 * ws1);
                    const float g3 = acc0[mt][nt][3] * (gs1 * ws0), u3 = acc1[mt][nt][3] * (gs1 * ws1);
                    const __nv_bfloat16 h2 = __float2bfloat16_rn((g2 / (1.0f + __expf(-g2))) * u2);
                    const __nv_bfloat16 h3 = __float2bfloat16_rn((g3 / (1.0f + __expf(-g3))) * u3);
                    p.hdst[(size_t) tm1 * p.ld + rn] = h2;
                    p.hdst[(size_t) tm1 * p.ld + rn + 1] = h3;
                    if (p.amax) row_max1 = fmaxf(row_max1, fmaxf(fabsf(__bfloat162float(h2)), fabsf(__bfloat162float(h3))));
                }
            } else if constexpr (BF) {
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.dst);
                if (tm0 < p.tokens) {
                    float v0 = acc0[mt][nt][0] * (gs0 * ws0), v1 = acc0[mt][nt][1] * (gs0 * ws0);
                    __nv_bfloat16* o = dst + (size_t) tm0 * p.ld + rn;
                    if constexpr (ADD) { v0 += __bfloat162float(o[0]); v1 += __bfloat162float(o[1]); }
                    o[0] = __float2bfloat16_rn(v0); o[1] = __float2bfloat16_rn(v1);
                }
                if (tm1 < p.tokens) {
                    float v2 = acc0[mt][nt][2] * (gs1 * ws0), v3 = acc0[mt][nt][3] * (gs1 * ws0);
                    __nv_bfloat16* o = dst + (size_t) tm1 * p.ld + rn;
                    if constexpr (ADD) { v2 += __bfloat162float(o[0]); v3 += __bfloat162float(o[1]); }
                    o[0] = __float2bfloat16_rn(v2); o[1] = __float2bfloat16_rn(v3);
                }
            } else {
                if (tm0 < p.tokens) {
                    float* o = p.dst + (size_t) tm0 * p.ld + rn;
                    if constexpr (ADD) { o[0] += acc0[mt][nt][0] * (gs0 * ws0); o[1] += acc0[mt][nt][1] * (gs0 * ws0); }
                    else               { o[0]  = acc0[mt][nt][0] * (gs0 * ws0); o[1]  = acc0[mt][nt][1] * (gs0 * ws0); }
                }
                if (tm1 < p.tokens) {
                    float* o = p.dst + (size_t) tm1 * p.ld + rn;
                    if constexpr (ADD) { o[0] += acc0[mt][nt][2] * (gs1 * ws0); o[1] += acc0[mt][nt][3] * (gs1 * ws0); }
                    else               { o[0]  = acc0[mt][nt][2] * (gs1 * ws0); o[1]  = acc0[mt][nt][3] * (gs1 * ws0); }
                }
            }
        }
        if constexpr (SWIGLU) {
            if (p.amax) {
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
                row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
                row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
                if (tig == 0) {
                    if (tm0 < p.tokens) atomic_max_pos_float(&p.amax[tm0], row_max0);
                    if (tm1 < p.tokens) atomic_max_pos_float(&p.amax[tm1], row_max1);
                }
            }
        }
    }
}
