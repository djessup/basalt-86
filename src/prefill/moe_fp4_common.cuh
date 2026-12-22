// src/prefill/moe_fp4_common.cuh - what every part of moe_fp4.cu shares: the tile constants, the error check, the
// shared-memory address, ldmatrix, the block-scaled MMA wrapper, cp.async and the tile swizzle.
#pragma once

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {

constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                         // values per pipeline stage
constexpr int kStages = 4;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBRowStride = 80;                         // 16B-aligned row stride in smem (allows 8B alignment shift, conflict-free)
constexpr int kBStage = kRowsPerBlock * kBRowStride;    // 10240
constexpr int kBlockTiles = 2;                          // 64-token tiles per GEMM block
// TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most)
template <int TM> __host__ __device__ constexpr int stages() { return TM == 1 ? kStages : 3; }
template <int TM> __host__ __device__ constexpr int smem_bytes() { return stages<TM>() * (TM * kBlockTiles * kAStage + kBStage); }
constexpr int kThreads = 256;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ unsigned ue4m3_to_f16x2(unsigned byte) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (byte & 0x7Fu), __NV_E4M3);
    return (unsigned) h.x | ((unsigned) h.x << 16);
}
__device__ __forceinline__ unsigned hmul2_bits(unsigned a, unsigned b) {
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 hc = __hmul2(ha, hb);
    return *reinterpret_cast<const unsigned*>(&hc);
}
__device__ __forceinline__ void e2m1x8_to_f16x2_scaled(unsigned w, unsigned sc_h2, unsigned (&d)[4]) {
    constexpr uint16_t kMag[8] = {0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = (w >> (8 * i)) & 0xFFu;
        const unsigned lo = ((b & 8u) << 12) | kMag[b & 7u];
        const unsigned hi = (((b >> 4) & 8u) << 12) | kMag[(b >> 4) & 7u];
        d[i] = hmul2_bits(lo | (hi << 16), sc_h2);
    }
}
#endif

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
#else
    const int lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const unsigned sfa0_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 0);
    const unsigned sfa1_w = __shfl_sync(0xffffffffu, sfa, (group << 2) | 1);
    const int sh0 = 8 * (tig >> 1);
    const int sh1 = 8 * (2 + (tig >> 1));
    unsigned a0d[4], a1d[4], b0d[4];
    e2m1x8_to_f16x2_scaled(a[0], ue4m3_to_f16x2((sfa0_w >> sh0) & 0xFFu), a0d);
    e2m1x8_to_f16x2_scaled(a[1], ue4m3_to_f16x2((sfa1_w >> sh0) & 0xFFu), a1d);
    e2m1x8_to_f16x2_scaled(b0,   ue4m3_to_f16x2((sfb    >> sh0) & 0xFFu), b0d);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0d[0]), "r"(a1d[0]), "r"(a0d[1]), "r"(a1d[1]), "r"(b0d[0]), "r"(b0d[1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0d[2]), "r"(a1d[2]), "r"(a0d[3]), "r"(a1d[3]), "r"(b0d[2]), "r"(b0d[3]));
    unsigned a2d[4], a3d[4], b1d[4];
    e2m1x8_to_f16x2_scaled(a[2], ue4m3_to_f16x2((sfa0_w >> sh1) & 0xFFu), a2d);
    e2m1x8_to_f16x2_scaled(a[3], ue4m3_to_f16x2((sfa1_w >> sh1) & 0xFFu), a3d);
    e2m1x8_to_f16x2_scaled(b1,   ue4m3_to_f16x2((sfb    >> sh1) & 0xFFu), b1d);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a2d[0]), "r"(a3d[0]), "r"(a2d[1]), "r"(a3d[1]), "r"(b1d[0]), "r"(b1d[1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a2d[2]), "r"(a3d[2]), "r"(a2d[3]), "r"(a3d[3]), "r"(b1d[2]), "r"(b1d[3]));
#endif
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row so
// that eight rows of an ldmatrix read different banks
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

}  // namespace
}  // namespace basalt::prefill::fp4
