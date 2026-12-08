#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_E4M3_HD __host__ __device__
#else
#define BASALT_E4M3_HD
#endif

namespace basalt::kernels {

// Exact FP32 representation of finite E4M3FN codes, including subnormals and signed zero.
// Both NaN encodings map to a canonical quiet NaN.
BASALT_E4M3_HD constexpr uint32_t e4m3_f32_bits(uint8_t code) noexcept {
    const uint32_t sign = uint32_t(code & 128u) << 24;
    const uint32_t e = (code >> 3) & 15u, m = code & 7u;
    if (e == 15u && m == 7u) return 0x7fc00000u;
    if (e != 0u) return sign | ((e + 120u) << 23) | (m << 20);
    if (m == 0u) return sign;
    const uint32_t shift = m >= 4u ? 2u : m >= 2u ? 1u : 0u;
    return sign | ((118u + shift) << 23) | ((m - (1u << shift)) << (23u - shift));
}

}  // namespace basalt::kernels

#undef BASALT_E4M3_HD
