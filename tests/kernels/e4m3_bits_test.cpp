#include "basalt/kernels/e4m3_bits.hpp"

#include <bit>
#include <cmath>
#include <cstdio>

int main() {
    int fails = 0;
    for (unsigned code = 0; code < 256; ++code) {
        const unsigned e = (code >> 3) & 15u, m = code & 7u;
        const auto bits = basalt::kernels::e4m3_f32_bits(static_cast<uint8_t>(code));
        const float got = std::bit_cast<float>(bits);
        if (e == 15u && m == 7u) {
            if (!std::isnan(got)) ++fails;
            continue;
        }
        const double magnitude = e == 0u ? std::ldexp(double(m), -9)
                                          : std::ldexp(1.0 + double(m) / 8.0, int(e) - 7);
        const float expected = static_cast<float>((code & 128u) ? -magnitude : magnitude);
        if (bits != std::bit_cast<uint32_t>(expected)) {
            std::printf("E4M3 mismatch at code %u\n", code);
            ++fails;
        }
    }
    std::printf("E4M3: checked all 256 codes, %d failures\n", fails);
    return fails != 0;
}
