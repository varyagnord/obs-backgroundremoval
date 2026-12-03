#pragma once

#include <immintrin.h>

namespace matte_output {

[[gnu::target("avx2,fma"), gnu::always_inline]] inline void transpose8(__m256 (&v)[8])
{
    const auto l01 = _mm256_unpacklo_ps(v[0], v[1]), h01 = _mm256_unpackhi_ps(v[0], v[1]);
    const auto l23 = _mm256_unpacklo_ps(v[2], v[3]), h23 = _mm256_unpackhi_ps(v[2], v[3]);
    const auto l45 = _mm256_unpacklo_ps(v[4], v[5]), h45 = _mm256_unpackhi_ps(v[4], v[5]);
    const auto l67 = _mm256_unpacklo_ps(v[6], v[7]), h67 = _mm256_unpackhi_ps(v[6], v[7]);
    const auto a0 = _mm256_shuffle_ps(l01, l23, 0x44), a1 = _mm256_shuffle_ps(l01, l23, 0xee);
    const auto a2 = _mm256_shuffle_ps(h01, h23, 0x44), a3 = _mm256_shuffle_ps(h01, h23, 0xee);
    const auto b0 = _mm256_shuffle_ps(l45, l67, 0x44), b1 = _mm256_shuffle_ps(l45, l67, 0xee);
    const auto b2 = _mm256_shuffle_ps(h45, h67, 0x44), b3 = _mm256_shuffle_ps(h45, h67, 0xee);
    v[0] = _mm256_permute2f128_ps(a0, b0, 0x20);
    v[1] = _mm256_permute2f128_ps(a1, b1, 0x20);
    v[2] = _mm256_permute2f128_ps(a2, b2, 0x20);
    v[3] = _mm256_permute2f128_ps(a3, b3, 0x20);
    v[4] = _mm256_permute2f128_ps(a0, b0, 0x31);
    v[5] = _mm256_permute2f128_ps(a1, b1, 0x31);
    v[6] = _mm256_permute2f128_ps(a2, b2, 0x31);
    v[7] = _mm256_permute2f128_ps(a3, b3, 0x31);
}

[[gnu::target("avx2,fma"), gnu::always_inline]] inline __m256 project8(const __m256 (&features)[8],
                                                                      const float *weights)
{
    auto sum = _mm256_mul_ps(features[0], _mm256_set1_ps(weights[0]));
    for (int channel = 1; channel < 8; ++channel)
        sum = _mm256_fmadd_ps(features[channel], _mm256_set1_ps(weights[channel]), sum);
    return sum;
}

} // namespace matte_output
