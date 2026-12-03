#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <initializer_list>

namespace matte_simd {
constexpr float fp(uint32_t bits) { return std::bit_cast<float>(bits); }

// Match the Apache-2.0 oneDNN AVX2 logistic post-op pinned by OpenVINO 2026.5.
// The operation order matters for byte masks at quantization boundaries.
// openvinotoolkit/oneDNN@12bc410b707814ea1e9082094cb2e930c9e6c319
// src/cpu/x64/injectors/jit_uni_eltwise_injector.cpp
[[gnu::target("avx2,fma"), gnu::always_inline]] inline __m256 logistic(__m256 input)
{
    const auto one = _mm256_set1_ps(1.0f);
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto ordered_input = _mm256_cmp_ps(input, input, _CMP_ORD_Q);
    const auto negative = _mm256_or_ps(input, sign);
    const auto minimum = _mm256_set1_ps(fp(0xc2aeac50));
    const auto within_range = _mm256_cmp_ps(negative, minimum, _CMP_GE_OQ);
    const auto x = _mm256_max_ps(negative, minimum);
    const auto fraction = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(fp(0x3fb8aa3b))),
                                                       _mm256_set1_ps(0.5f)));
    const auto residual = _mm256_fnmadd_ps(fraction, _mm256_set1_ps(fp(0x3f317218)), x);
    const auto exponent = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fraction), _mm256_set1_epi32(126)), 23);
    const auto power = _mm256_and_ps(within_range, _mm256_castsi256_ps(exponent));
    auto poly = _mm256_set1_ps(fp(0x3c07cfce));
    for (const auto bits : {0x3d2b9d0du, 0x3e2aad40u, 0x3efffee3u, 0x3f7ffffbu, 0x3f800000u})
        poly = _mm256_fmadd_ps(poly, residual, _mm256_set1_ps(fp(bits)));
    const auto exp_x = _mm256_mul_ps(_mm256_mul_ps(poly, power), _mm256_set1_ps(2.0f));
    const auto ratio = _mm256_div_ps(exp_x, _mm256_add_ps(exp_x, one));
    const auto sigmoid = _mm256_blendv_ps(_mm256_sub_ps(one, ratio), ratio, input);
    return _mm256_and_ps(ordered_input, sigmoid);
}

[[gnu::target("avx2,fma"), gnu::always_inline]] inline __m256i quantize(__m256 input)
{
    const auto alpha = logistic(input);
    return _mm256_cvttps_epi32(_mm256_fmadd_ps(alpha, _mm256_set1_ps(255.0f), _mm256_set1_ps(0.5f)));
}

[[gnu::target("avx2,fma"), gnu::always_inline]] inline __m256i pack(__m256 a, __m256 b, __m256 c, __m256 d)
{
    const auto first = _mm256_packus_epi32(quantize(a), quantize(b));
    const auto second = _mm256_packus_epi32(quantize(c), quantize(d));
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    return _mm256_permutevar8x32_epi32(_mm256_packus_epi16(first, second), order);
}

[[gnu::target("avx2,fma"), gnu::always_inline]] inline bool saturated_mask(
    __m256 a, __m256 b, __m256 c, __m256 d, __m256i &bytes)
{
    const auto low = _mm256_set1_ps(-6.5f), high = _mm256_set1_ps(6.5f);
    if (_mm256_movemask_ps(_mm256_and_ps(
                   _mm256_and_ps(_mm256_cmp_ps(a, low, _CMP_LE_OQ), _mm256_cmp_ps(b, low, _CMP_LE_OQ)),
                   _mm256_and_ps(_mm256_cmp_ps(c, low, _CMP_LE_OQ), _mm256_cmp_ps(d, low, _CMP_LE_OQ)))) == 255) {
        bytes = _mm256_setzero_si256();
        return true;
    }
    if (_mm256_movemask_ps(_mm256_and_ps(
                   _mm256_and_ps(_mm256_cmp_ps(a, high, _CMP_GE_OQ), _mm256_cmp_ps(b, high, _CMP_GE_OQ)),
                   _mm256_and_ps(_mm256_cmp_ps(c, high, _CMP_GE_OQ), _mm256_cmp_ps(d, high, _CMP_GE_OQ)))) == 255) {
        bytes = _mm256_set1_epi8(static_cast<char>(-1));
        return true;
    }
    return false;
}

[[gnu::target("avx2,fma"), gnu::always_inline]] inline __m256i select_mask(
    __m256 a, __m256 b, __m256 c, __m256 d, bool skip)
{
    __m256i bytes;
    if (skip && saturated_mask(a, b, c, d, bytes)) return bytes;
    return pack(a, b, c, d);
}
}
