#pragma once

#include <array>
#include <cstdint>
#include <immintrin.h>

namespace cache_grid {

enum class Packing { Scalar, WideTable, ByteTable };

template<typename Lane>
alignas(32) inline constexpr auto compact_lanes = [] {
    std::array<std::array<Lane, 8>, 256> table{};
    for (unsigned mask = 1; mask < table.size(); ++mask) {
        int next = 0;
        for (int lane = 0; lane < 8; ++lane)
            if (mask & (1u << lane))
                table[mask][next++] = static_cast<Lane>(lane);
    }
    return table;
}();

template<Packing Format>
[[gnu::target("avx2"), gnu::always_inline]] inline void store_compact_channels(
    __m256 a, __m256 b, __m256 c, __m256 d, unsigned mask, int first, float *output, uint16_t *indices)
{
    __m256i order;
    if constexpr (Format == Packing::ByteTable) {
        const auto *lanes = reinterpret_cast<const __m128i *>(compact_lanes<uint8_t>[mask].data());
        order = _mm256_cvtepu8_epi32(_mm_loadl_epi64(lanes));
    } else {
        const auto *lanes = reinterpret_cast<const __m256i *>(compact_lanes<int>[mask].data());
        order = _mm256_load_si256(lanes);
    }
    a = _mm256_permutevar8x32_ps(a, order);
    b = _mm256_permutevar8x32_ps(b, order);
    c = _mm256_permutevar8x32_ps(c, order);
    d = _mm256_permutevar8x32_ps(d, order);
    const auto ab_lo = _mm256_unpacklo_ps(a, b), ab_hi = _mm256_unpackhi_ps(a, b);
    const auto cd_lo = _mm256_unpacklo_ps(c, d), cd_hi = _mm256_unpackhi_ps(c, d);
    const auto x0 = _mm256_shuffle_ps(ab_lo, cd_lo, 0x44);
    const auto x1 = _mm256_shuffle_ps(ab_lo, cd_lo, 0xee);
    const auto x2 = _mm256_shuffle_ps(ab_hi, cd_hi, 0x44);
    const auto x3 = _mm256_shuffle_ps(ab_hi, cd_hi, 0xee);
    _mm256_storeu_ps(output, _mm256_permute2f128_ps(x0, x1, 0x20));
    _mm256_storeu_ps(output + 8, _mm256_permute2f128_ps(x2, x3, 0x20));
    _mm256_storeu_ps(output + 16, _mm256_permute2f128_ps(x0, x1, 0x31));
    _mm256_storeu_ps(output + 24, _mm256_permute2f128_ps(x2, x3, 0x31));
    const auto absolute = _mm256_add_epi32(order, _mm256_set1_epi32(first));
    const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(absolute), _mm256_extracti128_si256(absolute, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(indices), packed);
}

} // namespace cache_grid
