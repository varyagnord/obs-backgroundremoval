#pragma once

#include <cstdint>
#include <immintrin.h>

namespace ppmatting_bench {

[[gnu::target("avx2,fma")]] static int pack_four(const float *tile, int inputs, float *activation, uint16_t *indices)
{
    int count = 0;
    for (int first = 0; first < inputs; first += 8) {
        const auto *a = tile + first;
        const auto *b = a + inputs;
        const auto *c = b + inputs;
        const auto *d = c + inputs;
        const auto combined = _mm256_or_ps(_mm256_or_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)),
                                            _mm256_or_ps(_mm256_loadu_ps(c), _mm256_loadu_ps(d)));
        const auto positive = _mm256_and_si256(_mm256_castps_si256(combined), _mm256_set1_epi32(0x7fffffff));
        const auto zero = _mm256_cmpeq_epi32(positive, _mm256_setzero_si256());
        unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(zero))) ^ 255;
        while (mask) {
            const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
            mask &= mask - 1;
            indices[count] = static_cast<uint16_t>(first + lane);
            _mm_store_ps(activation + 4 * count, _mm_setr_ps(a[lane], b[lane], c[lane], d[lane]));
            ++count;
        }
    }
    return count;
}

} // namespace ppmatting_bench
