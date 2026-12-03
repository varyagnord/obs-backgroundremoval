#pragma once

#include <cstdint>
#include <immintrin.h>

namespace ppmatting_bench {

template<int Rows, int Vectors, bool Sparse, bool Planar = false, int Columns = Rows, int ActivationPitch = 0>
[[gnu::target("avx2,fma")]] static void multiply(const float *activation, const uint16_t *indices, int count,
                                          const float *weights, const float *bias, float *result,
                                          int stride, int row_stride = 0)
{
    __m256 accumulators[Rows][Vectors];
    for (auto &row : accumulators)
        for (auto &vector : row)
            vector = _mm256_setzero_ps();

    for (int i = 0; i < count; ++i) {
        const int channel = Sparse ? indices[i] : i;
        __m256 coefficients[Vectors];
        for (int v = 0; v < Vectors; ++v)
            coefficients[v] = _mm256_loadu_ps(weights + channel * Vectors * 8 + v * 8);
        for (int p = 0; p < Rows; ++p) {
            const int offset = ActivationPitch ? p * ActivationPitch + i : i * Rows + p;
            const auto x = _mm256_set1_ps(activation[offset]);
            for (int v = 0; v < Vectors; ++v)
                accumulators[p][v] = _mm256_fmadd_ps(x, coefficients[v], accumulators[p][v]);
        }
    }

    for (int v = 0; v < Vectors; ++v) {
        const auto offset = _mm256_loadu_ps(bias + v * 8);
        __m256 scaled[Rows];
        for (int p = 0; p < Rows; ++p)
            scaled[p] = _mm256_max_ps(_mm256_add_ps(accumulators[p][v], offset), _mm256_setzero_ps());
        if constexpr (Planar) {
            static_assert(Rows == 4);
            auto a = _mm256_castps256_ps128(scaled[0]);
            auto b = _mm256_castps256_ps128(scaled[1]);
            auto c = _mm256_castps256_ps128(scaled[2]);
            auto d = _mm256_castps256_ps128(scaled[3]);
            _MM_TRANSPOSE4_PS(a, b, c, d);
            auto *channel = result + v * 8 * stride;
            _mm_storeu_ps(channel, a);
            _mm_storeu_ps(channel + stride, b);
            _mm_storeu_ps(channel + 2 * stride, c);
            _mm_storeu_ps(channel + 3 * stride, d);
            a = _mm256_extractf128_ps(scaled[0], 1);
            b = _mm256_extractf128_ps(scaled[1], 1);
            c = _mm256_extractf128_ps(scaled[2], 1);
            d = _mm256_extractf128_ps(scaled[3], 1);
            _MM_TRANSPOSE4_PS(a, b, c, d);
            _mm_storeu_ps(channel + 4 * stride, a);
            _mm_storeu_ps(channel + 5 * stride, b);
            _mm_storeu_ps(channel + 6 * stride, c);
            _mm_storeu_ps(channel + 7 * stride, d);
        } else {
            for (int p = 0; p < Rows; ++p) {
                const int offset = (p / Columns) * row_stride + (p % Columns) * stride;
                _mm256_storeu_ps(result + offset + v * 8, scaled[p]);
            }
        }
    }
}

} // namespace ppmatting_bench
