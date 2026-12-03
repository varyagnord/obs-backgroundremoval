#pragma once

#include "compact-pack.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <immintrin.h>

namespace cache_grid {
constexpr int positions = 4;
constexpr int max_channels = 1024;
constexpr int panel_size = 16;

[[gnu::target("avx2,fma")]] static int pack(const float *const (&rows)[4], int inputs,
                                            float *values, uint16_t *indices)
{
    const auto magnitude = _mm256_set1_epi32(0x7fffffff);
    const auto zero = _mm256_setzero_si256();
    int count = 0;
    for (int first = 0; first < inputs; first += 8) {
        const auto *a = rows[0] + first;
        const auto *b = rows[1] + first;
        const auto *c = rows[2] + first;
        const auto *d = rows[3] + first;
        const auto combined = _mm256_or_ps(_mm256_or_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)),
                                            _mm256_or_ps(_mm256_loadu_ps(c), _mm256_loadu_ps(d)));
        const auto positive = _mm256_and_si256(_mm256_castps_si256(combined), magnitude);
        const auto empty = _mm256_cmpeq_epi32(positive, zero);
        unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(empty))) ^ 255;
        while (mask) {
            const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
            mask &= mask - 1;
            indices[count] = static_cast<uint16_t>(first + lane);
            _mm_store_ps(values + 4 * count, _mm_setr_ps(a[lane], b[lane], c[lane], d[lane]));
            ++count;
        }
    }
    return count;
}

template<Packing Format = Packing::WideTable>
[[gnu::target("avx2,fma,popcnt")]] inline int pack_compact(const float *const (&rows)[4], int inputs,
                                                        float *values, uint16_t *indices)
{
    const auto magnitude = _mm256_set1_epi32(0x7fffffff);
    const auto zero = _mm256_setzero_si256();
    int count = 0;
    for (int first = 0; first < inputs; first += 8) {
        const auto a = _mm256_loadu_ps(rows[0] + first);
        const auto b = _mm256_loadu_ps(rows[1] + first);
        const auto c = _mm256_loadu_ps(rows[2] + first);
        const auto d = _mm256_loadu_ps(rows[3] + first);
        const auto combined = _mm256_or_ps(_mm256_or_ps(a, b), _mm256_or_ps(c, d));
        const auto positive = _mm256_and_si256(_mm256_castps_si256(combined), magnitude);
        const auto empty = _mm256_cmpeq_epi32(positive, zero);
        const auto mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(empty))) ^ 255;
        if (!mask) continue;

        // Up to seven unused positions are overwritten by the next group. The
        // eight-position store always fits because count <= first.
        store_compact_channels<Format>(a, b, c, d, mask, first, values + count * positions, indices + count);
        count += std::popcount(mask);
    }
    return count;
}

template<int Columns, int Vectors>
[[gnu::target("avx2,fma"), gnu::noinline]] static void calculate(
    const float *activation, const uint16_t *indices, int count,
    const float *weights, const float *bias, float *result, int out_channels, int row_stride)
{
    __m256 accumulators[positions][Vectors];
    for (auto &row : accumulators)
        for (auto &vector : row)
            vector = _mm256_setzero_ps();

    for (int i = 0; i < count; ++i) {
        __m256 coefficients[Vectors];
        for (int v = 0; v < Vectors; ++v)
            coefficients[v] = _mm256_loadu_ps(weights + (indices[i] * Vectors + v) * 8);
        for (int p = 0; p < positions; ++p) {
            const auto x = _mm256_set1_ps(activation[i * positions + p]);
            for (int v = 0; v < Vectors; ++v)
                accumulators[p][v] = _mm256_fmadd_ps(x, coefficients[v], accumulators[p][v]);
        }
    }

    for (int v = 0; v < Vectors; ++v) {
        const auto offset = _mm256_loadu_ps(bias + v * 8);
        for (int p = 0; p < positions; ++p)
            _mm256_storeu_ps(result + (p / Columns) * row_stride + (p % Columns) * out_channels + v * 8,
                _mm256_max_ps(_mm256_add_ps(accumulators[p][v], offset), _mm256_setzero_ps()));
    }
}

struct ThreeVectors {
    __m256 first, second, third;

    [[gnu::target("avx2,fma"), gnu::always_inline]] void accumulate(const float *activation, ThreeVectors weight)
    {
        const auto scale = _mm256_broadcast_ss(activation);
        first = _mm256_fmadd_ps(scale, weight.first, first);
        second = _mm256_fmadd_ps(scale, weight.second, second);
        third = _mm256_fmadd_ps(scale, weight.third, third);
    }

    [[gnu::target("avx2,fma"), gnu::always_inline]] void store(ThreeVectors bias, float *output) const
    {
        const auto zero = _mm256_setzero_ps();
        _mm256_storeu_ps(output, _mm256_max_ps(_mm256_add_ps(first, bias.first), zero));
        _mm256_storeu_ps(output + 8, _mm256_max_ps(_mm256_add_ps(second, bias.second), zero));
        _mm256_storeu_ps(output + 16, _mm256_max_ps(_mm256_add_ps(third, bias.third), zero));
    }
};

template<bool Precomputed>
[[gnu::target("avx2,fma"), gnu::noinline]] static void calculate24(
    const float *activation, const uint16_t *indices, int count,
    const float *weights, const float *bias, float *result, int out_channels, int row_stride)
{
    const auto zero = _mm256_setzero_ps();
    ThreeVectors top_left{zero, zero, zero}, top_right{zero, zero, zero};
    ThreeVectors bottom_left{zero, zero, zero}, bottom_right{zero, zero, zero};
    for (int i = 0; i < count; ++i) {
        const auto *base = weights + (Precomputed ? indices[i] : 24 * indices[i]);
        const ThreeVectors weight{_mm256_loadu_ps(base), _mm256_loadu_ps(base + 8), _mm256_loadu_ps(base + 16)};
        const auto *input = activation + i * positions;
        top_left.accumulate(input, weight);
        top_right.accumulate(input + 1, weight);
        bottom_left.accumulate(input + 2, weight);
        bottom_right.accumulate(input + 3, weight);
    }

    const ThreeVectors offset{_mm256_loadu_ps(bias), _mm256_loadu_ps(bias + 8), _mm256_loadu_ps(bias + 16)};
    top_left.store(offset, result);
    top_right.store(offset, result + out_channels);
    bottom_left.store(offset, result + row_stride);
    bottom_right.store(offset, result + row_stride + out_channels);
}

[[gnu::target("avx2")]] inline void weight_offsets(const uint16_t *indices, uint16_t *offsets, int count)
{
    const auto scale = _mm256_set1_epi16(24);
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        const auto input = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(indices + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(offsets + i), _mm256_mullo_epi16(input, scale));
    }
    for (; i < count; ++i)
        offsets[i] = static_cast<uint16_t>(indices[i] * 24);
}

template<int Columns, bool KeepAccumulators = false, bool Precomputed = false, Packing Format = Packing::Scalar>
[[gnu::target("avx2,fma")]] static void evaluate(
    const float *source, const float *weights, const float *bias, float *result,
    int first, int end, int width, int inputs, int outputs)
{
    constexpr int rows = positions / Columns;
    const int groups_per_row = width / Columns;
    const int values_stride = positions * inputs;
    alignas(64) float activations[panel_size * positions * max_channels];
    uint16_t indices[panel_size * max_channels];
    uint16_t offsets[Precomputed ? panel_size * max_channels : 1];
    int counts[panel_size], pixels[panel_size];
    constexpr int block = 24;
    for (int base = first; base < end; base += panel_size) {
        const int tiles = std::min(panel_size, end - base);
        for (int t = 0; t < tiles; ++t) {
            const int tile = base + t;
            const int y = tile / groups_per_row * rows, x = tile % groups_per_row * Columns;
            const int pixel = y * width + x;
            pixels[t] = pixel;
            const float *input[4];
            for (int p = 0; p < 4; ++p)
                input[p] = source + (pixel + (p / Columns) * width + (p % Columns)) * inputs;
            constexpr auto packing = Format == Packing::Scalar ? pack : pack_compact<Format>;
            counts[t] = packing(input, inputs, activations + t * values_stride, indices + t * inputs);
            if constexpr (Precomputed)
                weight_offsets(indices + t * inputs, offsets + t * inputs, counts[t]);
        }

        for (int c = 0; c < outputs; c += block) {
            const auto *packed = weights + c * inputs;
            const int remain = outputs - c;
            for (int t = 0; t < tiles; ++t) {
                const auto *values = activations + t * values_stride;
                const auto *ix = indices + t * inputs;
                auto *dest = result + pixels[t] * outputs + c;
                if (remain >= block) {
                    if constexpr (KeepAccumulators) {
                        static_assert(Columns == 2);
                        const auto *weight_index = Precomputed ? offsets + t * inputs : ix;
                        calculate24<Precomputed>(values, weight_index, counts[t], packed, bias + c, dest,
                                                 outputs, width * outputs);
                    } else {
                        calculate<Columns, 3>(values, ix, counts[t], packed, bias + c, dest, outputs, width * outputs);
                    }
                } else if (remain == 16)
                    calculate<Columns, 2>(values, ix, counts[t], packed, bias + c, dest, outputs, width * outputs);
                else
                    calculate<Columns, 1>(values, ix, counts[t], packed, bias + c, dest, outputs, width * outputs);
            }
        }
    }
}

} // namespace cache_grid
