#include "fma-tile.hpp"
#include "pack-four.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {
constexpr int max_input_channels = 1024;

using ppmatting_bench::multiply;

using ppmatting_bench::pack_four;

template<int Rows, int Vectors, bool Sparse, bool VectorPack = false, bool Planar = false>
[[gnu::target("avx2,fma")]] void pointwise(const float *input, const float *weights, const float *bias,
                                           float *output, int pixels, int inputs, int outputs, int plane = 0)
{
    constexpr int block = 8 * Vectors;
    alignas(32) float activation[max_input_channels * Rows];
    uint16_t indices[max_input_channels];
    for (int pixel = 0; pixel < pixels; pixel += Rows) {
        const auto *tile = input + pixel * inputs;
        int count = 0;
        if constexpr (Sparse && VectorPack) {
            count = pack_four(tile, inputs, activation, indices);
        } else {
            for (int i = 0; i < inputs; ++i) {
                if constexpr (Sparse) {
                    bool all_zero = true;
                    for (int p = 0; p < Rows; ++p)
                        all_zero &= tile[p * inputs + i] == 0;
                    if (all_zero)
                        continue;
                    indices[count] = static_cast<uint16_t>(i);
                }
                for (int p = 0; p < Rows; ++p)
                    activation[count * Rows + p] = tile[p * inputs + i];
                ++count;
            }
        }
        auto *result = output + (Planar ? pixel : pixel * outputs);
        const int stride = Planar ? plane : outputs;
        int channel = 0;
        for (; channel + block <= outputs; channel += block)
            multiply<Rows, Vectors, Sparse, Planar>(activation, indices, count, weights + channel * inputs,
                                             bias + channel, result + (Planar ? channel * plane : channel), stride);
        const int tail = outputs - channel;
        // The three profiled shapes have output channels divisible by 32.
        if constexpr (Vectors == 3) {
            if (tail == 16)
                multiply<Rows, 2, Sparse, Planar>(activation, indices, count, weights + channel * inputs,
                                           bias + channel, result + (Planar ? channel * plane : channel), stride);
            if (tail == 8)
                multiply<Rows, 1, Sparse, Planar>(activation, indices, count, weights + channel * inputs,
                                           bias + channel, result + (Planar ? channel * plane : channel), stride);
        }
        if constexpr (Vectors == 6 || Vectors == 12) {
            if (tail == 32)
                multiply<Rows, 4, Sparse, Planar>(activation, indices, count, weights + channel * inputs,
                                           bias + channel, result + (Planar ? channel * plane : channel), stride);
            if (tail == 64)
                multiply<Rows, 8, Sparse, Planar>(activation, indices, count, weights + channel * inputs,
                                           bias + channel, result + (Planar ? channel * plane : channel), stride);
        }
    }
}

template<int Tiles, int Vectors, bool Sparse>
[[gnu::target("avx2,fma")]] void panel(const float *input, const float *weights, const float *bias,
                                       float *output, int pixels, int inputs, int outputs)
{
    constexpr int block = 8 * Vectors;
    constexpr int positions = 4;
    alignas(32) float activations[Tiles][max_input_channels * positions];
    uint16_t indices[Tiles][max_input_channels];
    int counts[Tiles];
    for (int first = 0; first < pixels; first += Tiles * positions) {
        const int tiles = std::min(Tiles, (pixels - first) / positions);
        for (int tile = 0; tile < tiles; ++tile) {
            const auto *source = input + (first + tile * positions) * inputs;
            if constexpr (Sparse) {
                counts[tile] = pack_four(source, inputs, activations[tile], indices[tile]);
            } else {
                counts[tile] = inputs;
                for (int channel = 0; channel < inputs; ++channel)
                    for (int p = 0; p < positions; ++p)
                        activations[tile][channel * positions + p] = source[p * inputs + channel];
            }
        }
        // Reuse a single packed weight panel across neighboring pixel tiles.
        for (int channel = 0; channel < outputs; channel += block)
            for (int tile = 0; tile < tiles; ++tile) {
                const auto *coefficients = weights + channel * inputs;
                auto *result = output + (first + tile * positions) * outputs + channel;
                const int tail = outputs - channel;
                if (tail >= block)
                    multiply<positions, Vectors, Sparse>(activations[tile], indices[tile], counts[tile],
                                                          coefficients, bias + channel, result, outputs);
                else if (tail == 16)
                    multiply<positions, 2, Sparse>(activations[tile], indices[tile], counts[tile],
                                                    coefficients, bias + channel, result, outputs);
                else
                    multiply<positions, 1, Sparse>(activations[tile], indices[tile], counts[tile],
                                                    coefficients, bias + channel, result, outputs);
            }
    }
}

template<bool Sparse>
void dispatch(const float *input, const float *weights, const float *bias, float *output,
              int pixels, int inputs, int outputs, int tile)
{
    switch (tile) {
    case 0: pointwise<4, 3, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 1: pointwise<2, 6, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 2: pointwise<2, 4, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 3: pointwise<1, 12, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 4: pointwise<8, 1, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 5: pointwise<7, 2, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 6: pointwise<4, 3, Sparse, true>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 7: panel<4, 3, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 8: panel<8, 3, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    case 9: panel<16, 3, Sparse>(input, weights, bias, output, pixels, inputs, outputs); break;
    }
}
} // namespace

extern "C" bool run_pointwise(const float *input, const float *weights, const float *bias,
                             float *output, int pixels, int inputs, int outputs, bool sparse, int tile)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        pixels <= 0 || pixels % 8 || inputs <= 0 || inputs > max_input_channels ||
        outputs <= 0 || outputs % 32 || tile < 0 || tile > 9 || (tile == 5 && pixels % 7) ||
        (tile >= 6 && inputs % 8))
        return false;
    if (sparse)
        dispatch<true>(input, weights, bias, output, pixels, inputs, outputs, tile);
    else
        dispatch<false>(input, weights, bias, output, pixels, inputs, outputs, tile);
    return true;
}


extern "C" bool run_pointwise_planar(const float *input, const float *weights, const float *bias, float *output,
                                    int pixels, int channels, int plane)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        pixels <= 0 || pixels % 4 || (channels != 256 && channels != 512) || plane < pixels)
        return false;
    pointwise<4, 3, true, true, true>(input, weights, bias, output, pixels, channels, channels, plane);
    return true;
}
