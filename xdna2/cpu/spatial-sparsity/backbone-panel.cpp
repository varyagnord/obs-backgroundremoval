#include "../activation-sparsity/fma-tile.hpp"
#include "../weight-locality/compact-pack.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

constexpr int outputs = 64;
#ifdef PP_STEM_PANEL_BATCH
constexpr int stem_batch = PP_STEM_PANEL_BATCH;
#else
constexpr int stem_batch = 6;
#endif
static_assert(stem_batch > 0);

template<int Height, int Width, int Channels, int Stride, bool Sparse, int Pixels, int Outputs = outputs>
struct Panel {
    static constexpr int rows = Height / Stride, columns = Width / Stride;
    static constexpr int coefficients = 9 * Channels, size = rows * columns;

    struct Tile {
        alignas(32) float values[Pixels * coefficients];
        uint16_t indices[coefficients];
        int count;
        int pixels;
    };

    [[gnu::target("avx2,fma,popcnt")]] static void pack(Tile &tile, const float *input, int first, int end)
    {
        alignas(32) static constexpr float padding[Channels]{};
        const int valid = std::min(Pixels, end - first);
        tile.pixels = valid;
        int y[Pixels], x[Pixels];
        for (int p = 0; p < Pixels; ++p) {
            y[p] = (first + p) / columns * Stride - 1;
            x[p] = (first + p) % columns * Stride - 1;
        }
        int count = 0;
        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                const float *source[Pixels];
                for (int p = 0; p < Pixels; ++p) {
                    const int row = y[p] + ky, col = x[p] + kx;
                    source[p] = p < valid && row >= 0 && row < Height && col >= 0 && col < Width
                        ? input + (row * Width + col) * Channels : padding;
                }
                if constexpr (!Sparse) {
                    for (int p = 0; p < Pixels; ++p)
                        std::memcpy(tile.values + p * coefficients + count, source[p], Channels * sizeof(float));
                    count += Channels;
                } else {
                    for (int c = 0; c < Channels; c += 8) {
                        __m256 lanes[Pixels];
                        auto combined = _mm256_setzero_ps();
                        for (int p = 0; p < Pixels; ++p) {
                            lanes[p] = _mm256_loadu_ps(source[p] + c);
                            combined = _mm256_or_ps(combined, lanes[p]);
                        }
                        const auto bits = _mm256_and_si256(_mm256_castps_si256(combined), _mm256_set1_epi32(0x7fffffff));
                        const auto zero = _mm256_cmpeq_epi32(bits, _mm256_setzero_si256());
                        const unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(zero))) ^ 255;
                        if (!mask)
                            continue;
                        const auto *selected = reinterpret_cast<const __m256i *>(cache_grid::compact_lanes<int>[mask].data());
                        const auto order = _mm256_load_si256(selected);
                        for (int p = 0; p < Pixels; ++p)
                            _mm256_storeu_ps(tile.values + p * coefficients + count, _mm256_permutevar8x32_ps(lanes[p], order));
                        const auto index = _mm256_add_epi32(order, _mm256_set1_epi32((ky * 3 + kx) * Channels + c));
                        const auto u16 = _mm_packus_epi32(_mm256_castsi256_si128(index), _mm256_extracti128_si256(index, 1));
                        _mm_storeu_si128(reinterpret_cast<__m128i *>(tile.indices + count), u16);
                        count += static_cast<int>(__builtin_popcount(mask));
                    }
                }
            }
        }
        tile.count = count;
    }

    template<int Vectors, int Batch>
    [[gnu::target("avx2,fma,popcnt")]] static void run(const float *input, const float *weights, const float *bias,
                                                      float *output, int first, int end)
    {
        constexpr int block = Vectors * 8;
        static_assert(Outputs % block == 0);
        Tile tiles[Batch];
        for (int pixel = first; pixel < end; pixel += Batch * Pixels) {
            const int tiles_used = std::min(Batch, (end - pixel + Pixels - 1) / Pixels);
            for (int i = 0; i < tiles_used; ++i)
                pack(tiles[i], input, pixel + i * Pixels, end);
            for (int begin = 0; begin < Outputs; begin += block) {
                const auto *packed = weights + begin * coefficients;
                for (int i = 0; i < tiles_used; ++i) {
                    const Tile &tile = tiles[i];
                    auto *destination = output + (pixel + i * Pixels) * Outputs + begin;
                    alignas(32) float tail[Pixels * Outputs];
                    auto *result = tile.pixels == Pixels ? destination : tail;
                    ppmatting_bench::multiply<Pixels, Vectors, Sparse, false, Pixels, coefficients>(
                        tile.values, tile.indices, tile.count, packed, bias + begin, result, Outputs);
                    if (result == tail) {
                        for (int p = 0; p < tile.pixels; ++p)
                            std::memcpy(destination + p * Outputs, tail + p * Outputs, block * sizeof(float));
                    }
                }
            }
        }
    }
};

#ifndef PP_SPARSE_STEM_PANEL
constexpr int dense_h = 32, dense_w = 56, dense_channels = 128, dense_block = 16;

template<int Pixels, bool Border>
[[gnu::target("avx2,fma")]] void direct_tile(const float *input, const float *weights, const float *bias,
                                            float *output, int y, int x)
{
    alignas(32) static constexpr float padding[dense_channels]{};
    __m256 sums[Pixels][2];
    for (auto &row : sums)
        for (auto &value : row)
            value = _mm256_setzero_ps();
    for (int dy = 0; dy < 3; ++dy) {
        const int iy = y + dy - 1;
        if constexpr (Border) {
            if (iy < 0 || iy >= dense_h)
                continue;
        }
        for (int dx = 0; dx < 3; ++dx) {
            const int ix = x + dx - 1;
            const float *sources[Pixels];
            for (int p = 0; p < Pixels; ++p) {
                if constexpr (Border) {
                    if (ix + p < 0 || ix + p >= dense_w) {
                        sources[p] = padding;
                        continue;
                    }
                }
                sources[p] = input + (iy * dense_w + ix + p) * dense_channels;
            }
            const auto *tap = weights + (dy * 3 + dx) * dense_channels * dense_block;
            for (int c = 0; c < dense_channels; ++c) {
                const auto filter0 = _mm256_loadu_ps(tap + c * dense_block);
                const auto filter1 = _mm256_loadu_ps(tap + c * dense_block + 8);
                for (int p = 0; p < Pixels; ++p) {
                    const auto value = _mm256_broadcast_ss(sources[p] + c);
                    sums[p][0] = _mm256_fmadd_ps(value, filter0, sums[p][0]);
                    sums[p][1] = _mm256_fmadd_ps(value, filter1, sums[p][1]);
                }
            }
        }
    }
    const auto bias0 = _mm256_loadu_ps(bias), bias1 = _mm256_loadu_ps(bias + 8);
    const auto zero = _mm256_setzero_ps();
    for (int p = 0; p < Pixels; ++p) {
        _mm256_storeu_ps(output + p * outputs, _mm256_max_ps(_mm256_add_ps(sums[p][0], bias0), zero));
        _mm256_storeu_ps(output + p * outputs + 8, _mm256_max_ps(_mm256_add_ps(sums[p][1], bias1), zero));
    }
}

template<int Pixels>
void direct_dense(const float *input, const float *weights, const float *bias, float *output, int first, int end)
{
    for (int begin = 0; begin < outputs; begin += dense_block) {
        const auto *packed = weights + begin * 9 * dense_channels;
        for (int y = first / dense_w; y < end / dense_w; ++y) {
            auto *row = output + y * dense_w * outputs + begin;
            for (int x = 0; x + Pixels <= dense_w; x += Pixels) {
                auto *destination = row + x * outputs;
                if (y == 0 || y + 1 == dense_h || x == 0 || x + Pixels == dense_w)
                    direct_tile<Pixels, true>(input, packed, bias + begin, destination, y, x);
                else
                    direct_tile<Pixels, false>(input, packed, bias + begin, destination, y, x);
            }
            constexpr int tail = dense_w % Pixels;
            if constexpr (tail != 0)
                direct_tile<tail, true>(input, packed, bias + begin, row + (dense_w - tail) * outputs, y, dense_w - tail);
        }
    }
}

template<int Pixels, bool Shared = false>
[[gnu::target("avx2,fma,popcnt")]] void direct_head(const float *input, const float *weights, const float *bias,
                                                  float *output, int first, int end)
{
    constexpr int height = 256, width = 448, channels = 8;
    alignas(32) static constexpr float padding[channels]{};
    const auto offset = _mm256_loadu_ps(bias);
    const auto zero = _mm256_setzero_ps();
    const auto abs_mask = _mm256_set1_epi32(0x7fffffff);
    for (int i = first; i < end; i += Pixels) {
        const int y = i / width, x = i % width;
        __m256 sums[Pixels];
        for (auto &value : sums)
            value = zero;
        for (int dy = 0; dy < 3; ++dy) {
            const int iy = y + dy - 1;
            if (iy < 0 || iy >= height)
                continue;
            const float *window[Pixels + 2];
            for (int p = 0; p < Pixels + 2; ++p) {
                const int ix = x + p - 1;
                window[p] = ix >= 0 && ix < width
                    ? input + (iy * width + ix) * channels : padding;
            }
            auto shared = zero;
            if constexpr (Shared) {
                for (int p = 2; p < Pixels; ++p)
                    shared = _mm256_or_ps(shared, _mm256_loadu_ps(window[p]));
            }
            for (int dx = 0; dx < 3; ++dx) {
                const auto *sources = window + dx;
                auto combined = shared;
                if constexpr (Shared) {
                    constexpr int left_edge[3] = {0, 0, Pixels - 2};
                    constexpr int right_edge[3] = {1, Pixels - 1, Pixels - 1};
                    combined = _mm256_or_ps(combined, _mm256_loadu_ps(sources[left_edge[dx]]));
                    combined = _mm256_or_ps(combined, _mm256_loadu_ps(sources[right_edge[dx]]));
                } else {
                    for (int p = 0; p < Pixels; ++p)
                        combined = _mm256_or_ps(combined, _mm256_loadu_ps(sources[p]));
                }
                const auto magnitude = _mm256_and_si256(_mm256_castps_si256(combined), abs_mask);
                const auto empty = _mm256_cmpeq_epi32(magnitude, _mm256_setzero_si256());
                unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(empty))) ^ 255;
                const auto *tap = weights + (dy * 3 + dx) * channels * channels;
                while (mask) {
                    const unsigned c = static_cast<unsigned>(__builtin_ctz(mask));
                    mask &= mask - 1;
                    const auto filter = _mm256_loadu_ps(tap + c * channels);
                    for (int p = 0; p < Pixels; ++p)
                        sums[p] = _mm256_fmadd_ps(_mm256_broadcast_ss(sources[p] + c), filter, sums[p]);
                }
            }
        }
        for (int p = 0; p < Pixels; ++p)
            _mm256_storeu_ps(output + (i + p) * channels, _mm256_max_ps(_mm256_add_ps(sums[p], offset), zero));
    }
}
#endif

} // namespace

extern "C" bool run_stem_panel(const float *input, const float *weights, const float *bias, float *output,
                               int first, int end)
{
    using Stem = Panel<128, 224, 32, 2, true, 6>;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("popcnt") || first < 0 || first >= end || end > Stem::size)
        return false;
    Stem::run<2, stem_batch>(input, weights, bias, output, first, end);
    return true;
}

#ifndef PP_SPARSE_STEM_PANEL
extern "C" bool run_backbone_panel(const float *input, const float *weights, const float *bias, float *output,
                                   int variant, int first, int end)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("popcnt") || first < 0 || first >= end)
        return false;
    using Stem2 = Panel<128, 224, 32, 2, true, 2>;
    using Stem4 = Panel<128, 224, 32, 2, true, 4>;
    using Stem8 = Panel<128, 224, 32, 2, true, 8>;
    using Dense4 = Panel<32, 56, 128, 1, false, 4>;
    using Dense6 = Panel<32, 56, 128, 1, false, 6>;
    using Head4 = Panel<256, 448, 8, 1, true, 4, 8>;
    using Head6 = Panel<256, 448, 8, 1, true, 6, 8>;
    using Head8 = Panel<256, 448, 8, 1, true, 8, 8>;
    const int size = variant < 4 ? Stem4::size : variant < 8 ? Dense4::size : Head4::size;
    if (end > size)
        return false;
    switch (variant) {
    case 0: Stem2::run<4, 8>(input, weights, bias, output, first, end); break;
    case 1: Stem4::run<2, 8>(input, weights, bias, output, first, end); break;
    case 2: return run_stem_panel(input, weights, bias, output, first, end);
    case 3: Stem8::run<1, 4>(input, weights, bias, output, first, end); break;
    case 4: Dense4::run<2, 8>(input, weights, bias, output, first, end); break;
    case 5: Dense6::run<2, 6>(input, weights, bias, output, first, end); break;
    case 6:
    case 7:
        if (first % dense_w || end % dense_w)
            return false;
        if (variant == 6)
            direct_dense<4>(input, weights, bias, output, first, end);
        else
            direct_dense<6>(input, weights, bias, output, first, end);
        break;
    case 8: Head4::run<1, 8>(input, weights, bias, output, first, end); break;
    case 9: Head6::run<1, 6>(input, weights, bias, output, first, end); break;
    case 10: Head8::run<1, 4>(input, weights, bias, output, first, end); break;
    case 11:
        if (first % 4 || end % 4)
            return false;
        direct_head<4>(input, weights, bias, output, first, end);
        break;
    case 12:
    case 13:
        if (first % 8 || end % 8)
            return false;
        if (variant == 12)
            direct_head<8>(input, weights, bias, output, first, end);
        else
            direct_head<8, true>(input, weights, bias, output, first, end);
        break;
    default: return false;
    }
    return true;
}
#endif
