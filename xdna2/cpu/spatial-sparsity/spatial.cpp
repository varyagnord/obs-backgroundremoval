#include "../activation-sparsity/fma-tile.hpp"
#include "../weight-locality/compact-pack.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace {
constexpr int positions = 4;
constexpr int max_coefficients = 9 * 256;

[[gnu::target("avx2,fma")]] inline unsigned active(__m256 a, __m256 b, __m256 c, __m256 d)
{
    const auto joined = _mm256_or_ps(_mm256_or_ps(a, b), _mm256_or_ps(c, d));
    const auto magnitude = _mm256_and_si256(_mm256_castps_si256(joined), _mm256_set1_epi32(0x7fffffff));
    const auto zero = _mm256_cmpeq_epi32(magnitude, _mm256_setzero_si256());
    return static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(zero))) ^ 255;
}

[[gnu::target("avx2,fma")]] inline uint32_t pixel_activity(const float *pixels)
{
    uint32_t bits = 0;
    for (int c = 0; c < 32; c += 8) {
        const auto values = _mm256_castps_si256(_mm256_loadu_ps(pixels + c));
        const auto positive = _mm256_and_si256(values, _mm256_set1_epi32(0x7fffffff));
        const auto zero = _mm256_cmpeq_epi32(positive, _mm256_setzero_si256());
        bits |= (static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(zero))) ^ 255) << c;
    }
    return bits;
}

constexpr auto make_offsets()
{
    std::array<uint32_t, 256> table{};
    for (unsigned mask = 0; mask < table.size(); ++mask) {
        unsigned count = 0;
        for (unsigned lane = 0; lane < 8; ++lane) {
            table[mask] |= count << (4 * lane);
            count += (mask >> lane) & 1;
        }
    }
    return table;
}
constexpr auto offsets = make_offsets();

struct Tile {
    alignas(32) float activation[(max_coefficients + 1) * positions];
    uint16_t indices[max_coefficients + 1];
    int count, first_pixel;
};

template<int Format>
int tile_start(int pixel, int width)
{
    if constexpr (Format == 5) {
        const int group = pixel / positions;
        const int columns = width / 2;
        return (group / columns) * 2 * width + (group % columns) * 2;
    } else {
        return pixel;
    }
}

template<int Format>
[[gnu::target("avx2,fma")]] inline void compact(Tile &tile, int &count, int index, unsigned mask,
                                               __m256 a, __m256 b, __m256 c, __m256 d)
{
    auto e0 = _mm256_castps256_ps128(a), e1 = _mm256_castps256_ps128(b);
    auto e2 = _mm256_castps256_ps128(c), e3 = _mm256_castps256_ps128(d);
    auto e4 = _mm256_extractf128_ps(a, 1), e5 = _mm256_extractf128_ps(b, 1);
    auto e6 = _mm256_extractf128_ps(c, 1), e7 = _mm256_extractf128_ps(d, 1);
    _MM_TRANSPOSE4_PS(e0, e1, e2, e3);
    _MM_TRANSPOSE4_PS(e4, e5, e6, e7);
    const __m128 lanes[]{e0, e1, e2, e3, e4, e5, e6, e7};
    if constexpr (Format == 1) {
        while (mask) {
            const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
            mask &= mask - 1;
            tile.indices[count] = static_cast<uint16_t>(index + lane);
            _mm_store_ps(tile.activation + positions * count, lanes[lane]);
            ++count;
        }
    } else {
        const auto prefix = offsets[mask];
        for (int lane = 0; lane < 8; ++lane) {
            const int output = count + static_cast<int>((prefix >> (lane * 4)) & 15);
            tile.indices[output] = static_cast<uint16_t>(index + lane);
            _mm_store_ps(tile.activation + positions * output, lanes[lane]);
        }
        count += __builtin_popcount(mask);
    }
}

template<bool Sparse, int Format>
[[gnu::target("avx2,fma")]] void pack(Tile &tile, const float *input, int h, int w, int channels,
                                     int ow, int stride, int pixel, const uint32_t *activity)
{
    alignas(32) static constexpr float padding[max_coefficients / 9]{};
    int ys[positions], xs[positions];
    const int start = tile_start<Format>(pixel, ow);
    tile.first_pixel = start;
    const int row = start / ow, col = start % ow;
    for (int p = 0; p < positions; ++p) {
        if constexpr (Format == 5) {
            ys[p] = (row + p / 2) * stride - 1;
            xs[p] = (col + p % 2) * stride - 1;
        } else {
            const bool next = col + p >= ow;
            ys[p] = (row + next) * stride - 1;
            xs[p] = (col + p - (next ? ow : 0)) * stride - 1;
        }
    }
    int count = 0;
    for (int dy = 0; dy < 3; ++dy)
        for (int dx = 0; dx < 3; ++dx) {
            const float *source[positions];
            uint32_t combined = 0;
            for (int p = 0; p < positions; ++p) {
                const int y = ys[p] + dy, x = xs[p] + dx;
                if (static_cast<unsigned>(y) < static_cast<unsigned>(h) &&
                    static_cast<unsigned>(x) < static_cast<unsigned>(w)) {
                    const int index = y * w + x;
                    source[p] = input + index * channels;
                    if constexpr (Format == 3)
                        combined |= activity[index];
                } else {
                    source[p] = padding;
                }
            }
            const auto [a, b, c, d] = source;
            const int base = (dy * 3 + dx) * channels;
            if constexpr (Format == 3) {
                while (combined) {
                    const unsigned lane = static_cast<unsigned>(__builtin_ctz(combined));
                    combined &= combined - 1;
                    tile.indices[count] = static_cast<uint16_t>(base + lane);
                    _mm_store_ps(tile.activation + positions * count,
                                 _mm_setr_ps(a[lane], b[lane], c[lane], d[lane]));
                    ++count;
                }
                continue;
            }
            for (int channel = 0; channel < channels; channel += 8) {
                const auto va = _mm256_loadu_ps(a + channel), vb = _mm256_loadu_ps(b + channel);
                const auto vc = _mm256_loadu_ps(c + channel), vd = _mm256_loadu_ps(d + channel);
                unsigned mask = Sparse ? active(va, vb, vc, vd) : 255;
                if constexpr (Format == 4 || Format == 5) {
                    if (mask) {
                        // Packed entries never outnumber the channels already visited, so the
                        // full eight-channel store fits even for the final kernel position.
                        cache_grid::store_compact_channels<cache_grid::Packing::WideTable>(
                            va, vb, vc, vd, mask, base + channel,
                            tile.activation + positions * count, tile.indices + count);
                        count += std::popcount(mask);
                    }
                    continue;
                } else if constexpr (Format != 0) {
                    if (mask)
                        compact<Format>(tile, count, base + channel, mask, va, vb, vc, vd);
                    continue;
                }
                while (mask) {
                    const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
                    mask &= mask - 1;
                    const int index = channel + static_cast<int>(lane);
                    tile.indices[count] = static_cast<uint16_t>(base + index);
                    _mm_store_ps(tile.activation + positions * count,
                                 _mm_setr_ps(a[index], b[index], c[index], d[index]));
                    ++count;
                }
            }
        }
    tile.count = count;
}

template<int Format, int Vectors, bool Sparse>
[[gnu::target("avx2,fma"), gnu::always_inline]] inline void project(
    const Tile &tile, const float *weights, const float *bias, float *result, int outputs, int width)
{
    if constexpr (Format == 5) {
        static_assert(Sparse);
        ppmatting_bench::multiply<positions, Vectors, Sparse, false, 2>(
            tile.activation, tile.indices, tile.count, weights, bias, result, outputs, width * outputs);
    } else {
        (void)width;
        ppmatting_bench::multiply<positions, Vectors, Sparse>(
            tile.activation, tile.indices, tile.count, weights, bias, result, outputs);
    }
}

template<int Panel, bool Sparse, int Format, int Vectors>
[[gnu::target("avx2,fma")]] void convolve(const float *input, const float *weights, const float *bias,
                                         float *output, int h, int w, int channels, int outputs, int stride,
                                         int first, int end)
{
    constexpr int block = Vectors * 8;
    Tile tiles[Panel];
    const int ow = (w + stride - 1) / stride;
    const int coefficients = channels * 9;
    std::array<uint32_t, Format == 3 ? 128 * 224 : 0> activity;
    if constexpr (Format == 3) {
        const int lo = std::max(0, first / ow * stride - 1);
        const int hi = std::min(h, (end - 1) / ow * stride + 2);
        for (int index = lo * w; index < hi * w; ++index)
            activity[index] = pixel_activity(input + index * channels);
    }
    for (int pixel = first; pixel < end; pixel += Panel * positions) {
        const int count = std::min(Panel, (end - pixel) / positions);
        for (int i = 0; i < count; ++i)
            pack<Sparse, Format>(tiles[i], input, h, w, channels, ow, stride, pixel + i * positions, activity.data());
        for (int begin = 0; begin < outputs; begin += block) {
            const auto *packed = weights + begin * coefficients;
            const int remaining = outputs - begin;
            for (int i = 0; i < count; ++i) {
                const auto &tile = tiles[i];
                auto *result = output + tile.first_pixel * outputs + begin;
                if (remaining >= block)
                    project<Format, Vectors, Sparse>(tile, packed, bias + begin, result, outputs, ow);
                else if (remaining == 24)
                    project<Format, 3, Sparse>(tile, packed, bias + begin, result, outputs, ow);
                else if (remaining == 16)
                    project<Format, 2, Sparse>(tile, packed, bias + begin, result, outputs, ow);
                else
                    project<Format, 1, Sparse>(tile, packed, bias + begin, result, outputs, ow);
            }
        }
    }
}

template<bool Sparse, int Format, int Vectors>
void dispatch(const float *input, const float *weights, const float *bias, float *output,
              int h, int w, int channels, int outputs, int stride, int first, int end, int panel)
{
    if (panel == 4)
        convolve<4, Sparse, Format, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end);
    else if (panel == 8)
        convolve<8, Sparse, Format, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end);
    else
        convolve<16, Sparse, Format, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end);
}
template<int Vectors>
void choose(const float *input, const float *weights, const float *bias, float *output,
            int h, int w, int channels, int outputs, int stride, int first, int end,
            int panel, bool sparse, int format)
{
    if (!sparse)
        dispatch<false, 0, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel);
    else if (format == 1)
        dispatch<true, 1, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel);
    else if (format == 2)
        dispatch<true, 2, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel);
    else if (format == 3)
        dispatch<true, 3, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel);
    else if (format == 4)
        dispatch<true, 4, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel);
    else if (format == 5)
        dispatch<true, 5, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel);
    else
        dispatch<true, 0, Vectors>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel);
}
} // namespace

extern "C" bool run_spatial(const float *input, const float *weights, const float *bias, float *output,
                            int h, int w, int channels, int outputs, int stride,
                            int first, int end, int panel, bool sparse, int format, int block)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        (stride != 1 && stride != 2) || h <= 0 || h > 256 || w < 4 * stride || w > 448)
        return false;
    const int oh = (h + stride - 1) / stride, ow = (w + stride - 1) / stride;
    if (channels <= 0 || channels > 256 || channels % 8 || outputs <= 0 || outputs > 128 || outputs % 8 ||
        first < 0 || end <= first || first % positions || end % positions || end > oh * ow ||
        (panel != 4 && panel != 8 && panel != 16) || format < 0 || format > 5 ||
        (format >= 4 && !__builtin_cpu_supports("popcnt")) ||
        (format == 5 && (oh % 2 || ow % 2)) ||
        (format == 3 && (channels != 32 || h != 128 || w != 224 || stride != 2)) ||
        (block != 16 && block != 24 && block != 32))
        return false;
    if (block == 16)
        choose<2>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel, sparse, format);
    else if (block == 24)
        choose<3>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel, sparse, format);
    else
        choose<4>(input, weights, bias, output, h, w, channels, outputs, stride, first, end, panel, sparse, format);
    return true;
}
