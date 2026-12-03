#include "projection-simd.hpp"
#include "tail-conv.hpp"
#include "../output-sigmoid/kernel-avx2.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <cstring>
#include <type_traits>

namespace matte_output {
namespace {

constexpr int width = tail_width, height = tail_height, channels = tail_channels;
constexpr int tile_width = tail_tile_width, tile_height = tail_tile_height;
constexpr int pitch = tile_width + 16;
using Row = std::array<float, channels * pitch>;
using Masks = std::array<std::array<uint8_t, 3>, tile_width / 8>;

[[gnu::target("avx2,fma"), gnu::always_inline]] inline unsigned activity(__m256 value)
{
    const auto magnitude = _mm256_and_si256(_mm256_castps_si256(value), _mm256_set1_epi32(0x7fffffff));
    const auto zeros = _mm256_cmpeq_epi32(magnitude, _mm256_setzero_si256());
    return static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(zeros))) ^ 255;
}

template<bool border, bool input_relu>
[[gnu::target("avx2,fma")]] void direct_group(const float *input, const float *weights, const float *bias,
                                              const float *projection, float *output, int y, int x)
{
    alignas(32) static constexpr float padding[channels]{};
    __m256 sums[8];
    const auto zero = _mm256_setzero_ps();
    for (auto &sum : sums)
        sum = zero;
    for (int dy = 0; dy < 3; ++dy) {
        const int iy = y + dy - 1;
        if (iy < 0 || iy >= height)
            continue;
        const auto *row = input + iy * width * channels;
        for (int dx = 0; dx < 3; ++dx) {
            const int ix = x + dx - 1;
            const float *source[8];
            auto combined = zero;
            for (int p = 0; p < 8; ++p) {
                if constexpr (border)
                    source[p] = ix + p >= 0 && ix + p < width ? row + (ix + p) * channels : padding;
                else
                    source[p] = row + (ix + p) * channels;
                auto value = _mm256_loadu_ps(source[p]);
                if constexpr (input_relu)
                    value = _mm256_max_ps(value, zero);
                combined = _mm256_or_ps(combined, value);
            }
            auto mask = activity(combined);
            const auto *tap = weights + (dy * 3 + dx) * channels * channels;
            while (mask) {
                const int c = __builtin_ctz(mask);
                mask &= mask - 1;
                const auto filter = _mm256_loadu_ps(tap + c * channels);
                for (int p = 0; p < 8; ++p) {
                    auto value = _mm256_broadcast_ss(source[p] + c);
                    if constexpr (input_relu)
                        value = _mm256_max_ps(value, zero);
                    sums[p] = _mm256_fmadd_ps(value, filter, sums[p]);
                }
            }
        }
    }
    const auto offset = _mm256_loadu_ps(bias);
    for (auto &sum : sums)
        sum = _mm256_max_ps(_mm256_add_ps(sum, offset), zero);
    transpose8(sums);
    _mm256_storeu_ps(output, project8(sums, projection));
}

template<bool input_relu>
void direct_tile(const float *input, const float *weights, const float *bias, const float *projection,
                 float *output, int first_y, int first_x)
{
    for (int y = first_y; y < first_y + tile_height; ++y) {
        for (int x = first_x; x < first_x + tile_width; x += 8) {
            auto *result = output + y * width + x;
            if (x == 0 || x + 8 == width)
                direct_group<true, input_relu>(input, weights, bias, projection, result, y, x);
            else
                direct_group<false, input_relu>(input, weights, bias, projection, result, y, x);
        }
    }
}

#ifdef PP_TAIL_BYTE_PACK
template<bool save_activity>
[[gnu::target("avx2,fma"), gnu::always_inline]] inline uint64_t pack_codes8(
    const uint8_t *source, float *packed, __m128i offset, __m256 scale)
{
    __m128i pairs[4];
    for (int i = 0; i < 4; ++i) {
        const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(source + 16 * i));
        const auto clipped = _mm_subs_epu8(raw, offset);
        pairs[i] = _mm_unpacklo_epi8(clipped, _mm_srli_si128(clipped, 8));
    }
    const auto lo0 = _mm_unpacklo_epi16(pairs[0], pairs[1]);
    const auto lo1 = _mm_unpacklo_epi16(pairs[2], pairs[3]);
    const auto hi0 = _mm_unpackhi_epi16(pairs[0], pairs[1]);
    const auto hi1 = _mm_unpackhi_epi16(pairs[2], pairs[3]);
    const __m128i columns[4] = {_mm_unpacklo_epi32(lo0, lo1), _mm_unpackhi_epi32(lo0, lo1),
                                _mm_unpacklo_epi32(hi0, hi1), _mm_unpackhi_epi32(hi0, hi1)};
    uint64_t bitmap = 0;
    for (int i = 0; i < 4; ++i) {
        if constexpr (save_activity) {
            const auto zeros = _mm_cmpeq_epi8(columns[i], _mm_setzero_si128());
            const auto active = static_cast<unsigned>(_mm_movemask_epi8(zeros)) ^ 0xffffu;
            bitmap |= uint64_t{active} << (16 * i);
        }
        const auto a = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(columns[i]));
        const auto b = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(columns[i], 8)));
        _mm256_storeu_ps(packed + (2 * i) * pitch, _mm256_mul_ps(a, scale));
        _mm256_storeu_ps(packed + (2 * i + 1) * pitch, _mm256_mul_ps(b, scale));
    }
    return bitmap;
}
#endif

[[gnu::target("avx2,fma"), gnu::always_inline]] inline uint8_t active_channels(uint64_t bitmap)
{
    const auto values = _mm_cvtsi64_si128(static_cast<int64_t>(bitmap));
    const auto zeros = _mm_cmpeq_epi8(values, _mm_setzero_si128());
    return static_cast<uint8_t>(_mm_movemask_epi8(zeros) ^ 0xff);
}

template<bool input_relu, bool save_activity, typename Input>
[[gnu::target("avx2,fma")]] void pack_row(const Input *input, Row &packed, Masks *masks, int y, int x, TailQuantizer quantizer)
{
    if (y < 0 || y >= height) {
        packed.fill(0.0f);
        if constexpr (save_activity)
            masks->fill({});
        return;
    }
    const auto *row = input + (y * width + x) * channels;
    [[maybe_unused]] std::array<uint64_t, tile_width / 8 + 2> bitmaps{};
    for (int column = 0; column < tile_width; column += 8) {
#ifdef PP_TAIL_BYTE_PACK
        if constexpr (std::is_same_v<Input, uint8_t>) {
            const auto offset = _mm_set1_epi8(static_cast<char>(quantizer.zero_point));
            const auto bitmap = pack_codes8<save_activity>(row + column * channels, packed.data() + 8 + column,
                                                          offset, _mm256_set1_ps(quantizer.scale));
            if constexpr (save_activity)
                bitmaps[column / 8 + 1] = bitmap;
            continue;
        }
#endif
        __m256 pixels[8];
        for (int p = 0; p < 8; ++p) {
            const auto *source = row + (column + p) * channels;
            if constexpr (std::is_same_v<Input, uint8_t>) {
                const auto codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(source)));
                const auto centered = _mm256_sub_epi32(codes, _mm256_set1_epi32(quantizer.zero_point));
                const auto clipped = _mm256_max_epi32(centered, _mm256_setzero_si256());
                pixels[p] = _mm256_mul_ps(_mm256_cvtepi32_ps(clipped), _mm256_set1_ps(quantizer.scale));
            } else {
                pixels[p] = _mm256_loadu_ps(source);
                if constexpr (input_relu)
                    pixels[p] = _mm256_max_ps(pixels[p], _mm256_setzero_ps());
            }
        }
        transpose8(pixels);
        for (int c = 0; c < channels; ++c)
            _mm256_storeu_ps(packed.data() + c * pitch + 8 + column, pixels[c]);
    }
    const auto decode = [quantizer](Input value) {
        if constexpr (std::is_same_v<Input, uint8_t>)
            return static_cast<float>(std::max(0, static_cast<int>(value) - quantizer.zero_point)) * quantizer.scale;
        else
            return input_relu && !(value > 0) ? 0.0f : value;
    };
    for (int c = 0; c < channels; ++c) {
        packed[c * pitch + 7] = x > 0 ? decode(row[c - channels]) : 0.0f;
        packed[c * pitch + 8 + tile_width] = x + tile_width < width ? decode(row[tile_width * channels + c]) : 0.0f;
    }
    if constexpr (save_activity) {
        constexpr uint64_t low_lane = 0x0101010101010101ull;
        constexpr uint64_t high_lane = 0x8080808080808080ull;
        for (int c = 0; c < channels; ++c) {
            if (x != 0 && row[c - channels] > quantizer.zero_point)
                bitmaps.front() |= uint64_t{0x80} << (8 * c);
            if (x + tile_width != width && row[tile_width * channels + c] > quantizer.zero_point)
                bitmaps.back() |= uint64_t{1} << (8 * c);
        }
        for (int g = 0; g < tile_width / 8; ++g) {
            const auto center = bitmaps[g + 1];
            const auto left = (center & ~high_lane) | ((bitmaps[g] & high_lane) >> 7);
            const auto right = (center & ~low_lane) | ((bitmaps[g + 2] & low_lane) << 7);
            (*masks)[g] = {active_channels(left), active_channels(center), active_channels(right)};
        }
    }
}

template<bool packed_weights>
[[gnu::target("avx2,fma"), gnu::always_inline]] inline void accumulate_channel(
    __m256 *sums, const float *tap, int c, __m256 value)
{
    constexpr int weight_stride = packed_weights ? 8 : 1;
    for (int o = 0; o < channels; ++o) {
        const auto *weight = tap + (c * channels + o) * weight_stride;
        const auto vector = packed_weights ? _mm256_loadu_ps(weight) : _mm256_broadcast_ss(weight);
        sums[o] = _mm256_fmadd_ps(value, vector, sums[o]);
    }
}

template<bool sparse, bool packed_weights, bool use_masks>
[[gnu::target("avx2,fma")]] void planar_row(const std::array<Row *, 3> &rows, const std::array<Masks *, 3> &masks,
                                            const float *weights,
                                            const float *bias, const float *projection, float *output)
{
    const auto zero = _mm256_setzero_ps();
    const auto abs_mask = _mm256_set1_epi32(0x7fffffff);
    constexpr int weight_stride = packed_weights ? 8 : 1;
    for (int x = 0; x < tile_width; x += 8) {
        __m256 sums[8];
        for (auto &sum : sums)
            sum = zero;
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                const auto *source = rows[dy]->data() + x + dx + 7;
                const auto *tap = weights + (dy * 3 + dx) * channels * channels * weight_stride;
                if constexpr (use_masks) {
                    const unsigned active = (*masks[dy])[x / 8][dx];
                    if (active == 0)
                        continue;
#pragma GCC unroll 8
                    for (int c = 0; c < channels; ++c) {
                        if (active & (1u << c))
                            accumulate_channel<packed_weights>(sums, tap, c, _mm256_loadu_ps(source + c * pitch));
                    }
                } else {
                    for (int c = 0; c < channels; ++c) {
                        const auto value = _mm256_loadu_ps(source + c * pitch);
                        if constexpr (sparse) {
                            if (_mm256_testz_si256(_mm256_castps_si256(value), abs_mask))
                                continue;
                        }
                        accumulate_channel<packed_weights>(sums, tap, c, value);
                    }
                }
            }
        }
        for (int o = 0; o < channels; ++o)
            sums[o] = _mm256_max_ps(_mm256_add_ps(sums[o], _mm256_broadcast_ss(bias + o)), zero);
        _mm256_storeu_ps(output + x, project8(sums, projection));
    }
}

[[gnu::target("avx2,fma")]] void pack_byte_row(const float *logits, uint8_t *mask)
{
    for (int x = 0; x + 32 <= tile_width; x += 32) {
        const auto bytes = matte_simd::select_mask(_mm256_loadu_ps(logits + x), _mm256_loadu_ps(logits + x + 8),
                                                  _mm256_loadu_ps(logits + x + 16), _mm256_loadu_ps(logits + x + 24), true);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(mask + x), bytes);
    }
    constexpr int rest = tile_width % 32, start = tile_width - rest;
    if constexpr (rest != 0) {
        const auto a = _mm256_loadu_ps(logits + start);
        const auto b = _mm256_loadu_ps(logits + start + std::min(8, rest - 8));
        const auto c = _mm256_loadu_ps(logits + start + std::min(16, rest - 8));
        const auto bytes = matte_simd::select_mask(a, b, c, c, true);
        alignas(32) uint8_t partial[32];
        _mm256_store_si256(reinterpret_cast<__m256i *>(partial), bytes);
        std::memcpy(mask + start, partial, rest);
    }
}

template<bool sparse, bool input_relu, bool packed_weights = false, bool use_masks = false, typename Input, typename Output>
void planar_tile(const Input *input, const float *weights, const float *bias, const float *projection,
                 Output *output, int first_y, int first_x, TailQuantizer quantizer = {})
{
    std::array<Row, 3> storage;
    std::array<Row *, 3> rows{&storage[0], &storage[1], &storage[2]};
    std::array<Masks, use_masks ? 3 : 0> activity_storage;
    std::array<Masks *, 3> masks{};
    if constexpr (use_masks)
        masks = {&activity_storage[0], &activity_storage[1], &activity_storage[2]};
    for (int i = 0; i < 3; ++i)
        pack_row<input_relu, use_masks>(input, *rows[i], masks[i], first_y + i - 1, first_x, quantizer);
    for (int y = first_y; y < first_y + tile_height; ++y) {
        auto *destination = output + y * width + first_x;
        if constexpr (std::is_same_v<Output, uint8_t>) {
            alignas(32) float logits[tile_width];
            planar_row<sparse, packed_weights, use_masks>(rows, masks, weights, bias, projection, logits);
            pack_byte_row(logits, destination);
        } else {
            planar_row<sparse, packed_weights, use_masks>(rows, masks, weights, bias, projection, destination);
        }
        if (y + 1 == first_y + tile_height)
            break;
        auto *next = rows[0];
        rows = {rows[1], rows[2], next};
        if constexpr (use_masks)
            masks = {masks[1], masks[2], masks[0]};
        pack_row<input_relu, use_masks>(input, *next, masks[2], y + 2, first_x, quantizer);
    }
}

} // namespace

bool tail_supported()
{
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

void tail_tile(const float *features, const float *weights, const float *bias, const float *projection,
               float *logits, int tile, TailKernel kernel)
{
    const int first_y = tile / tail_tile_columns * tile_height, first_x = tile % tail_tile_columns * tile_width;
    switch (kernel) {
    case TailKernel::Direct: direct_tile<false>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::PlanarSparse:
        planar_tile<true, false>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::PlanarDense:
        planar_tile<false, false>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::DirectRelu: direct_tile<true>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::PlanarSparseRelu:
        planar_tile<true, true>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::PlanarDenseRelu:
        planar_tile<false, true>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::PackedSparse:
        planar_tile<true, false, true>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::PackedSparseRelu:
        planar_tile<true, true, true>(features, weights, bias, projection, logits, first_y, first_x); break;
    case TailKernel::PlanarCodes:
    case TailKernel::PackedCodes:
    case TailKernel::PlanarMask:
    case TailKernel::PackedMask:
        break;
    }
}

template<typename Output>
void codes_tile(const uint8_t *features, const float *weights, const float *bias, const float *projection,
                Output *output, int tile, TailKernel kernel, TailQuantizer quantizer)
{
    const int first_y = tile / tail_tile_columns * tile_height, first_x = tile % tail_tile_columns * tile_width;
    if (kernel == TailKernel::PackedCodes || kernel == TailKernel::PackedMask)
        planar_tile<true, true, true>(features, weights, bias, projection, output, first_y, first_x, quantizer);
#ifdef PP_TAIL_BYTE_PACK
    else if (kernel == TailKernel::PlanarMask && quantizer.scale >= std::numeric_limits<float>::min())
        planar_tile<true, true, false, true>(features, weights, bias, projection, output, first_y, first_x, quantizer);
#endif
    else
        planar_tile<true, true>(features, weights, bias, projection, output, first_y, first_x, quantizer);
}

void tail_codes_tile(const uint8_t *features, const float *weights, const float *bias, const float *projection,
                     float *logits, int tile, TailKernel kernel, TailQuantizer quantizer)
{
    codes_tile(features, weights, bias, projection, logits, tile, kernel, quantizer);
}

void tail_codes_bytes_tile(const uint8_t *features, const float *weights, const float *bias, const float *projection,
                           uint8_t *mask, int tile, TailKernel kernel, TailQuantizer quantizer)
{
    codes_tile(features, weights, bias, projection, mask, tile, kernel, quantizer);
}

} // namespace matte_output
