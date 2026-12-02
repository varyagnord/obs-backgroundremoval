#include "host-pixels.hpp"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace host_pixels {
constexpr float normalize = 2.0f / 255.0f;

void rgb_scalar(const uint8_t *rgba, float *rgb, std::size_t pixels)
{
    for (std::size_t i = 0; i < pixels; ++i) {
        rgb[i] = rgba[4 * i] * normalize - 1.0f;
        rgb[pixels + i] = rgba[4 * i + 1] * normalize - 1.0f;
        rgb[2 * pixels + i] = rgba[4 * i + 2] * normalize - 1.0f;
    }
}

static uint8_t alpha_byte(float value)
{
    const float clamped = std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
    return static_cast<uint8_t>(clamped * 255.0f + 0.5f);
}

void alpha_scalar(const float *mask, uint8_t *result, std::size_t pixels)
{
    for (std::size_t i = 0; i < pixels; ++i)
        result[i] = alpha_byte(mask[i]);
}

bool same_rgb_scalar(const uint8_t *left, const uint8_t *right, std::size_t pixels)
{
    for (std::size_t i = 0; i < pixels; ++i, left += 4, right += 4) {
        if (left[0] != right[0] || left[1] != right[1] || left[2] != right[2])
            return false;
    }
    return true;
}

static bool update_rgb_scalar(const uint8_t *rgba, const uint8_t *previous, float *rgb, std::size_t pixels)
{
    if (same_rgb_scalar(rgba, previous, pixels)) return false;
    rgb_scalar(rgba, rgb, pixels);
    return true;
}

[[gnu::target("avx2"), gnu::always_inline]] static inline void store_rgb8(
    __m256i packed, float *rgb, std::size_t pixels, std::size_t i,
    __m256i byte, __m256i green_bytes, __m256i blue_bytes, __m256 scale, __m256 one)
{
    const auto red = _mm256_cvtepi32_ps(_mm256_and_si256(packed, byte));
    const auto green = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(packed, green_bytes));
    const auto blue = _mm256_cvtepi32_ps(_mm256_shuffle_epi8(packed, blue_bytes));
    _mm256_storeu_ps(rgb + i, _mm256_sub_ps(_mm256_mul_ps(red, scale), one));
    _mm256_storeu_ps(rgb + pixels + i, _mm256_sub_ps(_mm256_mul_ps(green, scale), one));
    _mm256_storeu_ps(rgb + 2 * pixels + i, _mm256_sub_ps(_mm256_mul_ps(blue, scale), one));
}

[[gnu::target("avx2")]] static inline void rgb_avx2_range(const uint8_t *rgba, float *rgb, std::size_t pixels,
                                                        std::size_t begin, std::size_t end)
{
    const auto byte = _mm256_set1_epi32(255);
    // PSHUFB copies one channel into each dword, zeroing its upper bytes in the same instruction.
    const auto green_bytes = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(1,-1,-1,-1, 5,-1,-1,-1, 9,-1,-1,-1, 13,-1,-1,-1));
    const auto blue_bytes = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(2,-1,-1,-1, 6,-1,-1,-1, 10,-1,-1,-1, 14,-1,-1,-1));
    const auto scale = _mm256_set1_ps(normalize);
    const auto one = _mm256_set1_ps(1.0f);
    std::size_t i = begin;
    for (; end - i >= 8; i += 8) {
        const auto packed = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rgba + 4 * i));
        store_rgb8(packed, rgb, pixels, i, byte, green_bytes, blue_bytes, scale, one);
    }
    for (; i < end; ++i) {
        rgb[i] = rgba[4 * i] * normalize - 1.0f;
        rgb[pixels + i] = rgba[4 * i + 1] * normalize - 1.0f;
        rgb[2 * pixels + i] = rgba[4 * i + 2] * normalize - 1.0f;
    }
}

[[gnu::target("avx2")]] static void rgb_avx2(const uint8_t *rgba, float *rgb, std::size_t pixels)
{
    rgb_avx2_range(rgba, rgb, pixels, 0, pixels);
}

[[gnu::target("avx2")]] static inline __m256 finite_unit_alpha8(const float *mask)
{
    const auto value = _mm256_loadu_ps(mask);
    // This ordered comparison also clears NaNs. Negative infinity is clamped to zero.
    const auto valid = _mm256_cmp_ps(value, _mm256_set1_ps(std::numeric_limits<float>::infinity()), _CMP_LT_OQ);
    const auto positive = _mm256_max_ps(value, _mm256_setzero_ps());
    return _mm256_and_ps(valid, _mm256_min_ps(positive, _mm256_set1_ps(1.0f)));
}

[[gnu::target("avx2")]] static inline __m256i quantize_alpha8(const float *mask)
{
    const auto scaled = _mm256_mul_ps(finite_unit_alpha8(mask), _mm256_set1_ps(255.0f));
    return _mm256_cvttps_epi32(_mm256_add_ps(scaled, _mm256_set1_ps(0.5f)));
}

[[gnu::target("avx2,fma")]] static inline __m256i quantize_alpha8_fma(const float *mask)
{
    const auto scaled = _mm256_fmadd_ps(finite_unit_alpha8(mask), _mm256_set1_ps(255.0f), _mm256_set1_ps(0.5f));
    return _mm256_cvttps_epi32(scaled);
}

template<auto quantize>
[[gnu::target("avx2"), gnu::always_inline]] static inline void alpha_packed(const float *mask, uint8_t *result,
                                                                          std::size_t pixels)
{
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    std::size_t i = 0;
    for (; pixels - i >= 32; i += 32) {
        const auto first = _mm256_packus_epi32(quantize(mask + i), quantize(mask + i + 8));
        const auto second = _mm256_packus_epi32(quantize(mask + i + 16), quantize(mask + i + 24));
        // Both packs work within 128-bit lanes. Restore pixel order once per 32-byte store.
        const auto packed = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(first, second), order);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(result + i), packed);
    }
    for (; i < pixels; ++i)
        result[i] = alpha_byte(mask[i]);
}

[[gnu::target("avx2")]] static void alpha_avx2(const float *mask, uint8_t *result, std::size_t pixels)
{
    alpha_packed<quantize_alpha8>(mask, result, pixels);
}

[[gnu::target("avx2,fma")]] static void alpha_avx2_fma(const float *mask, uint8_t *result, std::size_t pixels)
{
    alpha_packed<quantize_alpha8_fma>(mask, result, pixels);
}

[[gnu::target("avx2")]] static inline __m256i rgba_difference8(const uint8_t *left, const uint8_t *right)
{
    return _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(left)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(right)));
}

[[gnu::target("avx2"), gnu::always_inline]] static inline __m256i rgba_difference32(
    const uint8_t *left, const uint8_t *right)
{
    const auto first = _mm256_or_si256(rgba_difference8(left, right),
                                       rgba_difference8(left + 32, right + 32));
    const auto second = _mm256_or_si256(rgba_difference8(left + 64, right + 64),
                                        rgba_difference8(left + 96, right + 96));
    return _mm256_or_si256(first, second);
}

[[gnu::target("avx2"), gnu::always_inline]] static inline bool same_rgb64(
    const uint8_t *left, const uint8_t *right)
{
    const auto diff = _mm256_or_si256(rgba_difference32(left, right),
                                      rgba_difference32(left + 128, right + 128));
    return _mm256_testz_si256(diff, _mm256_set1_epi32(0x00ffffff));
}

[[gnu::target("avx2")]] static bool same_rgb_avx2(const uint8_t *left, const uint8_t *right, std::size_t pixels)
{
    const auto rgb_mask = _mm256_set1_epi32(0x00ffffff);
    for (; pixels >= 32; pixels -= 32, left += 128, right += 128)
        if (!_mm256_testz_si256(rgba_difference32(left, right), rgb_mask)) return false;
    for (; pixels >= 8; pixels -= 8, left += 32, right += 32)
        if (!_mm256_testz_si256(rgba_difference8(left, right), rgb_mask)) return false;
    return same_rgb_scalar(left, right, pixels);
}

[[gnu::target("avx2"), gnu::noinline]] static void rgb_avx2_sparse(
    const uint8_t *rgba, const uint8_t *previous, float *rgb, std::size_t pixels,
    std::size_t begin, std::size_t end)
{
    const auto byte = _mm256_set1_epi32(255);
    // PSHUFB copies one channel into each dword, zeroing its upper bytes in the same instruction.
    const auto green_bytes = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(1,-1,-1,-1, 5,-1,-1,-1, 9,-1,-1,-1, 13,-1,-1,-1));
    const auto blue_bytes = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(2,-1,-1,-1, 6,-1,-1,-1, 10,-1,-1,-1, 14,-1,-1,-1));
    const auto scale = _mm256_set1_ps(normalize);
    const auto one = _mm256_set1_ps(1.0f);
    const auto rgb_mask = _mm256_set1_epi32(0x00ffffff);
    std::size_t i = begin;
    for (; end - i >= 16; i += 16) {
        const auto *current = reinterpret_cast<const __m256i *>(rgba + 4 * i);
        const auto *prior = reinterpret_cast<const __m256i *>(previous + 4 * i);
        const auto first = _mm256_loadu_si256(current);
        const auto second = _mm256_loadu_si256(current + 1);
        const auto diff = _mm256_or_si256(_mm256_xor_si256(first, _mm256_loadu_si256(prior)),
                                         _mm256_xor_si256(second, _mm256_loadu_si256(prior + 1)));
        if (_mm256_testz_si256(diff, rgb_mask)) continue;
        // The current pixels are already in registers from the comparison.
        store_rgb8(first, rgb, pixels, i, byte, green_bytes, blue_bytes, scale, one);
        store_rgb8(second, rgb, pixels, i + 8, byte, green_bytes, blue_bytes, scale, one);
    }
    if (i < end && !same_rgb_avx2(rgba + 4 * i, previous + 4 * i, end - i))
        rgb_avx2_range(rgba, rgb, pixels, i, end);
}

[[gnu::target("avx2")]] static bool update_rgb_avx2(const uint8_t *rgba, const uint8_t *previous,
                                                  float *rgb, std::size_t pixels)
{
    constexpr std::size_t block = 64;
    std::size_t begin = 0, end = pixels;
    while (end - begin >= block && same_rgb64(rgba + 4 * begin, previous + 4 * begin))
        begin += block;
    if (begin == end || (end - begin < block &&
        same_rgb_avx2(rgba + 4 * begin, previous + 4 * begin, end - begin)))
        return false;
    while (end - begin > block && same_rgb64(rgba + 4 * (end - block), previous + 4 * (end - block)))
        end -= block;

    // On dense camera motion, avoid scanning the whole previous frame. Sampling
    // only selects a conversion path; deciding to skip a block requires an exact comparison.
    if (end - begin >= 4 * block) {
        unsigned changed = 0;
        for (const unsigned fraction : {4u, 2u, 6u, 1u, 7u}) {
            const auto probe = begin + ((end - begin - 8) / 8) * fraction;
            if (!same_rgb_avx2(rgba + 4 * probe, previous + 4 * probe, 8) && ++changed == 2) break;
        }
        if (changed < 2) {
            rgb_avx2_sparse(rgba, previous, rgb, pixels, begin, end);
            return true;
        }
    }
    rgb_avx2_range(rgba, rgb, pixels, begin, end);
    return true;
}

const Converters &converters()
{
    static const Converters selected = __builtin_cpu_supports("avx2")
        ? Converters{rgb_avx2, __builtin_cpu_supports("fma") ? alpha_avx2_fma : alpha_avx2, same_rgb_avx2, update_rgb_avx2}
        : Converters{rgb_scalar, alpha_scalar, same_rgb_scalar, update_rgb_scalar};
    return selected;
}
}
