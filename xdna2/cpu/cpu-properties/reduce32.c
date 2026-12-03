/* Channel means and maxima over packed pixels with finite FP32 values. */
#include <immintrin.h>
#include <stddef.h>

__attribute__((target("avx2")))
static float horizontal_add(__m256 value)
{
    const __m128 lanes = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    const __m128 pairs = _mm_add_ps(lanes, _mm_movehdup_ps(lanes));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehl_ps(pairs, pairs)));
}

__attribute__((target("avx2")))
static float horizontal_max(__m256 value)
{
    const __m128 lanes = _mm_max_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    const __m128 pairs = _mm_max_ps(lanes, _mm_movehdup_ps(lanes));
    return _mm_cvtss_f32(_mm_max_ss(pairs, _mm_movehl_ps(pairs, pairs)));
}

__attribute__((target("avx2")))
static void reduce_pixel(const float *input, float *mean, float *maximum)
{
    const __m256 a = _mm256_loadu_ps(input);
    const __m256 b = _mm256_loadu_ps(input + 8);
    const __m256 c = _mm256_loadu_ps(input + 16);
    const __m256 d = _mm256_loadu_ps(input + 24);
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a, b), c), d);
    const __m256 largest = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
    *mean = horizontal_add(sum) * (1.0f / 32.0f);
    *maximum = horizontal_max(largest);
}

__attribute__((target("avx2")))
static void fused(const float * restrict input, float * restrict mean, float * restrict maximum, size_t count)
{
    for (size_t pixel = 0; pixel < count; ++pixel, input += 32)
        reduce_pixel(input, mean + pixel, maximum + pixel);
}

int reduce_32(const float *input, float *mean, float *maximum, size_t count)
{
    if (!__builtin_cpu_supports("avx2"))
        return 0;
    fused(input, mean, maximum, count);
    return 1;
}

static inline void reduce_rgb(const float *pixel, float *mean, float *maximum)
{
    *mean = ((pixel[0] + pixel[1]) + pixel[2]) / 3.0f;
    const float largest = pixel[0] > pixel[1] ? pixel[0] : pixel[1];
    *maximum = largest > pixel[2] ? largest : pixel[2];
}

__attribute__((target("avx2")))
void reduce_32x2_rgb(const float *restrict first, const float *restrict second, const float *restrict rgb,
                     float *restrict combined, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        reduce_pixel(first + i * 32, combined + i * 6, combined + i * 6 + 1);
        reduce_pixel(second + i * 32, combined + i * 6 + 2, combined + i * 6 + 3);
        reduce_rgb(rgb + i * 3, combined + i * 6 + 4, combined + i * 6 + 5);
    }
}

#ifdef PP_MLFF_ATTENTION_BANDS
__attribute__((target("avx2")))
void reduce_32x2_rgb_planar(const float *restrict first, const float *restrict second, const float *restrict rgb,
                            float *const combined[6], size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        reduce_pixel(first + i * 32, combined[0] + i, combined[1] + i);
        reduce_pixel(second + i * 32, combined[2] + i, combined[3] + i);
        reduce_rgb(rgb + i * 3, combined[4] + i, combined[5] + i);
    }
}
#endif

#if defined(PP_REDUCE_CONCAT_MLFF4) || defined(PP_REDUCE_CONCAT_WIDE)
__attribute__((target("avx2"), always_inline))
static inline void reduce_pixel_groups(const float *input, size_t channels, float *mean, float *maximum)
{
    /* Preserve the channel reduction's order of additions within each SIMD lane. */
    __m256 sum = _mm256_loadu_ps(input);
    __m256 largest = sum;
    for (size_t c = 8; c < channels; c += 8) {
        const __m256 values = _mm256_loadu_ps(input + c);
        sum = _mm256_add_ps(sum, values);
        largest = _mm256_max_ps(largest, values);
    }
    *mean = horizontal_add(sum) / (float)channels;
    *maximum = horizontal_max(largest);
}
#endif

#ifdef PP_REDUCE_CONCAT_MLFF4
__attribute__((target("avx2")))
void reduce_64x2_rgb(const float *restrict first, const float *restrict second, const float *restrict rgb,
                     float *restrict combined, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        reduce_pixel_groups(first + i * 64, 64, combined + i * 6, combined + i * 6 + 1);
        reduce_pixel_groups(second + i * 64, 64, combined + i * 6 + 2, combined + i * 6 + 3);
        reduce_rgb(rgb + i * 3, combined + i * 6 + 4, combined + i * 6 + 5);
    }
}
#endif

#ifdef PP_REDUCE_CONCAT_WIDE
__attribute__((target("avx2"), always_inline))
static inline void reduce_branches(const float *restrict first, const float *restrict second, const float *restrict third,
                                   float *restrict combined, size_t count, size_t channels, size_t branches)
{
    for (size_t i = 0; i < count; ++i) {
        float *pixel = combined + i * branches * 2;
        reduce_pixel_groups(first + i * channels, channels, pixel, pixel + 1);
        reduce_pixel_groups(second + i * channels, channels, pixel + 2, pixel + 3);
        if (branches == 3)
            reduce_pixel_groups(third + i * channels, channels, pixel + 4, pixel + 5);
    }
}

__attribute__((target("avx2")))
void reduce_96x3(const float *first, const float *second, const float *third, float *combined, size_t count)
{
    reduce_branches(first, second, third, combined, count, 96, 3);
}

__attribute__((target("avx2")))
void reduce_128x3(const float *first, const float *second, const float *third, float *combined, size_t count)
{
    reduce_branches(first, second, third, combined, count, 128, 3);
}

__attribute__((target("avx2")))
void reduce_256x2(const float *first, const float *second, const float *third, float *combined, size_t count)
{
    reduce_branches(first, second, third, combined, count, 256, 2);
}
#endif
