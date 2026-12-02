#include "kernel-avx2.hpp"

extern "C" bool sigmoid_r8_supported()
{
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// Buffers are one model plane and the count is a multiple of 32. The probe
// deliberately exports both paths to check that the range shortcut is exact.
extern "C" [[gnu::target("avx2,fma")]] void sigmoid_r8(const float *input, uint8_t *output, std::size_t count, bool skip)
{
    for (std::size_t i = 0; i < count; i += 32) {
        const auto a = _mm256_loadu_ps(input + i);
        const auto b = _mm256_loadu_ps(input + i + 8);
        const auto c = _mm256_loadu_ps(input + i + 16);
        const auto d = _mm256_loadu_ps(input + i + 24);
        const auto bytes = matte_simd::select_mask(a, b, c, d, skip);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(output + i), bytes);
    }
}
