#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <openvino/openvino.hpp>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

namespace head_resize {

constexpr int height = 128, width = 224, channels = 16;
constexpr int out_width = 2 * width, out_height = 2 * height;
constexpr int pixels = out_width * out_height;
constexpr int out_channels = channels + 3;
constexpr ov::element::Type_t f32 = ov::element::f32;

struct Sampling {
    int first, second;
    float left, right;
};

template<int size, int factor = 2>
constexpr auto sampling_table()
{
    std::array<Sampling, factor * size> sampling{};
    for (int i = 0; i < factor * size; ++i) {
        const auto coordinate = std::clamp((i + 0.5f) * (1.0f / factor) - 0.5f,
                                           0.0f, static_cast<float>(size - 1));
        const int first = static_cast<int>(coordinate);
        const int second = std::min(first + 1, size - 1);
        sampling[i] = {first, second, first == second ? 0.5f : second - coordinate,
                                      first == second ? 0.5f : coordinate - first};
    }
    return sampling;
}

[[gnu::target("avx2,fma")]] inline __m256 interpolate(const float *row, const Sampling &x, int channel)
{
    const auto left = _mm256_loadu_ps(row + x.first * channels + channel);
    const auto right = _mm256_loadu_ps(row + x.second * channels + channel);
    return _mm256_fmadd_ps(left, _mm256_set1_ps(x.left), _mm256_mul_ps(right, _mm256_set1_ps(x.right)));
}

template<bool fused_scale_shift>
[[gnu::target("avx2,fma")]] inline __m128i quantize(__m256 value, __m256 lo, __m256 hi, __m256 scale, __m256 shift)
{
    value = _mm256_max_ps(lo, _mm256_min_ps(hi, value));
    if constexpr (fused_scale_shift)
        value = _mm256_fmadd_ps(value, scale, shift);
    else
        value = _mm256_add_ps(_mm256_mul_ps(value, scale), shift);
    const auto codes = _mm256_cvtps_epi32(value);
    const auto words = _mm_packus_epi32(_mm256_castsi256_si128(codes), _mm256_extracti128_si256(codes, 1));
    return _mm_packus_epi16(words, words);
}

[[gnu::target("avx2,fma")]] inline void join_rows(const float *input, const float *rgb, uint8_t *output,
                                                 float low, float high, int start, int end)
{
    constexpr auto xs = sampling_table<width>();
    constexpr auto ys = sampling_table<height>();
    const float multiplier = 255.0f / (high - low);
    const auto lo = _mm256_set1_ps(low);
    const auto hi = _mm256_set1_ps(high);
    const auto scale = _mm256_set1_ps(multiplier);
    const auto shift = _mm256_set1_ps(-low * multiplier);
    for (int y = start; y < end; ++y) {
        const auto &sy = ys[y];
        const float *upper = input + sy.first * width * channels;
        const float *lower = input + sy.second * width * channels;
        const auto top = _mm256_set1_ps(sy.left);
        const auto bottom = _mm256_set1_ps(sy.right);
        for (int x = 0; x < out_width; x += 8) {
            uint8_t colors[3][8];
            const int position = y * out_width + x;
            // The input RGB snippet rounds multiply and add separately. Resize uses FMA.
            for (int c = 0; c < 3; ++c) {
                const auto color = _mm256_loadu_ps(rgb + c * pixels + position);
                _mm_storel_epi64(reinterpret_cast<__m128i *>(colors[c]), quantize<false>(color, lo, hi, scale, shift));
            }
            for (int dx = 0; dx < 8; ++dx) {
                const auto &sx = xs[x + dx];
                auto *pixel = output + (position + dx) * out_channels;
                for (int c = 0; c < channels; c += 8) {
                    const auto a = interpolate(upper, sx, c);
                    const auto b = interpolate(lower, sx, c);
                    const auto feature = _mm256_fmadd_ps(b, bottom, _mm256_mul_ps(a, top));
                    _mm_storel_epi64(reinterpret_cast<__m128i *>(pixel + c), quantize<true>(feature, lo, hi, scale, shift));
                }
                pixel[channels] = colors[0][dx];
                pixel[channels + 1] = colors[1][dx];
                pixel[channels + 2] = colors[2][dx];
            }
        }
    }
}

#ifdef PP_HEAD_RESIZE_PAIRS
template<bool defer_clamp>
[[gnu::target("avx2,fma")]] inline __m256i feature_codes(__m256 value, __m256 lo, __m256 hi,
                                                        __m256 scale, __m256 shift)
{
    if constexpr (!defer_clamp)
        value = _mm256_max_ps(lo, _mm256_min_ps(hi, value));
    value = _mm256_fmadd_ps(value, scale, shift);
    if constexpr (defer_clamp)
        value = _mm256_min_ps(_mm256_set1_ps(255.0f), value);
    return _mm256_cvtps_epi32(value);
}

[[gnu::target("avx2")]] inline __m128i pack_features(__m256i first, __m256i second)
{
    const auto words = _mm256_packus_epi32(first, second);
    const auto ordered = _mm256_permute4x64_epi64(words, 0xd8);
    return _mm_packus_epi16(_mm256_castsi256_si128(ordered), _mm256_extracti128_si256(ordered, 1));
}

template<bool pack16 = false, bool defer_clamp = false>
[[gnu::target("avx2,fma")]] inline void join_pairs(const float *input, const float *rgb, uint8_t *output,
                                                  float low, float high, int start, int end)
{
    constexpr auto xs = sampling_table<width>();
    const float multiplier = 255.0f / (high - low);
    const float offset = -low * multiplier;
    if constexpr (defer_clamp) {
        static_assert(pack16);
        // Moving the clamp past FMA is exact when both original endpoints round to saturation.
        const float minimum_code = std::fma(low, multiplier, offset);
        const float maximum_code = std::fma(high, multiplier, offset);
        if (!((_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST &&
              std::isfinite(multiplier) && std::isfinite(offset) &&
              minimum_code <= 0.5f && maximum_code > 254.5f && maximum_code <= 255.5f)) {
            join_pairs<true>(input, rgb, output, low, high, start, end);
            return;
        }
    }
    const auto lo = _mm256_set1_ps(low);
    const auto hi = _mm256_set1_ps(high);
    const auto scale = _mm256_set1_ps(multiplier);
    const auto shift = _mm256_set1_ps(offset);
    const auto near_weight = _mm256_set1_ps(0.75f);
    const auto far_weight = _mm256_set1_ps(0.25f);

    // The outermost rows have clamped coordinates. Interior pairs share two source rows.
    if (start == 0)
        join_rows(input, rgb, output, low, high, 0, 1);
    if (end == height + 1)
        join_rows(input, rgb, output, low, high, out_height - 1, out_height);
    for (int pair = std::max(start, 1); pair < std::min(end, height); ++pair) {
        const auto *upper = input + (pair - 1) * width * channels;
        const auto *lower = input + pair * width * channels;
        for (int x = 0; x < out_width; x += 8) {
            uint8_t colors[2][3][8];
            const int position = (2 * pair - 1) * out_width + x;
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 3; ++c) {
                    const auto color = _mm256_loadu_ps(rgb + c * pixels + position + r * out_width);
                    _mm_storel_epi64(reinterpret_cast<__m128i *>(colors[r][c]),
                                     quantize<false>(color, lo, hi, scale, shift));
                }
            }
            for (int dx = 0; dx < 8; ++dx) {
                const auto &sx = xs[x + dx];
                auto *first = output + (position + dx) * out_channels;
                auto *second = first + out_width * out_channels;
                [[maybe_unused]] __m256i first_codes[2], second_codes[2];
                for (int c = 0; c < channels; c += 8) {
                    const auto a = interpolate(upper, sx, c);
                    const auto b = interpolate(lower, sx, c);
                    const auto first_row = _mm256_fmadd_ps(b, far_weight, _mm256_mul_ps(a, near_weight));
                    const auto second_row = _mm256_fmadd_ps(b, near_weight, _mm256_mul_ps(a, far_weight));
                    if constexpr (pack16) {
                        first_codes[c / 8] = feature_codes<defer_clamp>(first_row, lo, hi, scale, shift);
                        second_codes[c / 8] = feature_codes<defer_clamp>(second_row, lo, hi, scale, shift);
                    } else {
                        _mm_storel_epi64(reinterpret_cast<__m128i *>(first + c),
                                         quantize<true>(first_row, lo, hi, scale, shift));
                        _mm_storel_epi64(reinterpret_cast<__m128i *>(second + c),
                                         quantize<true>(second_row, lo, hi, scale, shift));
                    }
                }
                if constexpr (pack16) {
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(first), pack_features(first_codes[0], first_codes[1]));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(second), pack_features(second_codes[0], second_codes[1]));
                }
                for (int c = 0; c < 3; ++c) {
                    first[channels + c] = colors[0][c][dx];
                    second[channels + c] = colors[1][c][dx];
                }
            }
        }
    }
}
#endif

#ifdef PP_HEAD_RESIZE_QUADS
struct PairQuantizer {
    __m256 lo, hi, scale, shift, near, far;

    [[gnu::target("avx2,fma"), gnu::always_inline]] void store(uint8_t *first, uint8_t *second,
                                                            __m256 upper, __m256 lower) const
    {
        const auto first_row = _mm256_fmadd_ps(lower, far, _mm256_mul_ps(upper, near));
        const auto second_row = _mm256_fmadd_ps(lower, near, _mm256_mul_ps(upper, far));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(first), quantize<true>(first_row, lo, hi, scale, shift));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(second), quantize<true>(second_row, lo, hi, scale, shift));
    }
};

[[gnu::target("avx2,fma")]] inline void join_quads(const float *input, const float *rgb, uint8_t *output,
                                                 float low, float high, int start, int end)
{
    constexpr auto xs = sampling_table<width>();
    const float multiplier = 255.0f / (high - low);
    const PairQuantizer q{_mm256_set1_ps(low), _mm256_set1_ps(high), _mm256_set1_ps(multiplier),
                         _mm256_set1_ps(-low * multiplier), _mm256_set1_ps(0.75f), _mm256_set1_ps(0.25f)};
    if (start == 0)
        join_rows(input, rgb, output, low, high, 0, 1);
    if (end == height + 1)
        join_rows(input, rgb, output, low, high, out_height - 1, out_height);
    for (int pair = std::max(start, 1); pair < std::min(end, height); ++pair) {
        const auto *upper = input + (pair - 1) * width * channels;
        const auto *lower = input + pair * width * channels;
        const int position = (2 * pair - 1) * out_width;
        auto *first = output + position * out_channels;
        auto *second = first + out_width * out_channels;
        alignas(32) uint8_t colors[2][3][out_width];
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 3; ++c) {
                const auto *plane = rgb + c * pixels + position + r * out_width;
                for (int x = 0; x < out_width; x += 8) {
                    const auto value = _mm256_loadu_ps(plane + x);
                    _mm_storel_epi64(reinterpret_cast<__m128i *>(colors[r][c] + x),
                                     quantize<false>(value, q.lo, q.hi, q.scale, q.shift));
                }
            }
        }
        const auto store_colors = [&](int x) {
            for (int c = 0; c < 3; ++c) {
                first[x * out_channels + channels + c] = colors[0][c][x];
                second[x * out_channels + channels + c] = colors[1][c][x];
            }
        };
        for (int x : {0, out_width - 1}) {
            for (int c = 0; c < channels; c += 8) {
                const auto a = interpolate(upper, xs[x], c);
                const auto b = interpolate(lower, xs[x], c);
                q.store(first + x * out_channels + c, second + x * out_channels + c, a, b);
            }
            store_colors(x);
        }
        for (int x = 1; x + 1 < out_width - 1; x += 2) {
            const int left = x / 2 * channels, right = left + channels;
            auto *top = first + x * out_channels;
            auto *bottom = second + x * out_channels;
            for (int c = 0; c < channels; c += 8) {
                const auto left_top = _mm256_loadu_ps(upper + left + c);
                const auto right_top = _mm256_loadu_ps(upper + right + c);
                const auto left_bottom = _mm256_loadu_ps(lower + left + c);
                const auto right_bottom = _mm256_loadu_ps(lower + right + c);
                const auto top_left = _mm256_fmadd_ps(left_top, q.near, _mm256_mul_ps(right_top, q.far));
                const auto bottom_left = _mm256_fmadd_ps(left_bottom, q.near, _mm256_mul_ps(right_bottom, q.far));
                q.store(top + c, bottom + c, top_left, bottom_left);
                const auto top_right = _mm256_fmadd_ps(left_top, q.far, _mm256_mul_ps(right_top, q.near));
                const auto bottom_right = _mm256_fmadd_ps(left_bottom, q.far, _mm256_mul_ps(right_bottom, q.near));
                q.store(top + out_channels + c, bottom + out_channels + c, top_right, bottom_right);
            }
            store_colors(x);
            store_colors(x + 1);
        }
    }
}
#endif

class ResizeJoin final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingResizeJoin", "ppmatting", ov::op::Op);
    ResizeJoin() = default;
    ResizeJoin(const ov::OutputVector &inputs, float low, float high) : Op(inputs), low_(low), high_(high)
    {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, get_input_size() == 2 &&
                              get_input_element_type(0) == f32 && get_input_element_type(1) == f32 &&
                              get_input_shape(0) == (ov::Shape{1, height, width, channels}) &&
                              get_input_shape(1) == (ov::Shape{1, 3, out_height, out_width}) &&
                              std::isfinite(high_ - low_) && high_ > low_,
                              "Expected fixed FP32 feature map and RGB inputs");
        set_output_type(0, ov::element::u8, ov::Shape{1, out_height, out_width, out_channels});
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &inputs) const override
    {
        check_new_args_count(this, inputs);
        return std::make_shared<ResizeJoin>(inputs, low_, high_);
    }
    bool visit_attributes(ov::AttributeVisitor &visitor) override
    {
        visitor.on_attribute("low", low_);
        visitor.on_attribute("high", high_);
        return true;
    }
    bool has_evaluate() const override
    {
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }
    bool evaluate(ov::TensorVector &outputs, const ov::TensorVector &inputs) const override
    {
        if (!has_evaluate())
            return false;
        outputs[0].set_shape(get_output_shape(0));
        const auto *features = inputs[0].data<const float>();
        const auto *rgb = inputs[1].data<const float>();
        auto *output = outputs[0].data<uint8_t>();
#if defined(PP_HEAD_RESIZE_QUADS)
        oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, height + 1, 12), [&](const auto &pairs) {
            join_quads(features, rgb, output, low_, high_, pairs.begin(), pairs.end());
        });
#elif defined(PP_HEAD_RESIZE_PAIRS)
        oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, height + 1, 12), [&](const auto &pairs) {
#if defined(PP_HEAD_RESIZE_DEFER_CLAMP)
            join_pairs<true, true>(features, rgb, output, low_, high_, pairs.begin(), pairs.end());
#elif defined(PP_HEAD_RESIZE_PACK16)
            join_pairs<true>(features, rgb, output, low_, high_, pairs.begin(), pairs.end());
#else
            join_pairs(features, rgb, output, low_, high_, pairs.begin(), pairs.end());
#endif
        });
#else
        oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, out_height, 24), [&](const auto &rows) {
            join_rows(features, rgb, output, low_, high_, rows.begin(), rows.end());
        });
#endif
        return true;
    }
private:
    float low_ = 0.0f, high_ = 0.0f;
};

} // namespace head_resize
