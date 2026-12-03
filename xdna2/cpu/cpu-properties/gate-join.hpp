#pragma once

#include "../head-resize/resize-join.hpp"

#include <cstring>

namespace mlff_gate {

constexpr std::size_t height = 128, width = 224;
constexpr std::size_t features = 32, colors = 3, channels = 2 * features + colors;
#ifdef PP_MLFF_GATE_BATCH_RGB
constexpr std::size_t pixels_per_group = 8;
#else
constexpr std::size_t pixels_per_group = 1;
#endif

struct Quantize {
    __m256 high, scale;
};

template<std::size_t Channels>
[[gnu::target("avx2,fma")]] inline void gated_features(const float *input, float gate, uint8_t *output, const Quantize &q)
{
    static_assert(Channels % 8 == 0);
    const auto weight = _mm256_set1_ps(gate);
    const auto zero = _mm256_setzero_ps();
    for (std::size_t c = 0; c < Channels; c += 8) {
        const auto value = _mm256_mul_ps(_mm256_loadu_ps(input + c), weight);
        const auto codes = head_resize::quantize<false>(value, zero, q.high, q.scale, zero);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(output + c), codes);
    }
}

[[gnu::target("avx2,fma")]] inline void gated_color(const float *color, float gate, uint8_t *output, const Quantize &q)
{
    const auto zero = _mm256_setzero_ps();
    const auto values = _mm256_zextps128_ps256(_mm_setr_ps(color[0], color[1], color[2], 0.0f));
    const auto weighted = _mm256_mul_ps(values, _mm256_set1_ps(gate));
    const auto codes = head_resize::quantize<false>(weighted, zero, q.high, q.scale, zero);
    const uint32_t tail = _mm_cvtsi128_si32(codes);
    std::memcpy(output, &tail, colors);
}

#ifdef PP_MLFF_GATE_BATCH_RGB
[[gnu::target("avx2,fma")]] inline void gated_colors(const float *rgb, const float *gates, uint8_t *codes, const Quantize &q)
{
    const auto offsets = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const auto weights = _mm256_i32gather_ps(gates + 2, offsets, sizeof(float));
    const auto zero = _mm256_setzero_ps();
    const __m256i indices[]{
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2),
        _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5),
        _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7),
    };
#pragma GCC unroll 3
    for (int block = 0; block < 3; ++block) {
        const int start = block * 8;
        const auto repeated = _mm256_permutevar8x32_ps(weights, indices[block]);
        const auto weighted = _mm256_mul_ps(_mm256_loadu_ps(rgb + start), repeated);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(codes + start),
                         head_resize::quantize<false>(weighted, zero, q.high, q.scale, zero));
    }
}
#endif

[[gnu::target("avx2,fma")]] inline void join(const float *first, const float *second, const float *rgb, const float *gates,
                                            uint8_t *output, float high, std::size_t first_pixel,
                                            std::size_t last_pixel)
{
    const Quantize q{_mm256_set1_ps(high), _mm256_set1_ps(255.0f / high)};
#ifdef PP_MLFF_GATE_BATCH_RGB
    for (auto group = first_pixel; group < last_pixel; group += pixels_per_group) {
        uint8_t color_codes[pixels_per_group * colors];
        gated_colors(rgb + group * colors, gates + group * colors, color_codes, q);
        for (std::size_t offset = 0; offset < pixels_per_group; ++offset) {
            const auto i = group + offset;
            auto *pixel = output + i * channels;
            const auto *mask = gates + i * colors;
            gated_features<features>(first + i * features, mask[0], pixel, q);
            gated_features<features>(second + i * features, mask[1], pixel + features, q);
            std::memcpy(pixel + 2 * features, color_codes + offset * colors, colors);
        }
    }
#else
    for (auto i = first_pixel; i < last_pixel; ++i) {
        auto *pixel = output + i * channels;
        const auto *mask = gates + i * colors;
        gated_features<features>(first + i * features, mask[0], pixel, q);
        gated_features<features>(second + i * features, mask[1], pixel + features, q);
        gated_color(rgb + i * colors, mask[2], pixel + 2 * features, q);
    }
#endif
}

#ifdef PP_MLFF_GATE_WIDE
template<std::size_t Features, std::size_t Third>
[[gnu::target("avx2,fma")]] inline void join_features(const float *first, const float *second, const float *third,
                                                     const float *gates, uint8_t *output, float high,
                                                     std::size_t first_pixel, std::size_t last_pixel)
{
    constexpr std::size_t branches = Third ? 3 : 2;
    constexpr std::size_t combined = 2 * Features + Third;
    const Quantize q{_mm256_set1_ps(high), _mm256_set1_ps(255.0f / high)};
    for (auto i = first_pixel; i < last_pixel; ++i) {
        auto *pixel = output + i * combined;
        const auto *mask = gates + i * branches;
        gated_features<Features>(first + i * Features, mask[0], pixel, q);
        gated_features<Features>(second + i * Features, mask[1], pixel + Features, q);
        if constexpr (Third == 3)
            gated_color(third + i * Third, mask[2], pixel + 2 * Features, q);
        else if constexpr (Third != 0)
            gated_features<Third>(third + i * Third, mask[2], pixel + 2 * Features, q);
    }
}
#endif

class GateJoin final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingGateJoin", "ppmatting", ov::op::Op);
    GateJoin() = default;
    GateJoin(const ov::OutputVector &inputs, float high) : Op(inputs), high_(high)
    {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, get_input_size() >= 3 && high_ > 0.0f && std::isfinite(high_) &&
                                    std::isfinite(255.0f / high_) && get_input_partial_shape(0).is_static(),
                              "Expected NHWC inputs and a finite quantization scale");
        const auto *shape = geometry(get_input_shape(0));
        NODE_VALIDATION_CHECK(this, shape && get_input_size() == shape->branches() + 1,
                              "Unexpected attention geometry");
        for (std::size_t i = 0; i < get_input_size(); ++i) {
            std::size_t channels = i < 2 ? shape->features : shape->third_channels;
            if (i == shape->branches())
                channels = shape->branches();
            NODE_VALIDATION_CHECK(this, get_input_element_type(i) == ov::element::f32 &&
                                        get_input_partial_shape(i).is_static() &&
                                        get_input_shape(i) == (ov::Shape{1, shape->height, shape->width, channels}),
                                  "Unexpected feature or gate geometry");
        }
        set_output_type(0, ov::element::u8,
                        ov::Shape{1, shape->height, shape->width, 2 * shape->features + shape->third_channels});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &inputs) const override
    {
        check_new_args_count(this, inputs);
        return std::make_shared<GateJoin>(inputs, high_);
    }

    bool visit_attributes(ov::AttributeVisitor &visitor) override
    {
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
        const auto *shape = geometry(inputs[0].get_shape());
        if (!shape)
            return false;
        outputs[0].set_shape(get_output_shape(0));
        const auto *first = inputs[0].data<const float>();
        const auto *second = inputs[1].data<const float>();
        const auto *third = shape->third_channels ? inputs[2].data<const float>() : nullptr;
        const auto *gates = inputs[shape->branches()].data<const float>();
        auto *output = outputs[0].data<uint8_t>();
        const auto group = shape->group;
        oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<std::size_t>(0, shape->height * shape->width / group,
                                                                         shape->grain / group), [&](const auto &range) {
            shape->run(first, second, third, gates, output, high_, range.begin() * group, range.end() * group);
        });
        return true;
    }

private:
    struct Geometry {
        std::size_t height, width, features, third_channels, grain, group;
        decltype(&mlff_gate::join) run;
        constexpr std::size_t branches() const { return third_channels ? 3 : 2; }
    };

    static const Geometry *geometry(const ov::Shape &shape)
    {
        static_assert(height * width % pixels_per_group == 0);
        static constexpr Geometry supported[] = {
            {height, width, features, colors, 256, pixels_per_group, mlff_gate::join},
#ifdef PP_MLFF_GATE_WIDE
            {64, 112, 64, 3, 256, 1, join_features<64, 3>},
            {32, 56, 96, 96, 128, 1, join_features<96, 96>},
            {16, 28, 128, 128, 64, 1, join_features<128, 128>},
            {8, 14, 256, 0, 32, 1, join_features<256, 0>},
#endif
        };
        if (shape.size() != 4 || shape[0] != 1)
            return nullptr;
        for (const auto &entry : supported) {
            if (shape[1] == entry.height && shape[2] == entry.width && shape[3] == entry.features)
                return &entry;
        }
        return nullptr;
    }

    float high_ = 0.0f;
};

} // namespace mlff_gate
