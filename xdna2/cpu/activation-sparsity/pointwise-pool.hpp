#pragma once

#include <algorithm>
#include <immintrin.h>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <openvino/openvino.hpp>

namespace sparse_pointwise {

[[gnu::target("avx2")]] inline void avg_pool(const float *input, float *result, int h, int w, int channels)
{
    for (int y = 0; y < h; y += 2) {
        const int row = std::max(y - 1, 0), rows = y + 2 - row;
        for (int x = 0; x < w; x += 2) {
            const int col = std::max(x - 1, 0), cols = x + 2 - col;
            const auto count = _mm256_set1_ps(static_cast<float>(rows * cols));
            for (int channel = 0; channel < channels; channel += 8) {
                auto sum = _mm256_setzero_ps();
                for (int dy = 0; dy < rows; ++dy)
                    for (int dx = 0; dx < cols; ++dx)
                        sum = _mm256_add_ps(sum, _mm256_loadu_ps(
                            input + ((row + dy) * w + col + dx) * channels + channel));
                _mm256_storeu_ps(result + channel, _mm256_div_ps(sum, count));
            }
            result += channels;
        }
    }
}

constexpr int pool16_tile = 16, pool16_height = 64, pool16_width = 112;
constexpr int pool16_tiles = (pool16_height / pool16_tile) * (pool16_width / pool16_tile);

[[gnu::target("avx2")]] inline void avg_pool16(const float *input, float *result, int first, int end)
{
    constexpr int width = pool16_width, channels = 64, tile = pool16_tile, columns = width / tile;
    for (int index = first; index < end; ++index) {
        const int y = index / columns * tile, x = index % columns * tile;
        __m256 sums[channels / 8];
        for (auto &sum : sums) sum = _mm256_setzero_ps();
        for (int dy = 0; dy < tile; ++dy) {
            for (int dx = 0; dx < tile; ++dx) {
                const auto *pixel = input + ((y + dy) * width + x + dx) * channels;
                for (int v = 0; v < channels / 8; ++v)
                    sums[v] = _mm256_add_ps(sums[v], _mm256_loadu_ps(pixel + v * 8));
            }
        }
        const auto scale = _mm256_set1_ps(1.0f / (tile * tile));
        for (int v = 0; v < channels / 8; ++v)
            _mm256_storeu_ps(result + index * channels + v * 8, _mm256_mul_ps(sums[v], scale));
    }
}

class Pool final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingAvgPoolNHWC", "ppmatting", ov::op::Op);
    Pool() = default;
    explicit Pool(const ov::Output<ov::Node> &input) : Op({input})
    {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, get_input_size() == 1 && get_input_partial_shape(0).is_static() &&
                                    get_input_element_type(0) == ov::element::f32, "Expected static FP32 activation");
        auto shape = get_input_shape(0);
        NODE_VALIDATION_CHECK(this, shape == (ov::Shape{1, 16, 28, 512}) || shape == (ov::Shape{1, 32, 56, 256}) ||
                                   shape == (ov::Shape{1, 64, 112, 64}),
                              "Unexpected pooling input");
        const auto stride = shape[3] == 64 ? 16 : 2;
        shape[1] /= stride;
        shape[2] /= stride;
        set_output_type(0, ov::element::f32, shape);
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &v) const override
    {
        check_new_args_count(this, v);
        return std::make_shared<Pool>(v[0]);
    }

    bool visit_attributes(ov::AttributeVisitor &) override { return true; }
    bool has_evaluate() const override { return __builtin_cpu_supports("avx2"); }

    bool evaluate(ov::TensorVector &outputs, const ov::TensorVector &inputs) const override
    {
        if (!has_evaluate())
            return false;
        outputs[0].set_shape(get_output_shape(0));
        const auto shape = inputs[0].get_shape();
        const auto *input = inputs[0].data<const float>();
        auto *output = outputs[0].data<float>();
        if (shape[3] == 64) {
#ifdef PP_SPARSE_STEM_PANEL
            oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, pool16_tiles, 4), [&](const auto &range) {
                avg_pool16(input, output, range.begin(), range.end());
            });
#else
            avg_pool16(input, output, 0, pool16_tiles);
#endif
        } else {
            avg_pool(input, output, static_cast<int>(shape[1]), static_cast<int>(shape[2]), static_cast<int>(shape[3]));
        }
        return true;
    }
};

} // namespace sparse_pointwise
