#pragma once

#include <algorithm>
#include <immintrin.h>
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
        NODE_VALIDATION_CHECK(this, shape == (ov::Shape{1, 16, 28, 512}) || shape == (ov::Shape{1, 32, 56, 256}),
                              "Unexpected pooling input");
        shape[1] /= 2;
        shape[2] /= 2;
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
        avg_pool(inputs[0].data<const float>(), outputs[0].data<float>(),
                 static_cast<int>(shape[1]), static_cast<int>(shape[2]), static_cast<int>(shape[3]));
        return true;
    }
};

} // namespace sparse_pointwise
