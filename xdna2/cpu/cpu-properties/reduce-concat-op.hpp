#pragma once

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <openvino/op/op.hpp>
#include <openvino/runtime/tensor.hpp>

extern "C" void reduce_32x2_rgb(const float *, const float *, const float *, float *, std::size_t);
#ifdef PP_REDUCE_CONCAT_MLFF4
extern "C" void reduce_64x2_rgb(const float *, const float *, const float *, float *, std::size_t);
#endif
#ifdef PP_REDUCE_CONCAT_WIDE
extern "C" void reduce_96x3(const float *, const float *, const float *, float *, std::size_t);
extern "C" void reduce_128x3(const float *, const float *, const float *, float *, std::size_t);
extern "C" void reduce_256x2(const float *, const float *, const float *, float *, std::size_t);
#endif

class PPMattingReduceConcat final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingReduceConcat", "ppmatting", ov::op::Op);
    PPMattingReduceConcat() = default;
    explicit PPMattingReduceConcat(const ov::OutputVector &inputs) : Op(inputs)
    {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, get_input_size() >= 2, "Expected NHWC feature branches");
        NODE_VALIDATION_CHECK(this, get_input_partial_shape(0).is_static(), "Expected static geometry");
        const auto *shape = geometry(get_input_shape(0));
        NODE_VALIDATION_CHECK(this, shape && get_input_size() == shape->branches(), "Unsupported attention input geometry");
        for (std::size_t i = 0; i < shape->branches(); ++i) {
            const auto channels = i == 2 ? shape->third_channels : shape->channels;
            NODE_VALIDATION_CHECK(this, get_input_element_type(i) == ov::element::f32 &&
                                        get_input_partial_shape(i).is_static() &&
                                        get_input_shape(i) == (ov::Shape{1, shape->height, shape->width, channels}),
                                  "Unexpected attention input geometry");
        }
        set_output_type(0, ov::element::f32, ov::Shape{1, shape->height, shape->width, shape->branches() * 2});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &inputs) const override
    {
        check_new_args_count(this, inputs);
        return std::make_shared<PPMattingReduceConcat>(inputs);
    }

    bool visit_attributes(ov::AttributeVisitor &) override { return true; }
    bool has_evaluate() const override { return __builtin_cpu_supports("avx2"); }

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
        auto *combined = outputs[0].data<float>();
        oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<std::size_t>(0, shape->height * shape->width, shape->grain),
                                 [&](const auto &range) {
            const auto begin = range.begin();
            shape->reduce(first + begin * shape->channels, second + begin * shape->channels,
                          third ? third + begin * shape->third_channels : nullptr, combined + begin * shape->branches() * 2,
                          range.size());
        });
        return true;
    }

private:
    struct Geometry {
        std::size_t height, width, channels, third_channels, grain;
        decltype(&reduce_32x2_rgb) reduce;

        constexpr std::size_t branches() const { return third_channels ? 3 : 2; }
    };

    static const Geometry *geometry(const ov::Shape &shape)
    {
        static constexpr Geometry supported[] = {
            {128, 224, 32, 3, 256, reduce_32x2_rgb},
#ifdef PP_REDUCE_CONCAT_MLFF4
            {64, 112, 64, 3, 256, reduce_64x2_rgb},
#endif
#ifdef PP_REDUCE_CONCAT_WIDE
            {32, 56, 96, 96, 128, reduce_96x3},
            {16, 28, 128, 128, 64, reduce_128x3},
            {8, 14, 256, 0, 32, reduce_256x2},
#endif
        };
        if (shape.size() != 4 || shape[0] != 1)
            return nullptr;
        for (const auto &entry : supported) {
            if (shape[1] == entry.height && shape[2] == entry.width && shape[3] == entry.channels)
                return &entry;
        }
        return nullptr;
    }
};
