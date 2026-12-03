#pragma once

#include "tail-conv.hpp"

#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <cmath>
#include <openvino/core/attribute_visitor.hpp>
#include <openvino/op/op.hpp>
#include <openvino/runtime/tensor.hpp>

namespace matte_output {

class TailConvolution final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingTailConvolution", "ppmatting", ov::op::Op);
    TailConvolution() = default;
    TailConvolution(const ov::OutputVector &inputs, int kernel) : Op(inputs), kernel_(kernel)
    {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, kernel_ >= 0 && kernel_ <= static_cast<int>(TailKernel::PackedMask),
                              "Unsupported tail kernel");
        const auto mode = static_cast<TailKernel>(kernel_);
        const bool codes = mode >= TailKernel::PlanarCodes;
        const bool packed = mode == TailKernel::PackedSparse || mode == TailKernel::PackedSparseRelu ||
                            mode == TailKernel::PackedCodes || mode == TailKernel::PackedMask;
        const auto weights = packed
            ? ov::Shape{9, tail_channels, tail_channels, 8} : ov::Shape{9, tail_channels, tail_channels};
        const ov::Shape shapes[] = {{1, tail_height, tail_width, tail_channels}, weights, {tail_channels},
                                    {tail_channels}, {2}};
        NODE_VALIDATION_CHECK(this, get_input_size() == std::size(shapes) - !codes,
                              "Expected features and convolution parameters");
        for (std::size_t i = 0; i < get_input_size(); ++i) {
            const auto type = i == 0 && codes ? ov::element::u8 : ov::element::f32;
            NODE_VALIDATION_CHECK(this, get_input_element_type(i) == type &&
                                        get_input_partial_shape(i).is_static() && get_input_shape(i) == shapes[i],
                                  "Unexpected convolution input shape");
        }
        set_output_type(0, mode >= TailKernel::PlanarMask ? ov::element::u8 : ov::element::f32,
                        ov::Shape{1, 1, tail_height, tail_width});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &inputs) const override
    {
        check_new_args_count(this, inputs);
        return std::make_shared<TailConvolution>(inputs, kernel_);
    }

    bool visit_attributes(ov::AttributeVisitor &visitor) override
    {
        visitor.on_attribute("kernel", kernel_);
        return true;
    }

    bool has_evaluate() const override { return tail_supported(); }

    bool evaluate(ov::TensorVector &outputs, const ov::TensorVector &inputs) const override
    {
        if (!has_evaluate())
            return false;
        const auto mode = static_cast<TailKernel>(kernel_);
        const auto *weights = inputs[1].data<const float>();
        const auto *bias = inputs[2].data<const float>();
        const auto *projection = inputs[3].data<const float>();
        outputs[0].set_shape(get_output_shape(0));
        const oneapi::tbb::blocked_range<int> tiles(0, tail_tile_count, 4);
        if (mode >= TailKernel::PlanarCodes) {
            const auto *parameters = inputs[4].data<const float>();
            const float zero = parameters[0], scale = parameters[1];
            if (!(zero >= 0 && zero <= 255 && std::trunc(zero) == zero && std::isfinite(scale) && scale > 0))
                return false;
            const TailQuantizer quantizer{static_cast<int>(zero), scale};
            const auto *pixels = inputs[0].data<const uint8_t>();
            if (mode >= TailKernel::PlanarMask) {
                auto *mask = outputs[0].data<uint8_t>();
                oneapi::tbb::parallel_for(tiles, [&](const auto &range) {
                    for (int tile = range.begin(); tile < range.end(); ++tile)
                        tail_codes_bytes_tile(pixels, weights, bias, projection, mask, tile, mode, quantizer);
                });
            } else {
                auto *logits = outputs[0].data<float>();
                oneapi::tbb::parallel_for(tiles, [&](const auto &range) {
                    for (int tile = range.begin(); tile < range.end(); ++tile)
                        tail_codes_tile(pixels, weights, bias, projection, logits, tile, mode, quantizer);
                });
            }
        } else {
            const auto *pixels = inputs[0].data<const float>();
            auto *logits = outputs[0].data<float>();
            oneapi::tbb::parallel_for(tiles, [&](const auto &range) {
                for (int tile = range.begin(); tile < range.end(); ++tile)
                    tail_tile(pixels, weights, bias, projection, logits, tile, mode);
            });
        }
        return true;
    }

private:
    int kernel_ = 0;
};

} // namespace matte_output
