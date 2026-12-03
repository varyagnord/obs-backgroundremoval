#pragma once

#include "../activation-sparsity/pointwise-pool.hpp"

#include <algorithm>
#include <openvino/core/op_extension.hpp>
#include <openvino/openvino.hpp>
#include <openvino/opsets/opset11.hpp>
#include <oneapi/tbb/parallel_for.h>
#include <string_view>

extern "C" bool run_spatial(const float *, const float *, const float *, float *,
                            int, int, int, int, int, int, int, int, bool, int, int);
#ifdef PP_SPARSE_STEM_PANEL
extern "C" bool run_stem_panel(const float *, const float *, const float *, float *, int, int);
#endif

namespace sparse_spatial {

class Spatial final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingSparseSpatial", "ppmatting", ov::op::Op);
    Spatial() = default;
    Spatial(const ov::Output<ov::Node> &input, const ov::Output<ov::Node> &weights,
            const ov::Output<ov::Node> &bias) : Op({input, weights, bias})
    {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, get_input_size() == 3, "Expected activation, packed weights and bias");
        for (std::size_t i = 0; i < get_input_size(); ++i)
            NODE_VALIDATION_CHECK(this, get_input_partial_shape(i).is_static() &&
                                        get_input_element_type(i) == ov::element::f32, "Expected static FP32 inputs");
        const auto shape = get_input_shape(0);
        const bool stem = shape == ov::Shape{1, 128, 224, 32};
        NODE_VALIDATION_CHECK(this, stem || shape == (ov::Shape{1, 8, 14, 256}), "Unexpected activation shape");
        const auto channels = shape.back();
        const std::size_t outputs = stem ? 64 : 128;
        NODE_VALIDATION_CHECK(this, get_input_shape(1) == (ov::Shape{channels * outputs * 9}) &&
                                    get_input_shape(2) == (ov::Shape{outputs}), "Unexpected weight or bias shape");
        const std::size_t stride = stem ? 2 : 1;
        set_output_type(0, ov::element::f32, ov::Shape{1, shape[1] / stride, shape[2] / stride, outputs});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &v) const override
    {
        check_new_args_count(this, v);
        return std::make_shared<Spatial>(v[0], v[1], v[2]);
    }

    bool visit_attributes(ov::AttributeVisitor &) override { return true; }
    bool has_evaluate() const override
    {
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }

    bool evaluate(ov::TensorVector &outputs, const ov::TensorVector &inputs) const override
    {
        if (!has_evaluate())
            return false;
        const auto shape = get_output_shape(0);
        outputs[0].set_shape(shape);
        const auto input = inputs[0].get_shape();
        const int h = static_cast<int>(input[1]), w = static_cast<int>(input[2]);
        const int channels = static_cast<int>(input[3]), out_channels = static_cast<int>(shape[3]);
        const int tiles = static_cast<int>(shape[1] * shape[2]) / 4;
        const bool stem = channels == 32;
        const int threads = std::clamp(oneapi::tbb::this_task_arena::max_concurrency(), 1, 3);
        const auto *pixels = inputs[0].data<const float>();
        const auto *weights = inputs[1].data<const float>();
        const auto *bias = inputs[2].data<const float>();
        auto *destination = outputs[0].data<float>();
#ifdef PP_SPARSE_STEM_PANEL
        if (stem && __builtin_cpu_supports("popcnt")) {
            constexpr int pixels_per_tile = 6;
            const int pixels_out = tiles * 4;
            const int tile_count = (pixels_out + pixels_per_tile - 1) / pixels_per_tile;
            const int workers = std::clamp(oneapi::tbb::this_task_arena::max_concurrency(), 1, 5);
#ifdef PP_STEM_PANEL_TASK_MULTIPLIER
            static_assert(PP_STEM_PANEL_TASK_MULTIPLIER > 0);
            const int jobs = std::min(tile_count, workers * PP_STEM_PANEL_TASK_MULTIPLIER);
#else
            const int jobs = workers;
#endif
            oneapi::tbb::parallel_for(0, jobs, [&](int ix) {
                const int start = pixels_per_tile * (ix * tile_count / jobs);
                const int end = std::min(pixels_out, pixels_per_tile * ((ix + 1) * tile_count / jobs));
                run_stem_panel(pixels, weights, bias, destination, start, end);
            });
            return true;
        }
#endif
        int packing = stem ? 0 : 2;
#ifdef PP_SPARSE_SPATIAL_VECTOR_PACK
        if (__builtin_cpu_supports("popcnt")) {
#ifdef PP_SPARSE_SPATIAL_TILES
            packing = 5;
#else
            packing = 4;
#endif
        }
#endif
        oneapi::tbb::parallel_for(0, threads, [&](int ix) {
            run_spatial(pixels, weights, bias, destination, h, w, channels, out_channels,
                        stem ? 2 : 1, 4 * (ix * tiles / threads), 4 * ((ix + 1) * tiles / threads),
                        8, true, packing, 16);
        });
        return true;
    }
};

inline bool fuse(const std::shared_ptr<ov::Model> &model, bool stem, bool pool_nhwc = false)
{
    namespace op = ov::opset11;
    const auto nodes = model->get_ordered_ops();
    const auto target = stem ? "/backbone/features.1/conv/Conv/WithoutBiases"
                             : "/backbone/features.7/conv_list.2/conv/Conv/WithoutBiases";
    const auto it = std::find_if(nodes.begin(), nodes.end(), [&](const auto &node) {
        return node->get_friendly_name() == target;
    });
    if (it == nodes.end())
        return false;
    const auto conv = ov::as_type_ptr<op::Convolution>(*it);
    const std::size_t stride = stem ? 2 : 1;
    if (!conv || conv->get_strides() != ov::Strides{stride, stride} || conv->get_dilations() != ov::Strides{1, 1} ||
        conv->get_pads_begin() != ov::CoordinateDiff{1, 1} || conv->get_pads_end() != ov::CoordinateDiff{1, 1})
        return false;
    const auto weights = ov::as_type_ptr<op::Constant>(conv->input_value(1).get_node_shared_ptr());
    const auto users = conv->output(0).get_target_inputs();
    if (!weights || users.size() != 1)
        return false;
    const auto adding = users.begin()->get_node()->shared_from_this();
    if (!ov::is_type<op::Add>(adding))
        return false;
    const auto bias = ov::as_type_ptr<op::Constant>(
        adding->input_value(1 - users.begin()->get_index()).get_node_shared_ptr());
    const auto children = adding->output(0).get_target_inputs();
    if (!bias || children.size() != 1)
        return false;
    const auto relu = ov::as_type_ptr<op::Relu>(children.begin()->get_node()->shared_from_this());
    const std::size_t inputs = stem ? 32 : 256, outputs = stem ? 64 : 128;
    if (!relu || weights->get_shape() != ov::Shape{outputs, inputs, 3, 3} ||
        bias->get_shape() != ov::Shape{1, outputs, 1, 1} ||
        weights->get_element_type() != ov::element::f32 || bias->get_element_type() != ov::element::f32)
        return false;
    std::shared_ptr<op::AvgPool> average;
    if (pool_nhwc) {
        for (const auto &edge : relu->output(0).get_target_inputs()) {
            auto node = edge.get_node()->shared_from_this();
            if (node->get_friendly_name() == "/dpp/pp1/AveragePool")
                average = ov::as_type_ptr<op::AvgPool>(node);
        }
        if (!stem || !average || average->get_kernel() != ov::Shape{16, 16} ||
            average->get_strides() != ov::Strides{16, 16} || average->get_pads_begin() != ov::Shape{0, 0} ||
            average->get_pads_end() != ov::Shape{0, 0} || average->get_auto_pad() != ov::op::PadType::EXPLICIT ||
            average->get_rounding_type() != ov::op::RoundingType::FLOOR)
            return false;
    }

    const auto *raw = weights->get_data_ptr<float>();
    std::vector<float> packed;
    packed.reserve(inputs * outputs * 9);
    for (std::size_t block = 0; block < outputs; block += 16)
        for (std::size_t pos = 0; pos < 9; ++pos)
            for (std::size_t in = 0; in < inputs; ++in)
                for (std::size_t out = block; out < block + 16; ++out)
                    packed.push_back(raw[(out * inputs + in) * 9 + pos]);

    const auto packed_weights = op::Constant::create(ov::element::f32, {packed.size()}, packed);
    const auto bias_vector = op::Constant::create(ov::element::f32, {outputs}, bias->get_vector<float>());
    const auto to_nhwc = op::Constant::create(ov::element::i64, {4}, {0, 2, 3, 1});
    const auto to_nchw = op::Constant::create(ov::element::i64, {4}, {0, 3, 1, 2});
    const auto input = std::make_shared<op::Transpose>(conv->input_value(0), to_nhwc);
    const auto sparse = std::make_shared<Spatial>(input, packed_weights, bias_vector);
    sparse->set_friendly_name(std::string(target) + "/SparseSpatial");
    const auto out = std::make_shared<op::Transpose>(sparse, to_nchw);
    out->set_friendly_name(relu->get_friendly_name());
    if (average) {
        const auto pooled = std::make_shared<sparse_pointwise::Pool>(sparse);
        pooled->set_friendly_name(average->get_friendly_name() + "/PoolNHWC");
        const auto view = std::make_shared<op::Transpose>(pooled, to_nchw);
        view->set_friendly_name(average->get_friendly_name());
        average->output(0).replace(view->output(0));
    }
    relu->output(0).replace(out->output(0));
    model->validate_nodes_and_infer_types();
    return true;
}

} // namespace sparse_spatial
