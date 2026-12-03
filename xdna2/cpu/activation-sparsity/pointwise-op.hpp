#pragma once

#include "pointwise-pool.hpp"
#ifdef PP_SPARSE_GRID
#include "../weight-locality/grid.hpp"
#endif

#include <openvino/core/op_extension.hpp>
#include <openvino/openvino.hpp>
#include <openvino/opsets/opset11.hpp>
#include <oneapi/tbb/parallel_for.h>
#include <algorithm>
#include <string_view>

extern "C" bool run_pointwise(const float *, const float *, const float *, float *, int, int, int, bool, int);

extern "C" bool run_pointwise_planar(const float *, const float *, const float *, float *, int, int, int);

namespace sparse_pointwise {

class Pointwise final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingSparsePointwise", "ppmatting", ov::op::Op);
    Pointwise() = default;
    Pointwise(const ov::Output<ov::Node> &input, const ov::Output<ov::Node> &weights,
              const ov::Output<ov::Node> &bias, bool planar) : Op({input, weights, bias}), planar_(planar)
    {
        constructor_validate_and_infer_types();
    }

    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, get_input_size() == 3, "Expected activation, packed weights and bias");
        for (std::size_t i = 0; i < get_input_size(); ++i)
            NODE_VALIDATION_CHECK(this, get_input_partial_shape(i).is_static() &&
                                        get_input_element_type(i) == ov::element::f32, "Expected static FP32 inputs");
        auto activation = get_input_shape(0);
        const auto weights = get_input_shape(1);
        const auto bias = get_input_shape(2);
        NODE_VALIDATION_CHECK(this, activation == (ov::Shape{1, 16, 28, 512}) ||
                                    activation == (ov::Shape{1, 32, 56, 256}) ||
                                    activation == (ov::Shape{1, 8, 14, 1024}), "Unexpected activation shape");
        const auto inputs = activation.back();
        const auto outputs = std::min<std::size_t>(inputs, 512);
        NODE_VALIDATION_CHECK(this, weights == (ov::Shape{inputs * outputs}) && bias == (ov::Shape{outputs}),
                              "Unexpected weight or bias shape");
        activation.back() = outputs;
        if (planar_)
            activation = {activation[0], activation[3], activation[1], activation[2]};
        set_output_type(0, ov::element::f32, activation);
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &v) const override
    {
        check_new_args_count(this, v);
        return std::make_shared<Pointwise>(v[0], v[1], v[2], planar_);
    }

    bool visit_attributes(ov::AttributeVisitor &visitor) override
    {
        visitor.on_attribute("planar", planar_);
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
        const auto shape = get_output_shape(0);
        outputs[0].set_shape(shape);
        const int in_channels = static_cast<int>(inputs[0].get_shape().back());
        const int out_channels = static_cast<int>(inputs[2].get_size());
        const int pixels = static_cast<int>(inputs[0].get_size()) / in_channels;
        const int tiles = pixels / 8;
        const float *source = inputs[0].data<const float>();
        const float *weights = inputs[1].data<const float>();
        const float *bias = inputs[2].data<const float>();
        float *result = outputs[0].data<float>();
#ifdef PP_SPARSE_GRID
        if (!planar_) {
            const int width = static_cast<int>(shape[2]);
            const int groups = pixels / 4;
            const int threads = std::clamp(oneapi::tbb::this_task_arena::max_concurrency(), 1, 3);
#ifdef PP_SPARSE_VECTOR_PACK
            bool vector_pack = __builtin_cpu_supports("popcnt");
            const auto evaluate_grid = vector_pack ?
                cache_grid::evaluate<2, false, false, cache_grid::Packing::WideTable> : cache_grid::evaluate<2>;
#else
            constexpr auto evaluate_grid = cache_grid::evaluate<2>;
#endif
            oneapi::tbb::parallel_for(0, threads, [&](int t) {
                evaluate_grid(source, weights, bias, result, t * groups / threads,
                              (t + 1) * groups / threads, width, in_channels, out_channels);
            });
            return true;
        }
#endif
        // Honor the existing oneTBB arena for the active OpenVINO stream.
        const auto compute = [&](int begin, int end) {
            const int start = begin * 8;
            constexpr int tile =
#ifdef PP_SPARSE_PANELS
                9;
#else
                6;
#endif
            if (planar_)
                run_pointwise_planar(source + start * in_channels, weights, bias, result + start,
                                     (end - begin) * 8, in_channels, pixels);
            else
                run_pointwise(source + start * in_channels, weights, bias, result + start * out_channels,
                              (end - begin) * 8, in_channels, out_channels, true, tile);
        };
#ifdef PP_SPARSE_STRIPES
        const int threads = std::clamp(oneapi::tbb::this_task_arena::max_concurrency(), 1, 3);
        oneapi::tbb::parallel_for(0, threads, [&](int ix) {
            compute(ix * tiles / threads, (ix + 1) * tiles / threads);
        });
#else
        oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, tiles, 14), [&](const auto &range) {
            compute(range.begin(), range.end());
        });
#endif
        return true;
    }

private:
    bool planar_ = false;
};

inline bool fuse(const std::shared_ptr<ov::Model> &model, bool include_stage_four, bool planar, bool split, bool pool_first, bool include_stage_seven)
{
    namespace op = ov::opset11;
    const auto nodes = model->get_ordered_ops();
    const auto to_nhwc = op::Constant::create(ov::element::i64, {4}, {0, 2, 3, 1});
    const auto to_nchw = op::Constant::create(ov::element::i64, {4}, {0, 3, 1, 2});
    const std::string pattern = "/conv_list.0/conv/Conv/WithoutBiases";
    for (int stage : {4, 6, 7}) {
        if (stage == 4 && !include_stage_four)
            continue;
        if (stage == 7 && !include_stage_seven)
            continue;
        const int channels = stage == 4 ? 256 : 512;
        const int in_channels = stage == 7 ? 1024 : channels;
        const auto name = "/backbone/features." + std::to_string(stage) + pattern;
        const auto it = std::find_if(nodes.begin(), nodes.end(), [&](const auto &node) {
            return node->get_friendly_name() == name;
        });
        if (it == nodes.end())
            return false;
        const auto conv = ov::as_type_ptr<op::Convolution>(*it);
        if (!conv || conv->get_strides() != ov::Strides{1, 1} || conv->get_dilations() != ov::Strides{1, 1} ||
            conv->get_pads_begin() != ov::CoordinateDiff{0, 0} || conv->get_pads_end() != ov::CoordinateDiff{0, 0})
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
        const auto activated = adding->output(0).get_target_inputs();
        if (!bias || activated.size() != 1 || !ov::is_type<op::Relu>(activated.begin()->get_node()->shared_from_this()))
            return false;
        auto relu = activated.begin()->get_node()->shared_from_this();
        const auto count = static_cast<std::size_t>(channels);
        if (weights->get_shape() != ov::Shape{count, static_cast<std::size_t>(in_channels), 1, 1} ||
            bias->get_shape() != ov::Shape{1, count, 1, 1} ||
            weights->get_element_type() != ov::element::f32 || bias->get_element_type() != ov::element::f32)
            return false;
        const auto *raw = weights->get_data_ptr<float>();
        std::vector<float> packed;
        packed.reserve(count * in_channels);
        for (int block = 0; block < channels; block += 24)
            for (int in = 0; in < in_channels; ++in)
                for (int out = block; out < std::min(block + 24, channels); ++out)
                    packed.push_back(raw[out * in_channels + in]);
        const auto packed_weights = op::Constant::create(ov::element::f32, {packed.size()}, packed);
        const auto bias_vector = op::Constant::create(ov::element::f32, {count}, bias->get_vector<float>());
        const auto input = std::make_shared<op::Transpose>(conv->input_value(0), to_nhwc);
        const auto sparse = std::make_shared<Pointwise>(input, packed_weights, bias_vector, planar);
        sparse->set_friendly_name(name + "/Sparse");
        if (stage != 7 && (split || pool_first)) {
            const auto children = relu->output(0).get_target_inputs();
            if (children.size() != 2)
                return false;
            const auto shape = sparse->get_output_shape(0);
            const auto flatten = op::Constant::create(ov::element::i64, {3},
                                                     {std::size_t{1}, shape[1] * shape[2], shape[3]});
            const auto expand = op::Constant::create(ov::element::i64, {4}, {std::size_t{1}, shape[3], shape[1], shape[2]});
            const auto swap = op::Constant::create(ov::element::i64, {3}, {0, 2, 1});
            for (auto child : children) {
                std::shared_ptr<ov::Node> output;
                if (const auto pool = ov::as_type_ptr<op::AvgPool>(child.get_node()->shared_from_this())) {
                    if (pool_first) {
                        if (pool->get_kernel() != ov::Shape{3, 3} || pool->get_strides() != ov::Strides{2, 2} ||
                            pool->get_pads_begin() != ov::Shape{1, 1} || pool->get_pads_end() != ov::Shape{1, 1} ||
                            !pool->get_exclude_pad() || pool->get_rounding_type() != ov::op::RoundingType::FLOOR)
                            return false;
                        const auto pooled = std::make_shared<Pool>(sparse);
                        pooled->set_friendly_name(name + "/PoolNHWC");
                        const auto result = std::make_shared<op::Transpose>(pooled, to_nchw);
                        result->set_friendly_name(pool->get_friendly_name());
                        pool->output(0).replace(result->output(0));
                        continue;
                    }
                    const auto matrix = std::make_shared<op::Reshape>(sparse, flatten, false);
                    const auto transposed = std::make_shared<op::Transpose>(matrix, swap);
                    transposed->set_friendly_name(name + "/PoolTranspose");
                    output = std::make_shared<op::Reshape>(transposed, expand, false);
                    output->set_friendly_name(name + "/PoolOutput");
                } else {
                    output = std::make_shared<op::Transpose>(sparse, to_nchw);
                    output->set_friendly_name(name + "/ConvTranspose");
                }
                child.replace_source_output(output->output(0));
            }
        } else {
            std::shared_ptr<ov::Node> output = sparse;
            if (!planar) {
                output = std::make_shared<op::Transpose>(sparse, to_nchw);
                output->set_friendly_name(relu->get_friendly_name());
            }
            relu->output(0).replace(output->output(0));
        }
    }
    model->validate_nodes_and_infer_types();
    return true;
}

} // namespace sparse_pointwise
