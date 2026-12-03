#pragma once

#include "../head-resize/resize-join.hpp"

#include <algorithm>
#include <array>

namespace mlff_resize_depthwise {

#ifdef PP_MLFF_RESIZE_TILE_WIDTH
constexpr int mlff2_tile_width = PP_MLFF_RESIZE_TILE_WIDTH;
#else
constexpr int mlff2_tile_width = 32;
#endif

template<int height, int width, int channels, int factor, int tile_width, int tile_height>
struct Kernel {
    static constexpr int out_height = height * factor, out_width = width * factor;
    static_assert(tile_width > 0 && tile_width % 2 == 0 && out_width % tile_width == 0);
    static_assert(out_height % tile_height == 0 && channels % 8 == 0);

    using Row = std::array<float, (tile_width + 2) * channels>;

    [[gnu::target("avx2,fma")]] static __m256 horizontal(const float *row, const head_resize::Sampling &x, int channel)
    {
        const auto left = _mm256_loadu_ps(row + x.first * channels + channel);
        const auto right = _mm256_loadu_ps(row + x.second * channels + channel);
        return _mm256_fmadd_ps(left, _mm256_set1_ps(x.left), _mm256_mul_ps(right, _mm256_set1_ps(x.right)));
    }

#ifdef PP_MLFF_RESIZE_CACHE_ROWS
    struct HorizontalRows {
        std::array<Row, 2> rows;
        std::array<int, 2> source_rows{-1, -1};

        [[gnu::target("avx2,fma")]] const Row &get(const float *input, int y, int first_x)
        {
            const int slot = y % 2;
            auto &row = rows[slot];
            if (source_rows[slot] == y)
                return row;
            source_rows[slot] = y;
            constexpr auto samples = head_resize::sampling_table<width, factor>();
            const auto *source = input + y * width * channels;
            for (int i = 0; i < tile_width + 2; ++i) {
                const int x = first_x + i - 1;
                auto *pixel = row.data() + i * channels;
                if (x < 0 || x >= out_width) {
                    std::fill_n(pixel, channels, 0.0f);
                    continue;
                }
                for (int c = 0; c < channels; c += 8)
                    _mm256_storeu_ps(pixel + c, horizontal(source, samples[x], c));
            }
            return row;
        }

        [[gnu::target("avx2,fma")]] void resize_row(const float *input, Row &row, int y, int first_x)
        {
            if (y < 0 || y >= out_height) {
                row.fill(0.0f);
                return;
            }
            constexpr auto samples = head_resize::sampling_table<height, factor>();
            const auto &sy = samples[y];
            const auto &upper_row = get(input, sy.first, first_x);
            const auto &lower_row = get(input, sy.second, first_x);
            const auto top = _mm256_set1_ps(sy.left), bottom = _mm256_set1_ps(sy.right);
            for (std::size_t offset = 0; offset < row.size(); offset += 8) {
                const auto upper8 = _mm256_loadu_ps(upper_row.data() + offset);
                const auto lower8 = _mm256_loadu_ps(lower_row.data() + offset);
                _mm256_storeu_ps(row.data() + offset, _mm256_fmadd_ps(lower8, bottom, _mm256_mul_ps(upper8, top)));
            }
        }
    };
#else
    [[gnu::target("avx2,fma")]] static void resize_row(const float *input, Row &row, int y, int first_x)
    {
        if (y < 0 || y >= out_height) {
            row.fill(0.0f);
            return;
        }

        constexpr auto xs = head_resize::sampling_table<width, factor>();
        constexpr auto ys = head_resize::sampling_table<height, factor>();
        const auto &sy = ys[y];
        const auto *upper = input + sy.first * width * channels;
        const auto *lower = input + sy.second * width * channels;
        const auto top = _mm256_set1_ps(sy.left), bottom = _mm256_set1_ps(sy.right);
        for (int i = 0; i < tile_width + 2; ++i) {
            const int x = first_x + i - 1;
            auto *pixel = row.data() + i * channels;
            if (x < 0 || x >= out_width) {
                std::fill_n(pixel, channels, 0.0f);
                continue;
            }
            const auto &sx = xs[x];
            for (int c = 0; c < channels; c += 8) {
                const auto upper8 = horizontal(upper, sx, c);
                const auto lower8 = horizontal(lower, sx, c);
                _mm256_storeu_ps(pixel + c, _mm256_fmadd_ps(lower8, bottom, _mm256_mul_ps(upper8, top)));
            }
        }
    }
#endif

    [[gnu::target("avx2,fma")]] static void convolve_row(const std::array<Row *, 3> &rows, const float *weights,
                                                       const float *bias, float *output)
    {
        const auto zero = _mm256_setzero_ps();
        for (int x = 0; x < tile_width; x += 2) {
            for (int c = 0; c < channels; c += 8) {
                auto first = zero;
                auto second = zero;
                for (int y = 0; y < 3; ++y) {
                    for (int k = 0; k < 3; ++k) {
                        const auto *pixels = rows[y]->data() + (x + k) * channels + c;
                        const auto filter = _mm256_loadu_ps(weights + (y * 3 + k) * channels + c);
                        first = _mm256_fmadd_ps(_mm256_loadu_ps(pixels), filter, first);
                        second = _mm256_fmadd_ps(_mm256_loadu_ps(pixels + channels), filter, second);
                    }
                }
                const auto offset = _mm256_loadu_ps(bias + c);
                _mm256_storeu_ps(output + x * channels + c, _mm256_max_ps(_mm256_add_ps(first, offset), zero));
                _mm256_storeu_ps(output + (x + 1) * channels + c, _mm256_max_ps(_mm256_add_ps(second, offset), zero));
            }
        }
    }

    [[gnu::target("avx2,fma")]] static void tile(const float *input, const float *weights, const float *bias,
                                                float *output, int first_y, int first_x)
    {
        std::array<Row, 3> storage;
        std::array<Row *, 3> rows{&storage[0], &storage[1], &storage[2]};
#ifdef PP_MLFF_RESIZE_CACHE_ROWS
        HorizontalRows horizontal_rows;
        auto expand_row = [&](Row &row, int y) { horizontal_rows.resize_row(input, row, y, first_x); };
#else
        auto expand_row = [&](Row &row, int y) { resize_row(input, row, y, first_x); };
#endif
        for (int r = 0; r < 3; ++r)
            expand_row(*rows[r], first_y + r - 1);
        for (int r = 0; r < tile_height; ++r) {
            const int y = first_y + r;
            convolve_row(rows, weights, bias, output + (y * out_width + first_x) * channels);
            if (r + 1 < tile_height) {
                std::rotate(rows.begin(), rows.begin() + 1, rows.end());
                expand_row(*rows[2], y + 2);
            }
        }
    }

    static void run(const float *source, const float *weights, const float *bias, float *output)
    {
        constexpr int tiles_per_row = out_width / tile_width;
        oneapi::tbb::parallel_for(0, tiles_per_row * out_height / tile_height, [&](int index) {
            tile(source, weights, bias, output, index / tiles_per_row * tile_height, index % tiles_per_row * tile_width);
        });
    }
};

class ResizeDepthwise final : public ov::op::Op {
public:
    OPENVINO_OP("PPMattingResizeDepthwise", "ppmatting", ov::op::Op);
    ResizeDepthwise() = default;
    explicit ResizeDepthwise(const ov::OutputVector &inputs) : Op(inputs) { constructor_validate_and_infer_types(); }

    void validate_and_infer_types() override
    {
        NODE_VALIDATION_CHECK(this, get_input_size() == 3, "Expected feature map, weights and bias");
        for (std::size_t i = 0; i < 3; ++i) {
            NODE_VALIDATION_CHECK(this, get_input_element_type(i) == ov::element::f32 &&
                                        get_input_partial_shape(i).is_static(), "Expected static FP32 inputs");
        }
        const auto *selected = geometry(get_input_shape(0));
        NODE_VALIDATION_CHECK(this, selected && get_input_shape(1) == (ov::Shape{3, 3, selected->channels}) &&
                                    get_input_shape(2) == (ov::Shape{selected->channels}),
                              "Unexpected MLFF upsampling input geometry");
        set_output_type(0, ov::element::f32,
                        ov::Shape{1, selected->height * selected->factor, selected->width * selected->factor,
                                  selected->channels});
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector &inputs) const override
    {
        check_new_args_count(this, inputs);
        return std::make_shared<ResizeDepthwise>(inputs);
    }

    bool visit_attributes(ov::AttributeVisitor &) override { return true; }
    bool has_evaluate() const override { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

    bool evaluate(ov::TensorVector &outputs, const ov::TensorVector &inputs) const override
    {
        const auto *selected = geometry(inputs[0].get_shape());
        if (!selected || !has_evaluate())
            return false;
        outputs[0].set_shape(get_output_shape(0));
        selected->run(inputs[0].data<const float>(), inputs[1].data<const float>(), inputs[2].data<const float>(),
                      outputs[0].data<float>());
        return true;
    }

private:
    struct Geometry {
        std::size_t height, width, channels, factor;
        void (*run)(const float *, const float *, const float *, float *);
    };

    static const Geometry *geometry(const ov::Shape &shape)
    {
        static constexpr Geometry supported[] = {
            {64, 112, 32, 2, Kernel<64, 112, 32, 2, mlff2_tile_width, 16>::run},
#ifdef PP_MLFF_RESIZE_PYRAMID
            {32, 56, 64, 2, Kernel<32, 56, 64, 2, 16, 16>::run},
            {16, 28, 96, 2, Kernel<16, 28, 96, 2, 14, 8>::run},
            {4, 7, 96, 8, Kernel<4, 7, 96, 8, 14, 8>::run},
            {8, 14, 128, 2, Kernel<8, 14, 128, 2, 14, 4>::run},
            {4, 7, 128, 4, Kernel<4, 7, 128, 4, 14, 4>::run},
            {4, 7, 256, 2, Kernel<4, 7, 256, 2, 14, 2>::run},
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

} // namespace mlff_resize_depthwise
