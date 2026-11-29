#include <aie_api/aie.hpp>
#include "activation/sigmoid_lut.h"
#include <utility>

namespace {
using BF16 = bfloat16;
using Mac = aie::mmul<4, 8, 8, BF16, BF16, accauto>;
constexpr int output_height = 8, output_width = 16;
constexpr int source_width = 22, mid_width = 20;
constexpr int source_channels = 24, mid_channels = 8;
constexpr int weights_first = 9 * 3 * 64;
constexpr int weights_second = 9 * 64;
constexpr int bias_first_offset = weights_first + weights_second;
constexpr int bias_second_offset = bias_first_offset + 32;
constexpr int projection_offset = bias_second_offset + 32;

template <int Channels>
inline aie::vector<BF16, 32> read_four(const BF16 *p)
{
    return aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + Channels),
                       aie::load_v<8>(p + 2 * Channels), aie::load_v<8>(p + 3 * Channels));
}

template <int Width, int Channels>
inline Mac conv(const BF16 *__restrict patch, const BF16 *__restrict weights,
                const aie::vector<BF16, 32>& bias)
{
    Mac acc(bias);
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            for (int channel = 0; channel < Channels; channel += 8) {
                acc.mac(read_four<Channels>(patch + (dy * Width + dx) * Channels + channel),
                        aie::load_v<64>(weights));
                weights += 64;
            }
        }
    }
    return acc;
}
}

__attribute__((always_inline)) static inline void
finish(const BF16 *__restrict mid, BF16 *__restrict matte, const BF16 *__restrict weights,
       const aie::vector<BF16, 32>& bias, const aie::vector<BF16, 8>& projection)
{
    for (int y = 0; y < output_height; ++y) {
        auto logits = aie::zeros<BF16, output_width>();
        for (int x = 0; x < output_width; x += 4) {
            const auto *patch = mid + (y * mid_width + x) * mid_channels;
            const auto second = aie::max(conv<mid_width, mid_channels>(patch,
                                   weights, bias).to_vector<BF16>(), BF16(0));
            for (int pixel = 0; pixel < 4; ++pixel) {
                const auto products = aie::mul(second.template extract<8>(pixel), projection);
                logits.set(BF16(aie::reduce_add(products.to_vector<float>())), x + pixel);
            }
        }
#ifdef PP_DEBUG_LOGITS
        aie::store_v(matte + y * output_width, logits);
#else
        aie::store_v(matte + y * output_width, sigmoid_lut_bf16(logits));
#endif
    }
}

__attribute__((always_inline)) static inline void
head_impl(const BF16 *__restrict source, BF16 *__restrict matte, const BF16 *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF16 mid[(output_height + 2) * mid_width * mid_channels];
    const auto bias_first = aie::load_v<32>(weights + bias_first_offset);
    const auto bias_second = aie::load_v<32>(weights + bias_second_offset);
    const auto projection = aie::load_v<8>(weights + projection_offset);

    for (int y = 0; y < output_height + 2; ++y) {
        for (int x = 0; x < mid_width; x += 4) {
            const auto *patch = source + (y * source_width + x) * source_channels;
            const auto first = aie::max(conv<source_width, source_channels>(patch, weights,
                                                           bias_first).to_vector<BF16>(), BF16(0));
            auto *row = mid + (y * mid_width + x) * mid_channels;
            // Channel 19 is absent from the convolution and holds the valid-image flag.
            for (int pixel = 0; pixel < 4; ++pixel) {
                const auto lane = first.template extract<8>(pixel);
                aie::store_v(row + pixel * mid_channels,
                             float(patch[(source_width + 1 + pixel) * source_channels + 19]) > 0
                                 ? lane : aie::zeros<BF16, 8>());
            }
        }
    }

    finish(mid, matte, weights + weights_first, bias_second, projection);
}

extern "C" void ppmatting_head(const BF16 *__restrict source, BF16 *__restrict matte,
                              const BF16 *__restrict weights)
{
    head_impl(source, matte, weights);
}

namespace {
constexpr int source_height = output_height + 4;
constexpr int low_width = source_width / 2 + 2;
#ifdef PP_PAIR_INPUT
constexpr int low_input_width = low_width + output_width / 2;
constexpr int color_input_width = source_width + output_width;
#else
constexpr int low_input_width = low_width;
constexpr int color_input_width = source_width;
#endif

// Pad the three groups of eight channels to the same vector alignment.
constexpr int native_plane_stride = ((color_input_width + 3) / 4 * 4) * 8;

template <bool OddX, bool OddY>
inline aie::vector<BF16, 16> interpolate(const BF16 *base)
{
    constexpr BF16 x0 = BF16(OddX ? 0.75f : 0.25f);
    constexpr BF16 x1 = BF16(OddX ? 0.25f : 0.75f);
    constexpr BF16 y0 = BF16(OddY ? 0.75f : 0.25f);
    constexpr BF16 y1 = BF16(OddY ? 0.25f : 0.75f);
    const auto *top = base + (OddY * low_input_width + OddX) * 16;
    const auto *bottom = top + low_input_width * 16;
    auto accum = aie::mul(aie::load_v<16>(top), BF16(float(x0) * float(y0)));
    accum = aie::mac(accum, aie::load_v<16>(top + 16), BF16(float(x1) * float(y0)));
    accum = aie::mac(accum, aie::load_v<16>(bottom), BF16(float(x0) * float(y1)));
    accum = aie::mac(accum, aie::load_v<16>(bottom + 16), BF16(float(x1) * float(y1)));
    return accum.to_vector<BF16>();
}

template <bool OddX, bool OddY, int ChannelStride = 8>
inline void expand_pixel(const BF16 *feature, const BF16 *rgb, BF16 *patch)
{
    const auto channels = float(rgb[3]) > 0 ? interpolate<OddX, OddY>(feature)
                                           : aie::zeros<BF16, 16>();
    aie::store_v(patch, channels.template extract<8>(0));
    aie::store_v(patch + ChannelStride, channels.template extract<8>(1));
    for (int channel = 0; channel < 4; ++channel) {
        patch[2 * ChannelStride + channel] = rgb[channel];
        patch[2 * ChannelStride + 4 + channel] = BF16(0);
    }
}

#ifdef PP_ROW_RING
template <bool OddY, int Width = source_width, bool Planar = false>
inline void expand_line(const BF16 *low, const BF16 *rgb, BF16 *dst)
{
    constexpr int channel_stride = Planar ? native_plane_stride : 8;
    constexpr int pixel_stride = Planar ? 8 : source_channels;
    for (int x = 0; x < Width / 2; ++x) {
        expand_pixel<false, OddY, channel_stride>(low + x * 16, rgb + 8 * x, dst + 2 * x * pixel_stride);
        expand_pixel<true, OddY, channel_stride>(low + x * 16, rgb + 8 * x + 4,
                                                dst + (2 * x + 1) * pixel_stride);
    }
}

template <int Channels>
inline void append_row(Mac& acc, const BF16 *row, const BF16 *weights)
{
    for (int dx = 0; dx < 3; ++dx)
        for (int channel = 0; channel < Channels; channel += 8) {
            acc.mac(read_four<Channels>(row + dx * Channels + channel),
                    aie::load_v<64>(weights));
            weights += 64;
        }
}

template <int Width = mid_width>
inline void first_line(const BF16 *top, const BF16 *center, const BF16 *bottom,
                       const BF16 *weights, const aie::vector<BF16, 32>& bias, BF16 *mid)
{
    constexpr int weight_row = 3 * 3 * 64;
    for (int x = 0; x < Width; x += 4) {
        const int offset = x * source_channels;
        Mac acc(bias);
        append_row<source_channels>(acc, top + offset, weights);
        append_row<source_channels>(acc, center + offset, weights + weight_row);
        append_row<source_channels>(acc, bottom + offset, weights + 2 * weight_row);
        const auto first = aie::max(acc.to_vector<BF16>(), BF16(0));
#ifdef PP_PACKED_FIRST
        auto *dst = mid + x * mid_channels;
        auto in_frame = [&](int lane) {
            return float(center[(x + lane + 1) * source_channels + 19]) > 0;
        };
        if (in_frame(0) && in_frame(3)) {
            aie::store_v(dst, first);
        } else {
            const auto zero = aie::zeros<BF16, 8>();
            aie::store_v(dst, in_frame(0) ? first.template extract<8>(0) : zero);
            aie::store_v(dst + 8, in_frame(1) ? first.template extract<8>(1) : zero);
            aie::store_v(dst + 16, in_frame(2) ? first.template extract<8>(2) : zero);
            aie::store_v(dst + 24, in_frame(3) ? first.template extract<8>(3) : zero);
        }
#else
        for (int pixel = 0; pixel < 4; ++pixel) {
            const auto lane = first.template extract<8>(pixel);
            aie::store_v(mid + (x + pixel) * mid_channels,
                         float(center[(x + pixel + 1) * source_channels + 19]) > 0
                             ? lane : aie::zeros<BF16, 8>());
        }
#endif
    }
}

#ifdef PP_MID_RING
template <int Width = output_width>
inline void finish_line(const BF16 *top, const BF16 *center, const BF16 *bottom,
                        const BF16 *weights, BF16 *matte, BF16 *right = nullptr)
{
    const auto bias = aie::load_v<32>(weights + bias_second_offset);
    const auto projection = aie::load_v<8>(weights + projection_offset);
    const auto *kernels = weights + weights_first;
    auto logits = aie::zeros<BF16, Width>();
    for (int x = 0; x < Width; x += 4) {
        const int offset = x * mid_channels;
        Mac acc(bias);
        append_row<mid_channels>(acc, top + offset, kernels);
        append_row<mid_channels>(acc, center + offset, kernels + 3 * 64);
        append_row<mid_channels>(acc, bottom + offset, kernels + 6 * 64);
        const auto second = aie::max(acc.to_vector<BF16>(), BF16(0));
#ifdef PP_PACKED_PROJECTION
        const auto products = aie::mul(second, aie::concat(projection, projection, projection, projection))
                                      .to_vector<float>();
        logits.set(BF16(aie::reduce_add(products.template extract<8>(0))), x);
        logits.set(BF16(aie::reduce_add(products.template extract<8>(1))), x + 1);
        logits.set(BF16(aie::reduce_add(products.template extract<8>(2))), x + 2);
        logits.set(BF16(aie::reduce_add(products.template extract<8>(3))), x + 3);
#else
        for (int pixel = 0; pixel < 4; ++pixel) {
            const auto products = aie::mul(second.template extract<8>(pixel), projection);
            logits.set(BF16(aie::reduce_add(products.to_vector<float>())), x + pixel);
        }
#endif
    }
    const auto store = [](BF16 *target, const aie::vector<BF16, output_width> &line) {
#ifdef PP_DEBUG_LOGITS
        aie::store_v(target, line);
#else
        aie::store_v(target, sigmoid_lut_bf16(line));
#endif
    };
    if constexpr (Width == output_width) {
        store(matte, logits);
    } else {
        store(matte, logits.template extract<output_width>(0));
        store(right, logits.template extract<output_width>(1));
    }
}

#if defined(PP_NATIVE_WIDE_HEAD)
constexpr int native_first = 1152, native_second = 512;
constexpr int native_mid_width = color_input_width - 2;
using WideAcc = aie::accum<accfloat, 64>;

template <int Channels, int Live = 8>
inline aie::vector<BF16, 64> read_eight(const BF16 *pixel)
{
    const auto at = [&](int lane) {
        return aie::load_v<8>(pixel + (lane < Live ? lane : Live - 1) * Channels);
    };
    return aie::concat(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
}

template <int Channels, int Live = 8>
__attribute__((noinline)) void native_conv(const BF16 *__restrict top, const BF16 *center,
                                            const BF16 *bottom, const BF16 *__restrict weights,
                                            WideAcc *__restrict output)
{
    auto acc = *output;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> blocks(
        reinterpret_cast<const bfp16ebs8 *>(weights));
    const BF16 *rows[] = {top, center, bottom};
    const auto accumulate = [&](const aie::vector<BF16, 64> &values) {
        const auto samples = ::to_v64bfp16ebs8(WideAcc(values));
        acc = ::mac_8x8_8x8T_conf(samples, blocks.pop().to_native(), acc, false, 0, 0);
    };
    if constexpr (Channels == mid_channels) {
        static_assert(Live == 8);
#pragma clang loop unroll(disable)
        for (const auto *row : rows) {
            const auto leading = aie::load_v<64>(row);
            const auto next = aie::load_v<16>(row + 64).template grow<64>();
            accumulate(leading);
            accumulate(aie::shuffle_down_fill(leading, next, 8));
            accumulate(aie::shuffle_down_fill(leading, next, 16));
        }
    } else {
        static_assert(Channels == source_channels);
        static_assert(native_plane_stride % aie::vector_ldst_align_elems_v<BF16, 64> == 0);
        const auto column = [&]<int Dx>(const BF16 *row) {
#pragma clang loop unroll(disable)
            for (int group = 0; group < Channels / 8; ++group) {
                const auto *plane = row + group * native_plane_stride;
                if constexpr (Live < 8) {
                    accumulate(read_eight<8, Live>(plane + Dx * 8));
                } else {
                    const auto leading = aie::load_v<64>(plane);
                    if constexpr (Dx == 0) {
                        accumulate(leading);
                    } else {
                        const auto next = aie::load_v<16>(plane + 64).template grow<64>();
                        accumulate(aie::shuffle_down_fill(leading, next, Dx * 8));
                    }
                }
            }
        };
#pragma clang loop unroll(disable)
        for (const auto *row : rows) {
            column.template operator()<0>(row);
            column.template operator()<1>(row);
            column.template operator()<2>(row);
        }
    }
    *output = acc;
}

template <int Channels, int Live = 8>
inline aie::vector<BF16, 64> native_result(const BF16 *top, const BF16 *center, const BF16 *bottom, const BF16 *weights)
{
    alignas(aie::vector_decl_align) WideAcc acc(aie::load_v<64>(weights));
    native_conv<Channels, Live>(top, center, bottom, weights + 64, &acc);
    return aie::max(acc.to_vector<BF16>(), BF16(0));
}

inline void native_first_line(const BF16 *top, const BF16 *center, const BF16 *bottom,
                              const BF16 *weights, BF16 *mid)
{
    auto batch = [&]<int Live>(int x) {
        const int offset = x * 8;
        const auto values = native_result<source_channels, Live>(top + offset, center + offset, bottom + offset, weights);
        const auto in_frame = [&](int lane) {
            return float(center[2 * native_plane_stride + (x + lane + 1) * 8 + 3]) > 0;
        };
        auto *output = mid + x * mid_channels;
        if (in_frame(0) && in_frame(Live - 1)) {
            aie::store_v(output, values.template extract<Live * 8>(0));
        } else {
            [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
                (aie::store_v(output + I * 8, in_frame(I) ? values.template extract<8>(I) : aie::zeros<BF16, 8>()), ...);
            }(std::make_integer_sequence<unsigned, Live>());
        }
    };
    for (int x = 0; x < native_mid_width - 4; x += 8)
        batch.template operator()<8>(x);
    batch.template operator()<4>(native_mid_width - 4);
}

inline void native_finish_line(const BF16 *top, const BF16 *center, const BF16 *bottom,
                               const BF16 *weights, BF16 *left, BF16 *right)
{
    const auto projection = aie::load_v<8>(weights + native_second);
    const auto repeated = projection.template grow_replicate<64>();
    auto logits = aie::zeros<BF16, 2 * output_width>();
    for (int x = 0; x < 2 * output_width; x += 8) {
        const int offset = x * mid_channels;
        const auto values = native_result<mid_channels>(top + offset, center + offset, bottom + offset, weights);
        const auto products = aie::mul(values, repeated).to_vector<float>();
        [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
            (logits.set(BF16(aie::reduce_add(products.template extract<8>(I))), x + I), ...);
        }(std::make_integer_sequence<unsigned, 8>());
    }
    aie::store_v(left, sigmoid_lut_bf16(logits.template extract<output_width>(0)));
    aie::store_v(right, sigmoid_lut_bf16(logits.template extract<output_width>(1)));
}
#endif

#endif

#endif

}

template <bool Both = false, bool Native = false>
__attribute__((always_inline)) static inline void
tail_impl(const BF16 *__restrict low, const BF16 *__restrict rgb, BF16 *__restrict matte,
          const BF16 *__restrict weights, BF16 *__restrict patch)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_ROW_RING
    constexpr int span = Both ? color_input_width : source_width;
    constexpr int middle = span - 2;
    constexpr int out = Both ? output_width * 2 : output_width;
    static_assert(!Native || Both);
    constexpr int row_elements = Native ? 3 * native_plane_stride : span * source_channels;
    constexpr int low_stride = low_input_width * 16;
    constexpr int color_stride = color_input_width * 4;
    constexpr int mid_elements = middle * mid_channels;
#ifdef PP_MID_RING
    alignas(aie::vector_decl_align) BF16 mid[3 * mid_elements];
    auto *mid_top = mid;
    auto *mid_center = mid + mid_elements;
    auto *mid_bottom = mid + 2 * mid_elements;
#else
    alignas(aie::vector_decl_align) BF16 mid[(output_height + 2) * mid_elements];
#endif
    const auto bias_first = aie::load_v<32>(weights + (Native ? 0 : bias_first_offset));
    auto *top = patch;
    auto *center = patch + row_elements;
    auto *bottom = patch + 2 * row_elements;
    auto produce = [&](const BF16 *a, const BF16 *b, const BF16 *c, int y) {
#ifdef PP_MID_RING
#if defined(PP_NATIVE_WIDE_HEAD)
        if constexpr (Native)
            native_first_line(a, b, c, weights, mid_bottom);
        else
#endif
            first_line<middle>(a, b, c, weights, bias_first, mid_bottom);
        if (y >= 2) {
            auto *line = matte + (y - 2) * output_width;
#if defined(PP_NATIVE_WIDE_HEAD)
            if constexpr (Native)
                native_finish_line(mid_top, mid_center, mid_bottom, weights + native_first,
                                   line, line + output_height * output_width);
            else
#endif
                finish_line<out>(mid_top, mid_center, mid_bottom, weights, line,
                                 Both ? line + output_height * output_width : nullptr);
        }
        auto *spare = mid_top;
        mid_top = mid_center;
        mid_center = mid_bottom;
        mid_bottom = spare;
#else
        first_line(a, b, c, weights, bias_first, mid + y * mid_elements);
#endif
    };
    expand_line<false, span, Native>(low, rgb, top);
    expand_line<true, span, Native>(low, rgb + color_stride, center);
    for (int pair = 1; pair < source_height / 2; ++pair) {
        expand_line<false, span, Native>(low + pair * low_stride, rgb + 2 * pair * color_stride, bottom);
        produce(top, center, bottom, 2 * pair - 2);
        expand_line<true, span, Native>(low + pair * low_stride, rgb + (2 * pair + 1) * color_stride, top);
        produce(center, bottom, top, 2 * pair - 1);
        auto *spare = bottom;
        bottom = center;
        center = top;
        top = spare;
    }
#ifndef PP_MID_RING
    finish(mid, matte, weights + weights_first, aie::load_v<32>(weights + bias_second_offset),
           aie::load_v<8>(weights + projection_offset));
#endif
#else
    for (int y = 0; y < source_height / 2; ++y) {
        for (int x = 0; x < source_width / 2; ++x) {
            const auto *feature = low + (y * low_input_width + x) * 16;
            const auto *color = rgb + (2 * y * color_input_width + 2 * x) * 4;
            auto *dst = patch + (2 * y * source_width + 2 * x) * source_channels;
            expand_pixel<false, false>(feature, color, dst);
            expand_pixel<true, false>(feature, color + 4, dst + source_channels);
            expand_pixel<false, true>(feature, color + color_input_width * 4,
                                      dst + source_width * source_channels);
            expand_pixel<true, true>(feature, color + (color_input_width + 1) * 4,
                                    dst + (source_width + 1) * source_channels);
        }
    }
#ifdef PP_DEBUG_PATCH
    for (int y = 0; y < output_height; ++y)
        for (int x = 0; x < output_width; ++x) {
            const int channel = (x + (y / 2) * 7 + (y % 2) * 3) % 20;
            matte[y * output_width + x] =
                patch[((y + 2) * source_width + x + 2) * source_channels + channel];
        }
#else
    head_impl(patch, matte, weights);
#endif
#endif
}


extern "C" void ppmatting_tail(const BF16 *__restrict low, const BF16 *__restrict rgb,
                              BF16 *__restrict matte, const BF16 *__restrict weights,
                              BF16 *__restrict patch)
{
    tail_impl(low, rgb, matte, weights, patch);
}

#ifdef PP_PAIR_INPUT
extern "C" void ppmatting_tail_rhs(const BF16 *__restrict low, const BF16 *__restrict rgb,
                                  BF16 *__restrict matte, const BF16 *__restrict weights,
                                  BF16 *__restrict patch)
{
    tail_impl(low + output_width / 2 * 16, rgb + output_width * 4, matte, weights, patch);
}
#endif

#ifdef PP_TIMERS
// The profiling artifact exposes timings in place of alpha.
extern "C" void ppmatting_tail_measure(const BF16 *__restrict low, const BF16 *__restrict,
                                      BF16 *__restrict matte, const BF16 *__restrict, BF16 *__restrict)
{
    constexpr int producer_part = 4 * low_input_width * 16;
    for (int i = 0; i < output_width * output_height; ++i)
        matte[i] = BF16(0);
    for (int i = 0; i < 6; ++i) {
        matte[i] = low[i];
        matte[6 + i] = low[producer_part + i];
    }
}
#endif

#ifdef PP_TAIL_PAIR
extern "C" void ppmatting_tail_pair(const BF16 *__restrict low, const BF16 *__restrict rgb,
                                   BF16 *__restrict matte, const BF16 *__restrict weights,
                                   BF16 *__restrict patch)
{
    for (int side = 0; side < 2; ++side)
        tail_impl(low + side * output_width / 2 * 16, rgb + side * output_width * 4,
                  matte + side * output_height * output_width, weights, patch);
}
#endif

#if defined(PP_TAIL_PAIR) && defined(PP_ROW_RING) && defined(PP_MID_RING)
extern "C" void ppmatting_tail_wide(const BF16 *__restrict low, const BF16 *__restrict rgb,
                                   BF16 *__restrict matte, const BF16 *__restrict weights,
                                   BF16 *__restrict scratch)
{
    tail_impl<true>(low, rgb, matte, weights, scratch);
}
#endif

#if defined(PP_NATIVE_WIDE_HEAD)
extern "C" void ppmatting_tail_native_wide(const BF16 *__restrict low, const BF16 *__restrict rgb,
                                         BF16 *__restrict matte, const BF16 *__restrict weights,
                                         BF16 *__restrict scratch)
{
    tail_impl<true, true>(low, rgb, matte, weights, scratch);
}
#endif

#if defined(PP_TAIL_PAIR) && defined(PP_TAIL_INSPECT)
extern "C" void ppmatting_tail_inspect(const BF16 *low, const BF16 *, BF16 *matte,
                                      const BF16 *, BF16 *)
{
    for (int side = 0; side < 2; ++side)
        for (int y = 0; y < output_height; ++y)
            for (int x = 0; x < output_width; ++x)
                matte[(side * output_height + y) * output_width + x] =
                    low[((y / 2) * low_input_width + side * output_width / 2 + x / 2) * 16];
}
#endif
