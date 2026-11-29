#include <aie_api/aie.hpp>
#include <utility>
#ifdef PP_COARSE_ATTENTION
#define PP_STATIC_ATTENTION
#include "spatial_attention.h"
#endif
#ifndef PP_COARSE_BLOCK
#define PP_COARSE_BLOCK 8
#endif

#ifdef PP_COARSE_MLFF2_LOW
#include "mlff2_pointwise.h"
#endif

namespace {
using BF16 = bfloat16;
#ifdef PP_COARSE_PACKED_MAC
using Mac = aie::accum<accfloat, 64>;

inline void accumulate(Mac &acc, v64bfp16ebs8 a, const BF16 *weight)
{
    const auto b = aie::load_v<64>(weight);
    const auto one = ::broadcast_one_to_v32bfloat16();
    const auto packed = ::to_v64bfp16ebs8(::mul_elem_64(b, ::concat(one, one)));
    acc = ::mac_8x8_8x8T_conf(a, packed, acc, false, 0, 0);
}
#else
using Mac = aie::mmul<8, 8, 8, BF16, BF16, accauto>;

inline void accumulate(Mac &acc, const aie::vector<BF16, 64> &a, const BF16 *weight)
{
    acc.mac(a, aie::load_v<64>(weight));
}
#endif
constexpr int Channels = 136;
constexpr int OutputWidth = PP_COARSE_BLOCK;
#ifdef PP_COARSE_ATTENTION
constexpr int InputWidth = OutputWidth + 6;
#ifdef PP_COARSE_SUMMARY_CARRY
constexpr int FrameWidth = 112;
constexpr int StripRows = 4;
using Attention = ppmatting::SpatialAttention<Channels, 64, InputWidth, 7, false, 3, OutputWidth, 1,
                                               true, FrameWidth / OutputWidth, StripRows>;
#elif defined(PP_MLFF_PACKED_ATTENTION)
using Attention = ppmatting::SpatialAttention<Channels, 64, InputWidth, 7, false, 3, 4, 1, true>;
#else
using Attention = ppmatting::SpatialAttention<Channels, 64, InputWidth, 7>;
#endif
#else
constexpr int InputWidth = OutputWidth + 2;
#endif
#ifdef PP_COARSE_CYCLES
constexpr int OutputPitch = 36;
#else
constexpr int OutputPitch = 32;
#endif
constexpr int Block = 8;
constexpr int Panel = 64;
constexpr int TapCount = 9 * Channels / Block;

inline aie::vector<BF16, 64> sample(const BF16 *p)
{
    if constexpr (OutputWidth == 4) {
        const auto last = aie::load_v<8>(p + 3 * Channels);
        return aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + Channels),
                           aie::load_v<8>(p + 2 * Channels), last, last, last, last, last);
    }
    return aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + Channels),
                       aie::load_v<8>(p + 2 * Channels), aie::load_v<8>(p + 3 * Channels),
                       aie::load_v<8>(p + 4 * Channels), aie::load_v<8>(p + 5 * Channels),
                       aie::load_v<8>(p + 6 * Channels), aie::load_v<8>(p + 7 * Channels));
}

template <class Acc>
inline void finish(BF16 *output, const Acc &a, const Acc &b, const Acc &c, const Acc &d)
{
    const auto r0 = aie::max(a.template to_vector<BF16>(), BF16(0));
    const auto r1 = aie::max(b.template to_vector<BF16>(), BF16(0));
    const auto r2 = aie::max(c.template to_vector<BF16>(), BF16(0));
    const auto r3 = aie::max(d.template to_vector<BF16>(), BF16(0));
    auto store = [&]<unsigned Pixel>() {
        const auto result = aie::concat(r0.template extract<8>(Pixel), r1.template extract<8>(Pixel),
                                        r2.template extract<8>(Pixel), r3.template extract<8>(Pixel));
        auto *destination = output + OutputPitch * Pixel;
#ifdef PP_COARSE_CYCLES
        aie::store_unaligned_v(destination, result);
        destination[32] = BF16(1);
#else
        aie::store_v(destination, result);
#endif
    };
    [&]<unsigned... Pixel>(std::integer_sequence<unsigned, Pixel...>) {
        (store.template operator()<Pixel>(), ...);
    }(std::make_integer_sequence<unsigned, OutputWidth>());
}

#ifdef PP_COARSE_NATIVE_WEIGHTS
inline void project(const BF16 *__restrict source, BF16 *__restrict output,
                    const BF16 *__restrict left, const BF16 *__restrict right)
{
    using Acc = aie::accum<accfloat, 64>;
    Acc a(aie::load_v<64>(left)), b(aie::load_v<64>(left + 64));
    Acc c(aie::load_v<64>(right)), d(aie::load_v<64>(right + 64));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> lo(reinterpret_cast<const bfp16ebs8 *>(left + 128));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> hi(reinterpret_cast<const bfp16ebs8 *>(right + 128));
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            const auto *pixel = source + (y * InputWidth + x) * Channels;
            for (int k = 0; k < Channels; k += Block) {
                const auto input = ::to_v64bfp16ebs8(Acc(sample(pixel + k)));
                a = ::mac_8x8_8x8T_conf(input, lo.pop().to_native(), a, false, 0, 0);
                b = ::mac_8x8_8x8T_conf(input, lo.pop().to_native(), b, false, 0, 0);
                c = ::mac_8x8_8x8T_conf(input, hi.pop().to_native(), c, false, 0, 0);
                d = ::mac_8x8_8x8T_conf(input, hi.pop().to_native(), d, false, 0, 0);
            }
        }
    finish(output, a, b, c, d);
}
#else
inline void project(const BF16 *__restrict source, BF16 *__restrict output,
                                          const BF16 *__restrict w0, const BF16 *__restrict w1,
                                          const BF16 *__restrict w2, const BF16 *__restrict w3)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    Mac a(aie::load_v<64>(w0 + TapCount * Panel));
    Mac b(aie::load_v<64>(w1 + TapCount * Panel));
    Mac c(aie::load_v<64>(w2 + TapCount * Panel));
    Mac d(aie::load_v<64>(w3 + TapCount * Panel));
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            const auto *pixel = source + (y * InputWidth + x) * Channels;
            for (int k = 0; k < Channels; k += Block) {
                const auto samples = sample(pixel + k);
#ifdef PP_COARSE_PACKED_MAC
                const auto input = ::to_v64bfp16ebs8(Mac(samples));
#else
                const auto &input = samples;
#endif
                accumulate(a, input, w0);
                accumulate(b, input, w1);
                accumulate(c, input, w2);
                accumulate(d, input, w3);
                w0 += Panel;
                w1 += Panel;
                w2 += Panel;
                w3 += Panel;
            }
        }
    finish(output, a, b, c, d);
}
#endif

#ifdef PP_COARSE_MLFF2_LOW
void project_low(BF16 *output, const BF16 *weights)
{
    using Acc = aie::accum<accfloat, 64>;
    Acc a(aie::load_v<64>(weights)), b(aie::load_v<64>(weights + 64));
    Acc c(aie::load_v<64>(weights + 128)), d(aie::load_v<64>(weights + 192));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> panels(
        reinterpret_cast<const bfp16ebs8 *>(weights + 256));
    for (int k = 0; k < 32; k += 8) {
        const auto input = ::to_v64bfp16ebs8(Acc(mlff2::sample<32, 8>(output, 0, k)));
        a = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), a, false, 0, 0);
        b = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), b, false, 0, 0);
        c = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), c, false, 0, 0);
        d = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), d, false, 0, 0);
    }
    const auto w = a.to_vector<BF16>();
    const auto x = b.to_vector<BF16>();
    const auto y = c.to_vector<BF16>();
    const auto z = d.to_vector<BF16>();
    const auto store = [&]<unsigned Lane>() {
        aie::store_v(output + Lane * 32, aie::concat(w.template extract<8>(Lane), x.template extract<8>(Lane),
                                                    y.template extract<8>(Lane), z.template extract<8>(Lane)));
    };
    [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
        (store.template operator()<Lanes>(), ...);
    }(std::make_integer_sequence<unsigned, 8>());
}
#endif

} // namespace

#ifdef PP_COARSE_ATTENTION
extern "C" void ppmatting_mlff4_attention(BF16 *__restrict source, BF16 *__restrict output,
                                        const BF16 *__restrict w0, const BF16 *__restrict w1
#ifndef PP_COARSE_NATIVE_WEIGHTS
                                        , const BF16 *__restrict w2, const BF16 *__restrict w3
#endif
#ifndef PP_COARSE_AUXILIARY_DMA
                                        , const BF16 *__restrict attention
#ifdef PP_COARSE_MLFF2_LOW
                                        , const BF16 *__restrict low_weights
#endif
#endif
#ifdef PP_COARSE_SUMMARY_CARRY
                                        , BF16 *__restrict summaries, int32_t patch_index,
                                        BF16 *__restrict previous_rows, int32_t stripe
#endif
                                        )
{
#ifdef PP_COARSE_AUXILIARY_DMA
    constexpr int ProjectionWords = 128 + (TapCount * 2 + 2) * 36;
    constexpr int AuxiliaryOffset = (ProjectionWords + 63) / 64 * 64;
    const auto *attention = w0 + AuxiliaryOffset;
    const auto *low_weights = w1 + AuxiliaryOffset;
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_COARSE_CYCLES
    const auto start = get_cycles();
#endif
#ifdef PP_COARSE_COLOR_BETWEEN
    // Front-end DMA writes the RGB branch next to the high branch. Restore
    // the aligned low branch in place before running the shared attention code.
    for (int n = 0; n < 7 * InputWidth; ++n) {
        auto *pixel = source + n * Channels + 64;
        const auto color = aie::load_v<8>(pixel);
        for (int channel = 0; channel < 64; channel += 8)
            aie::store_v(pixel + channel, aie::load_v<8>(pixel + channel + 8));
        aie::store_v(pixel + 64, color);
    }
#endif
#ifdef PP_COARSE_SUMMARY_CARRY
    Attention::apply(source, attention, summaries, patch_index != 0, nullptr,
                     previous_rows, patch_index, stripe != 0);
#else
    Attention::apply(source, attention);
#endif
#ifdef PP_COARSE_CYCLES
    const auto after_attention = get_cycles();
#endif
    const auto *patch = source + 2 * (InputWidth + 1) * Channels;
#ifdef PP_COARSE_NATIVE_WEIGHTS
    project(patch, output, w0, w1);
#ifdef PP_COARSE_MLFF2_LOW
    project_low(output, low_weights);
#endif
#else
    project(patch, output, w0, w1, w2, w3);
#endif
#ifdef PP_COARSE_CYCLES
    const unsigned counters[2] = {unsigned(after_attention - start), unsigned(get_cycles() - after_attention)};
    for (int k = 0; k < 2; ++k)
        for (int digit = 0; digit < 3; ++digit)
            output[OutputPitch * k + 33 + digit] = BF16((counters[k] >> (7 * digit)) & 127);
#endif
}
#else
extern "C" void ppmatting_mlff4_projection(const BF16 *__restrict source, BF16 *__restrict output,
                                          const BF16 *__restrict w0, const BF16 *__restrict w1,
                                          const BF16 *__restrict w2, const BF16 *__restrict w3)
{
    project(source, output, w0, w1, w2, w3);
}
#endif
