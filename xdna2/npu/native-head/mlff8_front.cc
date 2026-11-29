#include <aie_api/aie.hpp>
#include <algorithm>
#include <cstdint>
#include <utility>

namespace {
using BF = bfloat16;
using Acc = aie::accum<accfloat, 64>;
#if defined(PP_DPP_NECK)
constexpr int Width = 7, Height = 4, Block = 7, Rows = 1, Channels = 16;
#elif defined(PP_MLFF32_FRONT)
constexpr int Width = 14, Height = 8, Block = 14, Rows = 1;
#ifdef PP_MLFF32_HIGH
constexpr int Channels = 32, Input = 1024;
#define ppmatting_mlff32_pw ppmatting_mlff32_high_pw
#define ppmatting_mlff32_dw ppmatting_mlff32_high_dw
#else
constexpr int Channels = 64, Input = 256;
#define ppmatting_mlff32_pw ppmatting_mlff32_dpp_pw
#define ppmatting_mlff32_dw ppmatting_mlff32_dpp_dw
#endif
#elif defined(PP_MLFF16_HIGH)
constexpr int Width = 28, Height = 16, Block = 4, Rows = 1, Channels = 64;
constexpr int HighInput = 512;
#define ppmatting_mlff8_high_cached ppmatting_mlff16_high_cached
#elif defined(PP_MLFF16_FRONT)
constexpr int Width = 28, Height = 16, Block = 4, Rows = 2, Channels = 128;
constexpr int LowInput = 128, DppScale = 4;
#define ppmatting_mlff8_low ppmatting_mlff16_low
#define ppmatting_mlff8_dpp_pw ppmatting_mlff16_dpp_pw
#define ppmatting_mlff8_dpp_resize ppmatting_mlff16_dpp_resize
#else
constexpr int Width = 56, Height = 32, Block = 8, Rows = 2, Channels = 96;
constexpr int HighInput = 256, LowInput = 96, DppScale = 8;
#endif
constexpr int Window = Block + 2, HaloRows = Rows + 2;
constexpr int DppHeight = 4, DppWidth = 7;

template <int In>
constexpr int PanelStride = (64 + (In / 8) * 36 + 63) / 64 * 64;

template <int In, int Live>
inline aie::vector<BF, 64> pixels(const BF *source, int k)
{
    const auto load = [&](int i) {
        return aie::load_v<8>(source + std::min(i, Live - 1) * In + k);
    };
    return aie::concat(load(0), load(1), load(2), load(3), load(4), load(5), load(6), load(7));
}

template <int In, int Live>
__attribute__((noinline)) void accumulate_pw(const BF *__restrict input,
                                              const BF *__restrict weights, Acc *__restrict value)
{
    auto acc = *value;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> coefficients(
        reinterpret_cast<const bfp16ebs8 *>(weights));
#pragma clang loop unroll(disable)
    for (int k = 0; k < In; k += 8) {
        const auto a = ::to_v64bfp16ebs8(Acc(pixels<In, Live>(input, k)));
        acc = ::mac_8x8_8x8T_conf(a, coefficients.pop().to_native(), acc, false, 0, 0);
    }
    *value = acc;
}

#if defined(PP_MLFF16_PAIR)
template <int In, int Live>
__attribute__((noinline)) void accumulate_pair(const BF *__restrict input,
                                                const BF *__restrict left, const BF *__restrict right,
                                                Acc *__restrict values)
{
    auto first = values[0];
    auto second = values[1];
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> a(reinterpret_cast<const bfp16ebs8 *>(left));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> b(reinterpret_cast<const bfp16ebs8 *>(right));
#pragma clang loop unroll(disable)
    for (int k = 0; k < In; k += 8) {
        const auto v = ::to_v64bfp16ebs8(Acc(pixels<In, Live>(input, k)));
        first = ::mac_8x8_8x8T_conf(v, a.pop().to_native(), first, false, 0, 0);
        second = ::mac_8x8_8x8T_conf(v, b.pop().to_native(), second, false, 0, 0);
    }
    values[0] = first;
    values[1] = second;
}

template <int Live>
void store_pointwise(BF *output, const Acc &value)
{
    const auto v = value.to_vector<BF>();
    auto put = [&]<unsigned Lane>() {
        aie::store_v(output + Lane * Channels, v.template extract<8>(Lane));
    };
    [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
        (put.template operator()<Lanes>(), ...);
    }(std::make_integer_sequence<unsigned, Live>());
}

template <int In, int Live, bool Residual = false, int ResidualPitch = Channels>
void pointwise_pair(const BF *input, BF *output, const BF *weights, const BF *prior = nullptr)
{
    const auto bias0 = aie::load_v<8>(weights);
    const auto bias1 = aie::load_v<8>(weights + PanelStride<In>);
    alignas(aie::vector_decl_align) Acc sums[2] = {
        Acc(aie::concat(bias0, bias0, bias0, bias0, bias0, bias0, bias0, bias0)),
        Acc(aie::concat(bias1, bias1, bias1, bias1, bias1, bias1, bias1, bias1)),
    };
    accumulate_pair<In, Live>(input, weights + 64, weights + PanelStride<In> + 64, sums);
    if constexpr (Residual) {
        sums[0] = aie::add(sums[0], pixels<ResidualPitch, Live>(prior, 0));
        sums[1] = aie::add(sums[1], pixels<ResidualPitch, Live>(prior, 8));
    }
    store_pointwise<Live>(output, sums[0]);
    store_pointwise<Live>(output + 8, sums[1]);
}
#endif

template <int In, int Live>
void pointwise_group(const BF *input, BF *output, const BF *weights)
{
    const auto bias = aie::load_v<8>(weights);
    alignas(aie::vector_decl_align) Acc acc(aie::concat(bias, bias, bias, bias, bias, bias, bias, bias));
    accumulate_pw<In, Live>(input, weights + 64, &acc);
    const auto v = acc.to_vector<BF>();
    auto put = [&]<unsigned Lane>() {
        aie::store_v(output + Lane * Channels, v.template extract<8>(Lane));
    };
    [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
        (put.template operator()<Lanes>(), ...);
    }(std::make_integer_sequence<unsigned, Live>());
}

template <int In, int Pixels>
void pointwise_row(const BF *input, BF *target, const BF *weights)
{
#if defined(PP_MLFF16_PAIR)
    for (int c = 0; c < Channels; c += 16)
        pointwise_pair<In, Pixels>(input, target + c, weights + (c / 8) * PanelStride<In>);
#else
    for (int c = 0; c < Channels; c += 8) {
        const auto *matrix = weights + (c / 8) * PanelStride<In>;
        pointwise_group<In, std::min(Pixels, 8)>(input, target + c, matrix);
        if constexpr (Pixels > 8)
            pointwise_group<In, Pixels - 8>(input + 8 * In, target + c + 8 * Channels, matrix);
    }
#endif
}

inline bool inside(int y, int x)
{
    return static_cast<unsigned>(x) < Width && static_cast<unsigned>(y) < Height;
}

inline void clear(BF *p)
{
    for (int c = 0; c < Channels; c += 32)
        aie::store_v(p + c, aie::zeros<BF, 32>());
}

template <int Scale, int LowerWidth>
void resize_rows(const BF *__restrict lower, BF *__restrict upper, const BF *__restrict fraction,
                 int y0, int x0)
{
    constexpr int InputHeight = Height / Scale, InputWidth = Width / Scale;
    const int top = Scale == 2 ? y0 / Scale - 1 : 0;
    const int left = Scale == 2 ? x0 / Scale - 1 : 0;
    const auto index = [](int i, int limit) {
        const int point = 2 * i + 1 - Scale;
        const int start = point < 0 ? -1 : point / (Scale * 2);
        return std::pair(std::clamp(start, 0, limit - 1),
                         std::clamp(start + 1, 0, limit - 1));
    };
    for (int y = 0; y < HaloRows; ++y)
        for (int x = 0; x < Window; ++x) {
            const int yy = y0 + y - 1, xx = x0 + x - 1;
            auto *target = upper + (y * Window + x) * Channels;
            if (!inside(yy, xx)) {
                clear(target);
                continue;
            }
            const auto [above, below] = index(yy, InputHeight);
            const auto [before, after] = index(xx, InputWidth);
            const auto *ul = lower + ((above - top) * LowerWidth + before - left) * Channels;
            const auto *ur = lower + ((above - top) * LowerWidth + after - left) * Channels;
            const auto *dl = lower + ((below - top) * LowerWidth + before - left) * Channels;
            const auto *dr = lower + ((below - top) * LowerWidth + after - left) * Channels;
            const auto *mix = fraction + ((yy % Scale) * Scale + xx % Scale) * 4;
            for (int c = 0; c < Channels; c += 32) {
                auto sum = aie::mul(aie::load_v<32>(ul + c), mix[0]);
                sum = aie::mac(sum, aie::load_v<32>(ur + c), mix[1]);
                sum = aie::mac(sum, aie::load_v<32>(dl + c), mix[2]);
                sum = aie::mac(sum, aie::load_v<32>(dr + c), mix[3]);
                aie::store_v(target + c, sum.template to_vector<BF>());
            }
        }
}

void depthwise(const BF *__restrict source, BF *__restrict target, const BF *__restrict weights)
{
    for (int y = 0; y < Rows; ++y)
        for (int x = 0; x < Block; ++x)
            for (int c = 0; c < Channels; c += 32) {
                aie::accum<accfloat, 32> out(aie::load_v<32>(weights + 9 * Channels + c));
                for (int dy = 0; dy < 3; ++dy)
                    for (int dx = 0; dx < 3; ++dx)
                        out = aie::mac(out,
                            aie::load_v<32>(source + ((y + dy) * Window + x + dx) * Channels + c),
                            aie::load_v<32>(weights + (dy * 3 + dx) * Channels + c));
                aie::store_v(target + (y * Block + x) * Channels + c, aie::max(out.to_vector<BF>(), BF(0)));
            }
}
}

#if !defined(PP_DPP_NECK) && !defined(PP_MLFF32_FRONT) && !defined(PP_MLFF16_HIGH) && !defined(PP_MLFF16_FRONT)
extern "C" void ppmatting_mlff8_high(const BF *__restrict source, BF *__restrict target,
                                    const BF *__restrict pw, const BF *__restrict dw, int32_t y0, int32_t x0)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF upper[HaloRows * Window * Channels];
    for (int y = 0; y < HaloRows; ++y) {
        auto *line = upper + y * Window * Channels;
        pointwise_row<HighInput, Window>(source + y * Window * HighInput, line, pw);
        for (int x = 0; x < Window; ++x)
            if (!inside(y0 + y - 1, x0 + x - 1))
                clear(line + x * Channels);
    }
    depthwise(upper, target, dw);
}

#endif

#if !defined(PP_DPP_NECK) && !defined(PP_MLFF32_FRONT) && !defined(PP_MLFF16_FRONT)
extern "C" void ppmatting_mlff8_high_cached(const BF *__restrict source, BF *__restrict target,
                                           const BF *__restrict pw, const BF *__restrict dw,
                                           int32_t y0, int32_t x0, BF *__restrict upper)
{
#ifdef PP_MLFF16_TRACE
    event0();
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int y = 0; y < HaloRows; ++y) {
        auto *line = upper + y * Window * Channels;
        const auto *input = source + y * Window * HighInput;
        if (x0 == 0) {
            pointwise_row<HighInput, Window>(input, line, pw);
        } else {
            for (int c = 0; c < 2 * Channels; c += 32)
                aie::store_v(line + c, aie::load_v<32>(line + Block * Channels + c));
            pointwise_row<HighInput, Block>(input + 2 * HighInput, line + 2 * Channels, pw);
        }
        for (int x = 0; x < Window; ++x)
            if (!inside(y0 + y - 1, x0 + x - 1))
                clear(line + x * Channels);
    }
    depthwise(upper, target, dw);
#ifdef PP_MLFF16_TRACE
    event1();
#endif
}

#endif

#if !defined(PP_DPP_NECK) && !defined(PP_MLFF32_FRONT) && !defined(PP_MLFF16_HIGH)
extern "C" void ppmatting_mlff8_low(const BF *__restrict source, BF *__restrict target,
                                   const BF *__restrict pw, const BF *__restrict dw,
                                   int32_t y0, int32_t x0)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr int Small = Block / 2 + 2;
    alignas(aie::vector_decl_align) BF lower[3 * Small * Channels];
    alignas(aie::vector_decl_align) BF upper[HaloRows * Window * Channels];
    for (int y = 0; y < 3; ++y)
        pointwise_row<LowInput, Small>(source + y * Small * LowInput, lower + y * Small * Channels, pw);
    resize_rows<2, Small>(lower, upper, dw + 10 * Channels, y0, x0);
    depthwise(upper, target, dw);
}

extern "C" void ppmatting_mlff8_dpp_pw(const BF *__restrict source, BF *__restrict target,
                                      const BF *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int y = 0; y < DppHeight; ++y)
        pointwise_row<256, DppWidth>(source + y * DppWidth * 256, target + y * DppWidth * Channels, weights);
}

extern "C" void ppmatting_mlff8_dpp_resize(const BF *__restrict prepared, BF *__restrict target,
                                          const BF *__restrict dw, int32_t y0, int32_t x0)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF upper[HaloRows * Window * Channels];
    resize_rows<DppScale, DppWidth>(prepared, upper, dw + 10 * Channels, y0, x0);
    depthwise(upper, target, dw);
}
#endif

#ifdef PP_MLFF32_FRONT
extern "C" void ppmatting_mlff32_pw(const BF *__restrict src, BF *__restrict projected,
                                     const BF *__restrict weights, int32_t chunk)
{
    constexpr int Pixels = 7;
#ifdef PP_MLFF32_TRACE
    event0();
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
    pointwise_row<Input, Pixels>(src, projected + chunk * Pixels * Channels, weights);
#ifdef PP_MLFF32_TRACE
    event1();
#endif
}

namespace {
template <bool Pad>
void render_depthwise(const BF *src, BF *dst, const BF *dw)
{
    for (int y = 0; y < Height; ++y)
        for (int x = 0; x < Width; ++x)
            for (int c = 0; c < Channels; c += 32) {
                aie::accum<accfloat, 32> sum(aie::load_v<32>(dw + 9 * Channels + c));
                for (int ky = 0; ky < 3; ++ky)
                    for (int kx = 0; kx < 3; ++kx) {
                        const int iy = y + ky - 1, ix = x + kx - 1;
                        if constexpr (!Pad) {
                            if (!inside(iy, ix))
                                continue;
                        }
                        constexpr int Pitch = Pad ? Width + 2 : Width;
                        constexpr int Halo = Pad ? 1 : 0;
                        const auto *value = src + ((iy + Halo) * Pitch + ix + Halo) * Channels + c;
                        sum = aie::mac(sum, aie::load_v<32>(value), aie::load_v<32>(dw + (ky * 3 + kx) * Channels + c));
                    }
                aie::store_v(dst + (y * Width + x) * Channels + c, aie::max(sum.to_vector<BF>(), BF(0)));
            }
}
}
#if !defined(PP_MLFF32_HIGH)
extern "C" void ppmatting_dpp_output(const BF *__restrict src, BF *__restrict dst,
                                     const BF *__restrict weights)
{
    constexpr int RowWords = DppWidth * Channels;
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int row = 0; row < DppHeight; ++row) {
        auto *output = dst + row * RowWords;
        pointwise_row<256, DppWidth>(src + row * DppWidth * 256, output, weights);
        for (int i = 0; i < RowWords; i += 32)
            aie::store_v(output + i, aie::max(aie::load_v<32>(output + i), BF(0)));
    }
}
#endif

#ifdef PP_MLFF32_HIGH
extern "C" void ppmatting_mlff32_dw(const BF *__restrict projected, BF *__restrict target,
                                     const BF *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    render_depthwise<false>(projected, target, weights);
}
#else
extern "C" void ppmatting_mlff32_dw(const BF *__restrict projected, BF *__restrict target,
                                     const BF *__restrict weights, BF *__restrict resized)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto *coeff = weights + 10 * Channels;
    for (int y = -1; y <= Height; ++y) {
        for (int x = -1; x <= Width; ++x) {
            auto *dst = resized + ((y + 1) * (Width + 2) + x + 1) * Channels;
            if (!inside(y, x)) {
                clear(dst);
                continue;
            }
            const int top = (y - (y % 2 == 0)) / 2 - (y == 0);
            const int left = (x - (x % 2 == 0)) / 2 - (x == 0);
            const auto *mix = coeff + 4 * ((y % 2) * 2 + (x % 2));
            const int a = std::clamp(top, 0, DppHeight - 1) * DppWidth;
            const int b = std::clamp(top + 1, 0, DppHeight - 1) * DppWidth;
            const int p = std::clamp(left, 0, DppWidth - 1);
            const int q = std::clamp(left + 1, 0, DppWidth - 1);
            for (int c = 0; c < Channels; c += 32) {
                auto sum = aie::mul(aie::load_v<32>(projected + (a + p) * Channels + c), mix[0]);
                sum = aie::mac(sum, aie::load_v<32>(projected + (a + q) * Channels + c), mix[1]);
                sum = aie::mac(sum, aie::load_v<32>(projected + (b + p) * Channels + c), mix[2]);
                sum = aie::mac(sum, aie::load_v<32>(projected + (b + q) * Channels + c), mix[3]);
                aie::store_v(dst + c, sum.to_vector<BF>());
            }
        }
    }
    render_depthwise<true>(resized, target, weights);
}
#endif
#endif

#if defined(PP_DPP_MLP)
#ifndef PP_DPP_GRID
#error "Specify the transformer grid size"
#endif
namespace {
constexpr int Grid = PP_DPP_GRID;
constexpr unsigned GridBound = Grid;
#define PP_DPP_SYMBOL_I(kernel, grid) kernel##_##grid
#define PP_DPP_SYMBOL(kernel, grid) PP_DPP_SYMBOL_I(kernel, grid)
#ifdef PP_DPP_PACK_ACTIVATION
template <int In>
void pack_activation(const BF *source, BF *target)
{
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> sink(reinterpret_cast<bfp16ebs8 *>(target));
#pragma clang loop unroll(disable)
    for (int c = 0; c < In; c += 8) {
        const auto v = ::to_v64bfp16ebs8(Acc(pixels<In, Grid>(source, c)));
        sink << aie::block_vector<bfp16ebs8, 64>(v);
    }
    const auto guard = ::to_v64bfp16ebs8(aie::zeros<accfloat, 64>());
    sink << aie::block_vector<bfp16ebs8, 64>(guard);
    sink << aie::block_vector<bfp16ebs8, 64>(guard);
}

template <int In>
__attribute__((noinline)) void packed_pair(const BF *__restrict source,
                                          const BF *__restrict first, const BF *__restrict second,
                                          Acc *__restrict results)
{
    auto a = results[0], b = results[1];
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> values(reinterpret_cast<const bfp16ebs8 *>(source));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> left(reinterpret_cast<const bfp16ebs8 *>(first));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> right(reinterpret_cast<const bfp16ebs8 *>(second));
#pragma clang loop unroll(disable)
    for (int c = 0; c < In; c += 8) {
        const auto v = values.pop().to_native();
        a = ::mac_8x8_8x8T_conf(v, left.pop().to_native(), a, false, 0, 0);
        b = ::mac_8x8_8x8T_conf(v, right.pop().to_native(), b, false, 0, 0);
    }
    results[0] = a;
    results[1] = b;
}

template <int In, bool AddPrior>
void pointwise_cached(const BF *source, BF *target, const BF *weights, const BF *prior = nullptr)
{
    alignas(aie::vector_decl_align) BF cache[(In / 8 + 2) * 36];
    pack_activation<In>(source, cache);
    for (int c = 0; c < Channels; c += 16) {
        const auto *first = weights + (c / 8) * PanelStride<In>;
        const auto *second = first + PanelStride<In>;
        const auto a = aie::load_v<8>(first);
        const auto b = aie::load_v<8>(second);
        alignas(aie::vector_decl_align) Acc result[2] = {
            Acc(a.template grow_replicate<64>()), Acc(b.template grow_replicate<64>())
        };
        packed_pair<In>(cache, first + 64, second + 64, result);
        if constexpr (AddPrior) {
            result[0] = aie::add(result[0], pixels<Channels, Grid>(prior + c, 0));
            result[1] = aie::add(result[1], pixels<Channels, Grid>(prior + c, 8));
        }
        store_pointwise<Grid>(target + c, result[0]);
        store_pointwise<Grid>(target + c + 8, result[1]);
    }
}
#endif
}

extern "C" void PP_DPP_SYMBOL(ppmatting_dpp_expand, PP_DPP_GRID)(const BF *__restrict input, BF *__restrict projected,
                                     const BF *__restrict weights, int32_t row)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_DPP_PACK_ACTIVATION
    pointwise_cached<256, false>(input, projected + row * Grid * Channels, weights);
#else
    pointwise_row<256, Grid>(input, projected + row * Grid * Channels, weights);
#endif
}

extern "C" void PP_DPP_SYMBOL(ppmatting_dpp_depthwise, PP_DPP_GRID)(const BF *__restrict expanded, BF *__restrict output,
                                        const BF *__restrict weights, int32_t y)
{
    for (int x = 0; x < Grid; ++x) {
        for (int c = 0; c < Channels; c += 32) {
            aie::accum<accfloat, 32> sum(aie::load_v<32>(weights + 9 * Channels + c));
            for (int dy = -1; dy <= 1; ++dy) {
                if (unsigned(y + dy) >= GridBound)
                    continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (unsigned(x + dx) >= GridBound)
                        continue;
                    const auto *ptr = expanded + ((y + dy) * Grid + x + dx) * Channels + c;
                    const auto *coef = weights + ((dy + 1) * 3 + dx + 1) * Channels + c;
                    sum = aie::mac(sum, aie::load_v<32>(ptr), aie::load_v<32>(coef));
                }
            }
            auto bounded = aie::min(aie::max(sum.to_vector<BF>(), BF(0)), BF(6));
            aie::store_v(output + x * Channels + c, bounded);
        }
    }
}

extern "C" void PP_DPP_SYMBOL(ppmatting_dpp_contract, PP_DPP_GRID)(const BF *__restrict input, BF *__restrict output,
                                       const BF *__restrict weights, const BF *__restrict residual, int32_t row)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto *prior = residual + row * Grid * Channels;
#ifdef PP_DPP_PACK_ACTIVATION
    pointwise_cached<512, true>(input, output, weights, prior);
#else
    for (int c = 0; c < Channels; c += 16)
        pointwise_pair<512, Grid, true>(input, output + c, weights + c / 8 * PanelStride<512>, prior + c);
#endif
}
#endif

#ifdef PP_DPP_ATTN
#include "dpp_attention.h"
#endif


#ifdef PP_DPP_NECK
extern "C" void ppmatting_dpp_conv_mid(const BF *__restrict src, BF *__restrict out,
                                      const BF *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    pointwise_row<1856, 7>(src, out, weights);
}
#endif
