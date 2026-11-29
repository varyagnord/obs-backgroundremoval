#include <aie_api/aie.hpp>
#include <utility>
#include "spatial_attention.h"

namespace {
using BF16 = bfloat16;
using Mac = aie::mmul<8, 8, 8, BF16, BF16, accauto>;
constexpr int Channels = 72;
#ifdef PP_ATTENTION
constexpr int PayloadWidth = 23;
constexpr int SourceWidth = PayloadWidth + 4;
#else
constexpr int SourceWidth = 26;
#endif
constexpr int Width = 21;
constexpr int Rows = 4;
constexpr int PatchRows = Rows + 2;
constexpr int Out = 16;
constexpr int WeightElements = 9 * Channels * 8;
constexpr int Valid = 67;

inline aie::vector<BF16, 64> samples(const BF16 *p)
{
    return aie::concat(
        aie::load_v<8>(p), aie::load_v<8>(p + Channels),
        aie::load_v<8>(p + 2 * Channels), aie::load_v<8>(p + 3 * Channels),
        aie::load_v<8>(p + 4 * Channels), aie::load_v<8>(p + 5 * Channels),
        aie::load_v<8>(p + 6 * Channels), aie::load_v<8>(p + 7 * Channels));
}

#ifdef PP_ATTENTION
inline aie::vector<BF16, 64> samples_tail(const BF16 *p)
{
    const auto last = aie::load_v<8>(p + 4 * Channels);
    return aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + Channels),
                       aie::load_v<8>(p + 2 * Channels), aie::load_v<8>(p + 3 * Channels),
                       last, last, last, last);
}
#endif

inline bool valid(const BF16 *source, int y, int x)
{
    return float(source[((y + 1) * SourceWidth + x + 1) * Channels + Valid]) > 0;
}

template<class Accumulator>
__attribute__((always_inline)) inline void store_projection_block(
    BF16 *out, int x, const Accumulator& a, const Accumulator& b)
{
    const auto c = aie::max(a.template to_vector<BF16>(), BF16(0));
    const auto d = aie::max(b.template to_vector<BF16>(), BF16(0));
#ifdef PP_PROJECTION_LANES
    const auto [low, high] = aie::interleave_zip(c, d, 8);
    auto *dest = out + x * Out;
    aie::store_v(dest, low.template extract<16>(0));
    aie::store_v(dest + Out, low.template extract<16>(1));
    aie::store_v(dest + 2 * Out, low.template extract<16>(2));
    aie::store_v(dest + 3 * Out, low.template extract<16>(3));
    aie::store_v(dest + 4 * Out, high.template extract<16>(0));
    if (x + 8 <= Width) {
        aie::store_v(dest + 5 * Out, high.template extract<16>(1));
        aie::store_v(dest + 6 * Out, high.template extract<16>(2));
        aie::store_v(dest + 7 * Out, high.template extract<16>(3));
    }
#else
    for (int pixel = 0; pixel < 8 && x + pixel < Width; ++pixel) {
        aie::store_v(out + (x + pixel) * Out, c.template extract<8>(pixel));
        aie::store_v(out + (x + pixel) * Out + 8, d.template extract<8>(pixel));
    }
#endif
}

inline void project_line(const BF16 *__restrict row, BF16 *__restrict out,
                         const BF16 *__restrict left, const BF16 *__restrict right,
                         const aie::vector<BF16, 64>& bias_left,
                         const aie::vector<BF16, 64>& bias_right)
{
    for (int x = 0; x < Width; x += 8) {
#ifdef PP_TAIL_NATIVE_PROJECTION
        using Acc = aie::accum<accfloat, 64>;
        Acc a(bias_left), b(bias_right);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> panels(
            reinterpret_cast<const bfp16ebs8 *>(left + 64));
#else
        Mac a(bias_left);
        Mac b(bias_right);
        const auto *w0 = left;
        const auto *w1 = right;
#endif
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                for (int k = 0; k < Channels; k += 8) {
                    const auto *input = row + (dy * SourceWidth + x + dx) * Channels + k;
#ifdef PP_ATTENTION
                    const auto data = x + 8 > Width ? samples_tail(input) : samples(input);
#else
                    const auto data = samples(input);
#endif
#ifdef PP_TAIL_NATIVE_PROJECTION
                    const auto input_panel = ::to_v64bfp16ebs8(Acc(data));
                    a = ::mac_8x8_8x8T_conf(input_panel, panels.pop().to_native(), a, false, 0, 0);
                    b = ::mac_8x8_8x8T_conf(input_panel, panels.pop().to_native(), b, false, 0, 0);
#else
                    a.mac(data, aie::load_v<64>(w0));
                    b.mac(data, aie::load_v<64>(w1));
                    w0 += 64;
                    w1 += 64;
#endif
                }
            }
        }
        store_projection_block(out, x, a, b);
    }
}
}

template<class IsValid>
__attribute__((always_inline)) inline int projection_source_row(IsValid inside, int y)
{
    int sy = y;
    if (!inside(y, Width / 2)) {
        while (sy < Rows && !inside(sy, Width / 2))
            ++sy;
        if (sy == Rows) {
            sy = y - 1;
            while (sy > 0 && !inside(sy, Width / 2))
                --sy;
        }
    }
    return sy;
}

template<class IsValid>
__attribute__((always_inline)) inline void extend_projection_edges(BF16 *row, IsValid inside, int sy)
{
    // Resize uses edge extension. The convolution itself still sees zero padding.
    if (!inside(sy, 0)) {
        int x = 0;
        while (x < Width - 1 && !inside(sy, x))
            ++x;
        const auto border = aie::load_v<16>(row + x * Out);
        for (int i = 0; i < x; ++i)
            aie::store_v(row + i * Out, border);
    }
    if (!inside(sy, Width - 1)) {
        int x = Width - 1;
        while (x > 0 && !inside(sy, x))
            --x;
        const auto border = aie::load_v<16>(row + x * Out);
        for (int i = x + 1; i < Width; ++i)
            aie::store_v(row + i * Out, border);
    }
}


__attribute__((always_inline)) static inline void
project(const BF16 *__restrict source, BF16 *__restrict output,
        const BF16 *__restrict left, const BF16 *__restrict right)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_TAIL_NATIVE_PROJECTION
    const auto bias_left = aie::load_v<64>(left);
    const auto bias_right = aie::load_v<64>(right);
#else
    const auto bias_left = aie::load_v<64>(left + WeightElements);
    const auto bias_right = aie::load_v<64>(right + WeightElements);
#endif
    for (int y = 0; y < Rows; ++y) {
        const auto inside = [source](int row, int x) { return valid(source, row, x); };
        const int sy = projection_source_row(inside, y);
        auto *row = output + y * Width * Out;
        project_line(source + sy * SourceWidth * Channels, row,
                     left, right, bias_left, bias_right);

        extend_projection_edges(row, inside, sy);
    }
}


extern "C" void ppmatting_project(const BF16 *__restrict source, BF16 *__restrict output,
                                 const BF16 *__restrict left, const BF16 *__restrict right)
{
    project(source, output, left, right);
}

namespace {
using PixelGate = ppmatting::SpatialAttention<Channels, 32, SourceWidth, PatchRows + 4>;

#ifndef PP_ATTENTION
inline void gate_input(BF16 *__restrict source)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int position = 0; position < PatchRows * SourceWidth; position += 4) {
        auto logits = aie::zeros<BF16, 16>();
        static_assert((PatchRows * SourceWidth) % 4 == 0);
        for (int lane = 0; lane < 4; ++lane) {
            const auto *pixel = source + (position + lane) * Channels;
            logits.set(pixel[68], 4 * lane);
            logits.set(pixel[69], 4 * lane + 1);
            logits.set(pixel[70], 4 * lane + 2);
        }
        const auto weights = sigmoid_lut_bf16(logits);
        for (int lane = 0; lane < 4; ++lane) {
            auto *pixel = source + (position + lane) * Channels;
            PixelGate::gate_pixel(pixel, weights.get(4 * lane), weights.get(4 * lane + 1),
                       weights.get(4 * lane + 2));
        }
    }
}
}
#else
}
#endif

#ifndef PP_ATTENTION
extern "C" void ppmatting_project_gates(BF16 *__restrict source, BF16 *__restrict output,
                                       const BF16 *__restrict left, const BF16 *__restrict right)
{
    gate_input(source);
    project(source, output, left, right);
}
#endif

#ifdef PP_ATTENTION
namespace {
using Attention = ppmatting::SpatialAttention<Channels, 32, SourceWidth, PatchRows + 4>;
#ifdef PP_TAIL_SUMMARY_CARRY
using CachedAttention = ppmatting::SpatialAttention<Channels, 32, SourceWidth, PatchRows + 4, false, 3, 16, 1, true>;
using StripeAttention = ppmatting::SpatialAttention<Channels, 32, SourceWidth, PatchRows + 4, false, 3, 16, 1, true, 7, Rows>;
#endif
}

extern "C" void ppmatting_project_attention(BF16 *__restrict source, BF16 *__restrict output,
                                           const BF16 *__restrict left, const BF16 *__restrict right,
                                           const BF16 *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_PROJECTION_TRACE
    event0();
    __builtin_aie2p_sched_barrier();
#endif
#ifdef PP_TIMERS
    const auto start = get_cycles();
#endif
    Attention::apply(source, weights);
#ifdef PP_PROJECTION_TRACE
    __builtin_aie2p_sched_barrier();
    event1();
    event0();
    __builtin_aie2p_sched_barrier();
#endif
#ifdef PP_TIMERS
    const auto after_attention = get_cycles();
#endif
    project(source + 2 * (SourceWidth + 1) * Channels, output, left, right);
#ifdef PP_PROJECTION_TRACE
    __builtin_aie2p_sched_barrier();
    event1();
#endif
#ifdef PP_TIMERS
    const unsigned counts[2] = {unsigned(after_attention - start), unsigned(get_cycles() - after_attention)};
    for (int segment = 0; segment < 2; ++segment)
        for (int digit = 0; digit < 3; ++digit)
            output[segment * 3 + digit] = BF16((counts[segment] >> (digit * 7)) & 127);
#endif
}
#endif

#if defined(PP_ATTENTION) && defined(PP_STATIC_ATTENTION)
extern "C" void ppmatting_project_attention_pair(BF16 *__restrict source, BF16 *__restrict output,
                                                  const BF16 *__restrict left, const BF16 *__restrict right,
                                                  const BF16 *__restrict weights, int part)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    Attention::apply(source, weights);
    project(source + 2 * (SourceWidth + 1) * Channels, output + part * (Rows * Width * Out), left, right);
}
#endif

#ifdef PP_TAIL_SUMMARY_CARRY
extern "C" void ppmatting_project_attention_pair_cached(
    BF16 *__restrict source, BF16 *__restrict output,
    const BF16 *__restrict left, const BF16 *__restrict right,
    const BF16 *__restrict weights, BF16 *__restrict carry, int index, int part)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_PROJECTION_TRACE
    event0();
    __builtin_aie2p_sched_barrier();
#endif
    CachedAttention::apply(source, weights, carry, index != 0);
#ifdef PP_PROJECTION_TRACE
    __builtin_aie2p_sched_barrier();
    event1();
    event0();
    __builtin_aie2p_sched_barrier();
#endif
    project(source + 2 * (SourceWidth + 1) * Channels, output + part * (Rows * Width * Out), left, right);
#ifdef PP_PROJECTION_TRACE
    __builtin_aie2p_sched_barrier();
    event1();
#endif
}

namespace {
constexpr int RowPanels = 3 * (Channels / 8);
constexpr int PanelWords = 36; // One 72-byte BFP16 EBS8 panel.
constexpr int GuardPanels = 2;
constexpr int CacheRowWords = ((RowPanels + GuardPanels) * PanelWords + 63) / 64 * 64;
using ProjectionAcc = aie::accum<accfloat, 64>;
using PanelInput = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;

__attribute__((noinline)) void project_cached(
    const BF16 *__restrict source, BF16 *__restrict output,
    const BF16 *__restrict left, const BF16 *__restrict right, BF16 *__restrict cache)
{
    const auto inside = [&](int y, int x) {
        return __builtin_bit_cast(uint16_t, source[((y + 1) * SourceWidth + x + 1) * Channels + Valid]) != 0;
    };
    int rows[Rows];
    for (int y = 0; y < Rows; ++y) {
        rows[y] = projection_source_row(inside, y);
    }
    const auto bias_left = aie::load_v<64>(left);
    const auto bias_right = aie::load_v<64>(right);
    for (int x = 0; x < Width; x += 8) {
#pragma clang loop unroll(disable)
        for (int y = 0; y < Rows; ++y) {
            ProjectionAcc a(bias_left), b(bias_right);
            PanelInput panels(reinterpret_cast<const bfp16ebs8 *>(left + 64));
            const auto mac = [&](v64bfp16ebs8 input) {
                a = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), a, false, 0, 0);
                b = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), b, false, 0, 0);
            };
#pragma clang loop unroll(disable)
            for (int dy = 0; dy < 3; ++dy) {
                const int index = rows[y] + dy;
                auto *saved = cache + (static_cast<unsigned>(index) % 2) * CacheRowWords;
                // The prior output row packed this input row before advancing.
                if (y > 0 && dy < 2 && rows[y] == rows[y - 1] + 1) {
                    PanelInput replay(reinterpret_cast<const bfp16ebs8 *>(saved));
#pragma clang loop unroll(disable)
                    for (int panel = 0; panel < RowPanels; ++panel)
                        mac(replay.pop().to_native());
                    continue;
                }
                const auto *input = source + (index * SourceWidth + x) * Channels;
                using Panel = aie::block_vector<bfp16ebs8, 64>;
                aie::block_vector_output_buffer_stream<bfp16ebs8, 64> record(
                    reinterpret_cast<bfp16ebs8 *>(saved));
                for (int dx = 0; dx < 3; ++dx)
                    for (int k = 0; k < Channels; k += 8) {
                        const auto *pixel = input + dx * Channels + k;
                        const auto pixels = x + 8 > Width ? samples_tail(pixel) : samples(pixel);
                        const auto packed = ::to_v64bfp16ebs8(ProjectionAcc(pixels));
                        record << Panel(packed);
                        mac(packed);
                    }
                for (int guard = 0; guard < GuardPanels; ++guard)
                    record << ProjectionAcc(aie::zeros<BF16, 64>());
            }
            auto *out = output + y * Width * Out;
            store_projection_block(out, x, a, b);
        }
    }
    for (int y = 0; y < Rows; ++y) {
        const int sy = rows[y];
        auto *row = output + y * Width * Out;
        extend_projection_edges(row, inside, sy);
    }
}
}

extern "C" void ppmatting_project_attention_vertical(
    BF16 *__restrict source, BF16 *__restrict output,
    const BF16 *__restrict left, const BF16 *__restrict right, const BF16 *__restrict weights,
    BF16 *__restrict horizontal, int patch, int part, BF16 *__restrict vertical, int previous_band,
    BF16 *__restrict panel_cache)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_PROJECTION_TRACE
    event0();
    __builtin_aie2p_sched_barrier();
#endif
    StripeAttention::apply(source, weights, horizontal, patch != 0, nullptr, vertical, patch, previous_band != 0);
#ifdef PP_PROJECTION_TRACE
    __builtin_aie2p_sched_barrier();
    event1();
    event0();
    __builtin_aie2p_sched_barrier();
#endif
    project_cached(source + 2 * (SourceWidth + 1) * Channels, output + part * Rows * Width * Out,
                   left, right, panel_cache);
#ifdef PP_PROJECTION_TRACE
    __builtin_aie2p_sched_barrier();
    event1();
#endif
}
#endif
