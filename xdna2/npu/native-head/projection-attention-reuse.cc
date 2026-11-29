#include <aie_api/aie.hpp>
#include "activation/sigmoid_lut.h"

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

inline void project_line(const BF16 *__restrict row, BF16 *__restrict out,
                         const BF16 *__restrict left, const BF16 *__restrict right,
                         const aie::vector<BF16, 64>& bias_left,
                         const aie::vector<BF16, 64>& bias_right)
{
    for (int x = 0; x < Width; x += 8) {
        Mac a(bias_left);
        Mac b(bias_right);
        const auto *w0 = left;
        const auto *w1 = right;
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                for (int k = 0; k < Channels; k += 8) {
                    const auto *input = row + (dy * SourceWidth + x + dx) * Channels + k;
#ifdef PP_ATTENTION
                    const auto data = x + 8 > Width ? samples_tail(input) : samples(input);
#else
                    const auto data = samples(input);
#endif
                    a.mac(data, aie::load_v<64>(w0));
                    b.mac(data, aie::load_v<64>(w1));
                    w0 += 64;
                    w1 += 64;
                }
            }
        }
        const auto c = aie::max(a.to_vector<BF16>(), BF16(0));
        const auto d = aie::max(b.to_vector<BF16>(), BF16(0));
        for (int pixel = 0; pixel < 8 && x + pixel < Width; ++pixel) {
            aie::store_v(out + (x + pixel) * Out, c.template extract<8>(pixel));
            aie::store_v(out + (x + pixel) * Out + 8, d.template extract<8>(pixel));
        }
    }
}
}

__attribute__((always_inline)) static inline void
project(const BF16 *__restrict source, BF16 *__restrict output,
        const BF16 *__restrict left, const BF16 *__restrict right)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto bias_left = aie::load_v<64>(left + WeightElements);
    const auto bias_right = aie::load_v<64>(right + WeightElements);
    for (int y = 0; y < Rows; ++y) {
        int sy = y;
        if (!valid(source, y, Width / 2)) {
            while (sy < Rows && !valid(source, sy, Width / 2))
                ++sy;
            if (sy == Rows) {
                sy = y - 1;
                while (sy > 0 && !valid(source, sy, Width / 2))
                    --sy;
            }
        }
        auto *row = output + y * Width * Out;
        project_line(source + sy * SourceWidth * Channels, row,
                     left, right, bias_left, bias_right);

        // Resize uses edge extension. The convolution itself still sees zero padding.
        if (!valid(source, sy, 0)) {
            int x = 0;
            while (x < Width - 1 && !valid(source, sy, x))
                ++x;
            const auto border = aie::load_v<16>(row + x * Out);
            for (int i = 0; i < x; ++i)
                aie::store_v(row + i * Out, border);
        }
        if (!valid(source, sy, Width - 1)) {
            int x = Width - 1;
            while (x > 0 && !valid(source, sy, x))
                --x;
            const auto border = aie::load_v<16>(row + x * Out);
            for (int i = x + 1; i < Width; ++i)
                aie::store_v(row + i * Out, border);
        }
    }
}


extern "C" void ppmatting_project(const BF16 *__restrict source, BF16 *__restrict output,
                                 const BF16 *__restrict left, const BF16 *__restrict right)
{
    project(source, output, left, right);
}

namespace {
inline void gate_section(BF16 *__restrict position, int length, BF16 scale)
{
    for (int c = 0; c < length; c += 8) {
        const auto activation = aie::load_v<8>(position + c);
        aie::store_v(position + c, aie::mul(activation, scale).to_vector<BF16>());
    }
}

inline void gate_pixel(BF16 *pixel, BF16 a, BF16 b, BF16 c)
{
    gate_section(pixel, 32, a);
    gate_section(pixel + 32, 32, b);
    for (int channel = 64; channel < 67; ++channel)
        pixel[channel] = BF16(float(pixel[channel]) * float(c));
}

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
            gate_pixel(pixel, weights.get(4 * lane), weights.get(4 * lane + 1),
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
constexpr int AttnRows = PatchRows + 4;
constexpr int SummaryWidth = SourceWidth;
constexpr int MidWidth = SourceWidth - 2;
constexpr int AttnChannels = 8;
constexpr int AttnPitch = 40;
constexpr int AttnWeightLength = 9 * 64;
constexpr int AttnBiasLength = 64;

void summarize(const BF16 *source, BF16 *summary)
{
    for (int x = 0; x < SourceWidth; ++x) {
        const auto *pixel = source + x * Channels;
        auto values = aie::zeros<BF16, AttnChannels>();
        for (int g = 0; g < 2; ++g) {
            const auto activations = aie::load_unaligned_v<32>(pixel + g * 32);
            const auto lifted = aie::accum<accfloat, 32>(activations).to_vector<float>();
            values.set(BF16(aie::reduce_add(lifted) * (1.0f / 32)), 2 * g);
            values.set(aie::reduce_max(activations), 2 * g + 1);
        }
        const float a = float(pixel[64]), b = float(pixel[65]), c = float(pixel[66]);
        values.set(BF16((a + b + c) * (1.0f / 3)), 4);
        values.set(BF16(a > b ? (a > c ? a : c) : (b > c ? b : c)), 5);
        aie::store_v(summary + x * AttnChannels, values);
    }
}

__attribute__((always_inline)) inline aie::vector<BF16, 64>
attention_conv(const BF16 *upper, const BF16 *middle, const BF16 *lower,
               const BF16 *weights, const aie::vector<BF16, 64>& bias)
{
    Mac acc(bias);
    const BF16 *lines[3] = {upper, middle, lower};
    for (int y = 0; y < 3; ++y) {
        const auto leading = aie::load_v<64>(lines[y]);
        const auto next = aie::load_v<16>(lines[y] + 64).template grow<64>();
        acc.mac(leading, aie::load_v<64>(weights));
        acc.mac(aie::shuffle_down_fill(leading, next, 8), aie::load_v<64>(weights + 64));
        acc.mac(aie::shuffle_down_fill(leading, next, 16), aie::load_v<64>(weights + 128));
        weights += 192;
    }
    return acc.to_vector<BF16>();
}

__attribute__((always_inline)) inline void attention(BF16 *source, const BF16 *weights)
{
    alignas(aie::vector_decl_align) BF16 summaries[3][AttnPitch * AttnChannels];
    alignas(aie::vector_decl_align) BF16 middle[3][AttnPitch * AttnChannels];
    const auto bias1 = aie::load_v<AttnBiasLength>(weights + AttnWeightLength);
    const auto *weights2 = weights + AttnWeightLength + AttnBiasLength;
    const auto bias2 = aie::load_v<AttnBiasLength>(weights2 + AttnWeightLength);
    constexpr int src_row = SourceWidth * Channels;
    for (int y = 0; y < AttnRows; ++y) {
        auto *summary = summaries[y % 3];
        summarize(source + y * src_row, summary);
        for (int x = SummaryWidth; x < AttnPitch; ++x)
            aie::store_v(summary + x * AttnChannels, aie::zeros<BF16, AttnChannels>());
        if (y < 2)
            continue;
        auto *mid = middle[(y - 2) % 3];
        const auto *validity = source + (y - 1) * src_row;
        for (int base = 0; base < MidWidth; base += 8) {
            const int offset = base * AttnChannels;
            const auto values = aie::max(attention_conv(
                            summaries[(y - 2) % 3] + offset, summaries[(y - 1) % 3] + offset,
                            summary + offset, weights, bias1), BF16(0));
            for (int n = 0; n < 8; ++n) {
                const int x = base + n;
                const bool valid = x < MidWidth && float(validity[(x + 1) * Channels + Valid]) > 0;
                aie::store_v(mid + x * AttnChannels, valid ? values.template extract<AttnChannels>(n)
                                                         : aie::zeros<BF16, AttnChannels>());
            }
        }
        for (int x = (MidWidth + 7) / 8 * 8; x < AttnPitch; ++x)
            aie::store_v(mid + x * AttnChannels, aie::zeros<BF16, AttnChannels>());
        if (y < 4)
            continue;
        auto *source_row = source + (y - 2) * src_row + 2 * Channels;
        for (int base = 0; base < PayloadWidth; base += 8) {
            const int offset = base * AttnChannels;
            const auto values = attention_conv(middle[(y - 4) % 3] + offset,
                    middle[(y - 3) % 3] + offset, mid + offset, weights2, bias2);
            for (int half = 0; half < 2; ++half) {
                auto logits = aie::zeros<BF16, 16>();
                for (int n = 0; n < 4; ++n)
                    for (int c = 0; c < 3; ++c)
                        logits.set(values.get((half * 4 + n) * AttnChannels + c), n * 4 + c);
                const auto scales = sigmoid_lut_bf16(logits);
                for (int n = 0; n < 4; ++n) {
                    const int x = base + half * 4 + n;
                    if (x < PayloadWidth)
                        gate_pixel(source_row + x * Channels, scales.get(n * 4),
                                   scales.get(n * 4 + 1), scales.get(n * 4 + 2));
                }
            }
        }
    }
}
}

extern "C" void ppmatting_project_attention(BF16 *__restrict source, BF16 *__restrict output,
                                           const BF16 *__restrict left, const BF16 *__restrict right,
                                           const BF16 *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_TIMERS
    const auto start = get_cycles();
#endif
    attention(source, weights);
#ifdef PP_TIMERS
    const auto after_attention = get_cycles();
#endif
    project(source + 2 * (SourceWidth + 1) * Channels, output, left, right);
#ifdef PP_TIMERS
    const unsigned counts[2] = {unsigned(after_attention - start), unsigned(get_cycles() - after_attention)};
    for (int segment = 0; segment < 2; ++segment)
        for (int digit = 0; digit < 3; ++digit)
            output[segment * 3 + digit] = BF16((counts[segment] >> (digit * 7)) & 127);
#endif
}
#endif
