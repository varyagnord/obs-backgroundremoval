#include <aie_api/aie.hpp>

namespace {
using BF16 = bfloat16;
constexpr int InputChannels = 68;
constexpr int OutputChannels = 72;
constexpr int Width = 27;
constexpr int Weight32 = 10 * 32;

template <int Lanes, int Offset>
inline aie::vector<BF16, Lanes> convolve(const BF16 *top, const BF16 *center, const BF16 *bottom,
                                       const BF16 *__restrict weights)
{
    aie::accum<accfloat, Lanes> acc(aie::load_v<Lanes>(weights + 9 * Lanes));
    const BF16 *rows[3] = {top + Offset, center + Offset, bottom + Offset};
    for (int dy = 0; dy < 3; ++dy)
        for (int dx = 0; dx < 3; ++dx)
            acc = aie::mac(acc, aie::load_unaligned_v<Lanes>(rows[dy] + dx * InputChannels),
                           aie::load_v<Lanes>(weights + (dy * 3 + dx) * Lanes));
    return aie::max(acc.template to_vector<BF16>(), BF16(0));
}
}

extern "C" void ppmatting_depthwise(const BF16 *__restrict top,
                                   const BF16 *__restrict center,
                                   const BF16 *__restrict bottom,
                                   BF16 *__restrict cooked,
                                   const BF16 *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int x = 0; x < Width; ++x) {
        const int offset = x * InputChannels;
        const auto valid = center[offset + InputChannels + 67];
        auto *out = cooked + x * OutputChannels;
        if (float(valid) <= 0) {
            aie::store_unaligned_v(out, aie::zeros<BF16, 32>());
            aie::store_unaligned_v(out + 32, aie::zeros<BF16, 32>());
            aie::store_v(out + 64, aie::zeros<BF16, 8>());
            continue;
        }
        aie::store_unaligned_v(out, convolve<32, 0>(top + offset, center + offset, bottom + offset, weights));
        aie::store_unaligned_v(out + 32, convolve<32, 32>(top + offset, center + offset, bottom + offset,
                                                         weights + Weight32));
        const auto rgb = convolve<8, 60>(top + offset, center + offset, bottom + offset, weights + 2 * Weight32);
        aie::store_v(out + 64, aie::shuffle_down_fill(rgb, aie::zeros<BF16, 8>(), 4));
        out[67] = valid;
    }
}

extern "C" void ppmatting_depthwise_identity(const BF16 *, const BF16 *center, const BF16 *,
                                            BF16 *cooked, const BF16 *)
{
    for (int x = 0; x < Width; ++x) {
        const auto *src = center + (x + 1) * InputChannels;
        auto *dst = cooked + x * OutputChannels;
        for (int channel = 0; channel < InputChannels; ++channel)
            dst[channel] = src[channel];
        for (int channel = InputChannels; channel < OutputChannels; ++channel)
            dst[channel] = BF16(0);
    }
}

extern "C" void ppmatting_inspect_cooked(const BF16 *cooked, BF16 *out, const BF16 *,
                                        const BF16 *, const BF16 *)
{
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 16; ++x) {
            const int channel = (x + 19 * y) % 68;
            out[(y * 21 + x) * 16] = cooked[((y + 5) * Width + x + 5) * OutputChannels + channel];
        }
}
