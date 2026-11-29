#include "mlff2_pointwise.h"
#include <cstdint>
#include <utility>

namespace {
using BF16 = bfloat16;
constexpr int HighPitch = 96;
constexpr int HighWidth = 29;
constexpr int LowPitch = 64;
constexpr int LowWidth = 16;
constexpr int LowRows = 10;
using mlff2::Matrix;

template <int Pitch, int Width>
inline void apply_pointwise(BF16 *row, const BF16 *weights)
{
    mlff2::project<Pitch, Width>(row, row, weights);
}

inline bool valid(const BF16 *p)
{
    return float(p[32]) > 0.0f;
}

template <bool OddX, bool OddY>
inline aie::vector<BF16, 32> resize(const BF16 *low)
{
    constexpr float a = OddX ? 0.75f : 0.25f;
    constexpr float b = OddX ? 0.25f : 0.75f;
    constexpr float c = OddY ? 0.75f : 0.25f;
    constexpr float d = OddY ? 0.25f : 0.75f;
    const BF16 *top = low + (OddY * LowWidth + OddX) * LowPitch;
    const BF16 *bottom = top + LowWidth * LowPitch;
    if (!valid(top) && !valid(top + LowPitch))
        top = bottom;
    if (!valid(bottom) && !valid(bottom + LowPitch))
        bottom = top;
    const BF16 *left_top = valid(top) ? top : top + LowPitch;
    const BF16 *right_top = valid(top + LowPitch) ? top + LowPitch : top;
    const BF16 *left_bottom = valid(bottom) ? bottom : bottom + LowPitch;
    const BF16 *right_bottom = valid(bottom + LowPitch) ? bottom + LowPitch : bottom;
    auto acc = aie::mul(aie::load_v<32>(left_top), BF16(a * c));
    acc = aie::mac(acc, aie::load_v<32>(right_top), BF16(b * c));
    acc = aie::mac(acc, aie::load_v<32>(left_bottom), BF16(a * d));
    acc = aie::mac(acc, aie::load_v<32>(right_bottom), BF16(b * d));
    return acc.to_vector<BF16>();
}

template <bool OddX, bool OddY>
inline void finish_pixel(BF16 *pixel, const BF16 *low, const BF16 *rgb_weights)
{
    const BF16 marker = pixel[35];
    if (float(marker) <= 0.0f) {
        aie::store_v(pixel, aie::zeros<BF16, 32>());
        aie::store_v(pixel + 32, aie::zeros<BF16, 32>());
        aie::store_v(pixel + 64, aie::zeros<BF16, 8>());
        return;
    }
    aie::accum<accfloat, 8> color(aie::load_v<8>(rgb_weights + 24));
    color = aie::mac(color, aie::load_v<8>(rgb_weights), pixel[32]);
    color = aie::mac(color, aie::load_v<8>(rgb_weights + 8), pixel[33]);
    color = aie::mac(color, aie::load_v<8>(rgb_weights + 16), pixel[34]);
    aie::store_v(pixel + 64, color.to_vector<BF16>());
    pixel[67] = marker;
    aie::store_v(pixel + 32, resize<OddX, OddY>(low));
}

template <bool OddY>
inline void upsample_row(BF16 *row, const BF16 *low, const BF16 *rgb_weights, int y)
{
    const auto *block = low + y / 2 * LowWidth * LowPitch;
    for (int pair = 0; pair < HighWidth / 2; ++pair) {
        auto *pixel = row + pair * 2 * HighPitch;
        const auto *source = block + pair * LowPitch;
        finish_pixel<false, OddY>(pixel, source, rgb_weights);
        finish_pixel<true, OddY>(pixel + HighPitch, source, rgb_weights);
    }
    finish_pixel<false, OddY>(row + (HighWidth - 1) * HighPitch,
                              block + (HighWidth / 2) * LowPitch, rgb_weights);
}
}

extern "C" void ppmatting_mlff2_low(BF16 *__restrict low, const BF16 *__restrict coeff)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int y = 0; y < LowRows; ++y)
        apply_pointwise<LowPitch, LowWidth>(low + y * LowWidth * LowPitch, coeff + Matrix);
}

extern "C" void ppmatting_mlff2_row(BF16 *__restrict high, const BF16 *__restrict low,
                                   const BF16 *__restrict coeff, int32_t y)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    apply_pointwise<HighPitch, HighWidth>(high, coeff);
    const auto *rgb_weights = coeff + 2 * Matrix;
    if (y & 1)
        upsample_row<true>(high, low, rgb_weights, y);
    else
        upsample_row<false>(high, low, rgb_weights, y);
}

namespace {
void write_cycles(BF16 *dest, unsigned cycles)
{
    for (int i = 0; i < 3; ++i)
        dest[i] = BF16((cycles >> (7 * i)) & 127);
}
}

extern "C" void ppmatting_mlff2_low_timed(BF16 *low, const BF16 *coeff)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto start = get_cycles();
    for (int y = 0; y < LowRows; ++y)
        apply_pointwise<LowPitch, LowWidth>(low + y * LowWidth * LowPitch, coeff + Matrix);
    write_cycles(low + 33, unsigned(get_cycles() - start));
}

extern "C" void ppmatting_mlff2_row_timed(BF16 *high, const BF16 *low, const BF16 *coeff, int32_t y)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto start = get_cycles();
    apply_pointwise<HighPitch, HighWidth>(high, coeff);
    const auto mid = get_cycles();
    const auto *rgb_weights = coeff + 2 * Matrix;
    if (y & 1)
        upsample_row<true>(high, low, rgb_weights, y);
    else
        upsample_row<false>(high, low, rgb_weights, y);
    write_cycles(high + 76, unsigned(mid - start));
    write_cycles(high + 79, unsigned(get_cycles() - mid));
    for (int i = 0; i < 3; ++i)
        high[73 + i] = low[33 + i];
}

namespace {
bool enabled(const BF16 *marker)
{
    // The padded lane stores 0x0000 or 0x3f80. Read the high byte as an integer.
    return reinterpret_cast<const volatile unsigned char *>(marker)[1] != 0;
}

struct Column {
    aie::vector<BF16, 32> top;
    aie::vector<BF16, 32> bottom;
};

template<bool OddX, bool OddY>
inline aie::vector<BF16, 32> blend(const Column& left, const Column& right)
{
    constexpr float a = OddX ? 0.75f : 0.25f;
    constexpr float b = OddX ? 0.25f : 0.75f;
    constexpr float c = OddY ? 0.75f : 0.25f;
    constexpr float d = OddY ? 0.25f : 0.75f;
    auto acc = aie::mul(left.top, BF16(a * c));
    acc = aie::mac(acc, right.top, BF16(b * c));
    acc = aie::mac(acc, left.bottom, BF16(a * d));
    acc = aie::mac(acc, right.bottom, BF16(b * d));
    return acc.to_vector<BF16>();
}

template<bool Pool, bool VectorPool>
inline void write_pixel(BF16 *pixel, const BF16 *coeff, const aie::vector<BF16, 32>& coarse)
{
    constexpr int Marker = Pool ? 44 : 35;
    const BF16 marker = pixel[Marker];
    if (!enabled(pixel + Marker)) {
        aie::store_v(pixel, aie::zeros<BF16, 32>());
        aie::store_v(pixel + 32, aie::zeros<BF16, 32>());
        aie::store_v(pixel + 64, aie::zeros<BF16, 8>());
        return;
    }
    aie::accum<accfloat, 8> color(aie::load_v<8>(coeff + 24));
    if constexpr (VectorPool) {
        const auto values = aie::load_v<16>(pixel + 32);
        const auto zero = aie::zeros<BF16, 16>();
        const BF16 quarter = BF16(0.25f);
        auto sum = aie::mul(values, quarter);
        sum = aie::mac(sum, aie::shuffle_down_fill(values, zero, 3), quarter);
        sum = aie::mac(sum, aie::shuffle_down_fill(values, zero, 6), quarter);
        sum = aie::mac(sum, aie::shuffle_down_fill(values, zero, 9), quarter);
        const auto rgb = sum.to_vector<BF16>();
        color = aie::mac(color, aie::load_v<8>(coeff), rgb.get(0));
        color = aie::mac(color, aie::load_v<8>(coeff + 8), rgb.get(1));
        color = aie::mac(color, aie::load_v<8>(coeff + 16), rgb.get(2));
    } else {
        auto color_value = [&](int channel) {
            if constexpr (Pool) {
                const auto *p = pixel + 32 + channel;
                return BF16((float(p[0]) + float(p[3]) + float(p[6]) + float(p[9])) * 0.25f);
            } else {
                return pixel[32 + channel];
            }
        };
        color = aie::mac(color, aie::load_v<8>(coeff), color_value(0));
        color = aie::mac(color, aie::load_v<8>(coeff + 8), color_value(1));
        color = aie::mac(color, aie::load_v<8>(coeff + 16), color_value(2));
    }
    aie::store_v(pixel + 64, color.to_vector<BF16>());
    pixel[67] = marker;
    aie::store_v(pixel + 32, coarse);
}

template<bool OddY, bool Pool, bool VectorPool>
inline void prepare_row(BF16 *row, const BF16 *low, const BF16 *rgb_weights, int y)
{
    constexpr int Marker = Pool ? 44 : 35;
    const auto *top = low + (y / 2 + OddY) * LowWidth * LowPitch;
    const auto *bottom = top + LowWidth * LowPitch;
    constexpr int Middle = LowWidth / 2 * LowPitch + 32;
    if (!enabled(top + Middle))
        top = bottom;
    if (!enabled(bottom + Middle))
        bottom = top;
    int first = 0, last = LowWidth - 1;
    while (first < last && !enabled(top + first * LowPitch + 32))
        ++first;
    while (last > first && !enabled(top + last * LowPitch + 32))
        --last;
    auto at = [&](int i) {
        const int x = i < first ? first : i > last ? last : i;
        return Column{aie::load_v<32>(top + x * LowPitch), aie::load_v<32>(bottom + x * LowPitch)};
    };
    if (!enabled(row + HighWidth / 2 * HighPitch + Marker)) {
        for (int x = 0; x < HighWidth; ++x)
            write_pixel<Pool, VectorPool>(row + x * HighPitch, rgb_weights, aie::zeros<BF16, 32>());
        return;
    }
    auto left = at(0), middle = at(1);
    for (int x = 0; x + 1 < HighWidth; x += 2) {
        const auto right = at(x / 2 + 2);
        write_pixel<Pool, VectorPool>(row + x * HighPitch, rgb_weights, blend<false, OddY>(left, middle));
        write_pixel<Pool, VectorPool>(row + (x + 1) * HighPitch, rgb_weights, blend<true, OddY>(middle, right));
        left = middle;
        middle = right;
    }
    write_pixel<Pool, VectorPool>(row + (HighWidth - 1) * HighPitch, rgb_weights, blend<false, OddY>(left, middle));
}

template<bool Pool, bool VectorPool = false, bool Preprojected = false, bool Packed = false>
__attribute__((always_inline)) inline void optimized_row(BF16 *high, const BF16 *low, const BF16 *coeff, int y)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    if constexpr (Packed)
        mlff2::project<HighPitch, HighWidth, HighPitch, true>(high, high, coeff);
    else if constexpr (!Preprojected)
        apply_pointwise<HighPitch, HighWidth>(high, coeff);
    const auto *rgb_weights = coeff + (Packed ? 960 : 2 * Matrix);
    if (y & 1)
        prepare_row<true, Pool, VectorPool>(high, low, rgb_weights, y);
    else
        prepare_row<false, Pool, VectorPool>(high, low, rgb_weights, y);
}
}

extern "C" void ppmatting_mlff2_row_fast(BF16 *high, const BF16 *low, const BF16 *coeff, int32_t y)
{
    optimized_row<false>(high, low, coeff, y);
}

extern "C" void ppmatting_mlff2_row_packed(BF16 *high, const BF16 *low, const BF16 *coeff, int32_t y)
{
    optimized_row<false, false, false, true>(high, low, coeff, y);
}

extern "C" void ppmatting_mlff2_row_pool(BF16 *high, const BF16 *low, const BF16 *coeff, int32_t y)
{
    optimized_row<true>(high, low, coeff, y);
}


extern "C" void ppmatting_mlff2_row_poolvec(BF16 *high, const BF16 *low, const BF16 *coeff, int32_t y)
{
    optimized_row<true, true>(high, low, coeff, y);
}


extern "C" void ppmatting_mlff2_row_preprojected(BF16 *high, const BF16 *low, const BF16 *coeff, int32_t y)
{
    optimized_row<false, false, true>(high, low, coeff, y);
}
