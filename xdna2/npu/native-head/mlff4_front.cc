#include "mlff2_pointwise.h"
#include <algorithm>
#include <cstdint>
#include <utility>

namespace {
using BF = bfloat16;
using Matrix = aie::mmul<8, 8, 8, BF, BF, accauto>;
constexpr int Height = 64, Width = 112;
constexpr int Block = 8, Rows = 2, PatchWidth = Block + 2, PatchRows = Rows + 2;
constexpr int LowWidth = Block / 2 + 2, LowRows = Rows / 2 + 2;
constexpr int Channels = 64, ColorChannels = 8;
constexpr int Panel = 64, InputPanels = Channels / 8, PWGroup = (InputPanels + 1) * Panel;
constexpr int PWWeights = (Channels / 8) * PWGroup;

template <int Pixels>
inline aie::vector<BF, 64> samples(const BF *row, int x, int channel)
{
    const auto at = [&](int lane) {
        return aie::load_v<8>(row + std::min(x + lane, Pixels - 1) * Channels + channel);
    };
    return aie::concat(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
}

template <int Pixels>
void pointwise(const BF *__restrict source, BF *__restrict target, const BF *__restrict weights)
{
    for (int x = 0; x < Pixels; x += 8)
        for (int group = 0; group < Channels / 8; group += 4) {
            const auto *w = weights + group * PWGroup;
            Matrix a(aie::load_v<64>(w + InputPanels * Panel));
            Matrix b(aie::load_v<64>(w + PWGroup + InputPanels * Panel));
            Matrix c(aie::load_v<64>(w + PWGroup * 2 + InputPanels * Panel));
            Matrix d(aie::load_v<64>(w + PWGroup * 3 + InputPanels * Panel));
            for (int k = 0; k < InputPanels; ++k) {
                const auto data = samples<Pixels>(source, x, k * 8);
                const auto *p = w + k * Panel;
                a.mac(data, aie::load_v<64>(p));
                b.mac(data, aie::load_v<64>(p + PWGroup));
                c.mac(data, aie::load_v<64>(p + PWGroup * 2));
                d.mac(data, aie::load_v<64>(p + PWGroup * 3));
            }
            const auto a0 = a.to_vector<BF>(), b0 = b.to_vector<BF>();
            const auto c0 = c.to_vector<BF>(), d0 = d.to_vector<BF>();
            auto put = [&]<unsigned Lane>() {
                if (x + Lane < Pixels) {
                    auto *p = target + (x + Lane) * Channels + group * 8;
                    aie::store_v(p, aie::concat(a0.template extract<8>(Lane), b0.template extract<8>(Lane),
                                               c0.template extract<8>(Lane), d0.template extract<8>(Lane)));
                }
            };
            [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
                (put.template operator()<Lanes>(), ...);
            }(std::make_integer_sequence<unsigned, 8>());
        }
}

inline bool inside(int y, int x)
{
    return static_cast<unsigned>(x) < Width && static_cast<unsigned>(y) < Height;
}

template <int Pitch, int Lanes, int OutputPitch = Pitch == ColorChannels ? 4 : Pitch>
void depthwise(const BF *__restrict source, BF *__restrict target, const BF *__restrict weights)
{
    for (int y = 0; y < Rows; ++y)
        for (int x = 0; x < Block; ++x) {
            auto *out = target + (y * Block + x) * OutputPitch;
            for (int c = 0; c < Pitch; c += Lanes) {
                aie::accum<accfloat, Lanes> accum(aie::load_v<Lanes>(weights + 9 * Pitch + c));
                for (int yy = 0; yy < 3; ++yy)
                    for (int xx = 0; xx < 3; ++xx) {
                        const auto data = aie::load_v<Lanes>(source + ((y + yy) * PatchWidth + x + xx) * Pitch + c);
                        accum = aie::mac(accum, data, aie::load_v<Lanes>(weights + (yy * 3 + xx) * Pitch + c));
                    }
                const auto values = aie::max(accum.template to_vector<BF>(), BF(0));
                if constexpr (Pitch == ColorChannels) {
                    out[0] = values.get(0);
                    out[1] = values.get(1);
                    out[2] = values.get(2);
                    out[3] = BF(1);
                    if constexpr (OutputPitch > 4)
                        for (int i = 4; i < 8; ++i)
                            out[i] = BF(0);
                } else if constexpr (OutputPitch % Lanes == 0) {
                    aie::store_v(out + c, values);
                } else {
                    for (int part = 0; part < Lanes / 8; ++part)
                        aie::store_v(out + c + part * 8, values.template extract<8>(part));
                }
            }
        }
}

template <bool OddX, bool OddY>
void resize_pixel(const BF *low, BF *out, int y0, int y1, int x0, int x1)
{
    constexpr float ax = OddX ? 0.75f : 0.25f;
    constexpr float ay = OddY ? 0.75f : 0.25f;
    const BF *tl = low + (y0 * LowWidth + x0) * Channels;
    const BF *tr = low + (y0 * LowWidth + x1) * Channels;
    const BF *bl = low + (y1 * LowWidth + x0) * Channels;
    const BF *br = low + (y1 * LowWidth + x1) * Channels;
    for (int c = 0; c < Channels; c += 32) {
        auto result = aie::mul(aie::load_v<32>(tl + c), BF(ax * ay));
        result = aie::mac(result, aie::load_v<32>(tr + c), BF((1.0f - ax) * ay));
        result = aie::mac(result, aie::load_v<32>(bl + c), BF(ax * (1.0f - ay)));
        result = aie::mac(result, aie::load_v<32>(br + c), BF((1.0f - ax) * (1.0f - ay)));
        aie::store_v(out + c, result.to_vector<BF>());
    }
}

template <bool OddY>
void resized_row(const BF *low, BF *row, int y, int start_y, int start_x)
{
    const int min_y = start_y == 0 ? 1 : 0;
    const int max_y = start_y == Height - Rows ? LowRows - 2 : LowRows - 1;
    const int min_x = start_x == 0 ? 1 : 0;
    const int max_x = start_x == Width - Block ? LowWidth - 2 : LowWidth - 1;
    const int y0 = std::clamp(y / 2, min_y, max_y);
    const int y1 = std::clamp(y / 2 + 1, min_y, max_y);
    for (int x = 0; x < PatchWidth; ++x) {
        auto *out = row + x * Channels;
        if (!inside(start_y + y - 1, start_x + x - 1)) {
            aie::store_v(out, aie::zeros<BF, 64>());
            continue;
        }
        const int x0 = std::clamp(x / 2, min_x, max_x);
        const int x1 = std::clamp(x / 2 + 1, min_x, max_x);
        if ((x & 1) == 0)
            resize_pixel<true, OddY>(low, out, y0, y1, x0, x1);
        else
            resize_pixel<false, OddY>(low, out, y0, y1, x0, x1);
    }
}

template <int Stride, bool Aligned>
aie::vector<BF, 16> average_rgb(const BF *color)
{
    constexpr float Factor = 1.f / 16.f;
    auto sum = aie::mul(aie::zeros<BF, 16>(), BF(Factor));
    for (int y = 0; y < 4; ++y) {
        auto *start = color + y * Stride;
        // The stem window starts three RGBA pixels before the pool window.
        const auto row = Aligned ? aie::load_v<16>(start) :
            aie::shuffle_down_fill(aie::load_v<16>(start - 12), aie::load_v<16>(start + 4), 12);
        const auto zero = aie::zeros<BF, 16>();
        sum = aie::mac(sum, row, BF(Factor));
        sum = aie::mac(sum, aie::shuffle_down_fill(row, zero, 4), BF(Factor));
        sum = aie::mac(sum, aie::shuffle_down_fill(row, zero, 8), BF(Factor));
        sum = aie::mac(sum, aie::shuffle_down_fill(row, zero, 12), BF(Factor));
    }
    return sum.to_vector<BF>();
}
} // namespace

namespace {
void high_branch(const BF *src, BF *dst, const BF *coeff, int start_y, int start_x, BF *carry)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF projected[PatchRows * PatchWidth * Channels];
    for (int y = 0; y < PatchRows; ++y) {
        auto *row = projected + y * PatchWidth * Channels;
        const auto *input = src + y * PatchWidth * Channels;
        auto *overlap = carry ? carry + y * 2 * Channels : nullptr;
        if (overlap != nullptr && start_x != 0) {
            aie::store_v(row, aie::load_v<64>(overlap));
            aie::store_v(row + Channels, aie::load_v<64>(overlap + Channels));
            pointwise<Block>(input + 2 * Channels, row + 2 * Channels, coeff);
        } else {
            pointwise<PatchWidth>(input, row, coeff);
        }
        for (int x = 0; x < PatchWidth; ++x)
            if (!inside(start_y + y - 1, start_x + x - 1))
                aie::store_v(row + x * Channels, aie::zeros<BF, 64>());
        if (overlap != nullptr && start_x < Width - Block) {
            aie::store_v(overlap, aie::load_v<64>(row + Block * Channels));
            aie::store_v(overlap + Channels, aie::load_v<64>(row + (Block + 1) * Channels));
        }
    }
    depthwise<Channels, 32>(projected, dst, coeff + PWWeights);
}
}

extern "C" void ppmatting_mlff4_high(const BF *__restrict src, BF *__restrict dst,
                                    const BF *__restrict coeff, int32_t start_y, int32_t start_x)
{
    high_branch(src, dst, coeff, start_y, start_x, nullptr);
}

extern "C" void ppmatting_mlff4_high_reuse(const BF *__restrict src, BF *__restrict dst,
                                          const BF *__restrict coeff, int32_t start_y, int32_t start_x,
                                          BF *__restrict carry)
{
    high_branch(src, dst, coeff, start_y, start_x, carry);
}

extern "C" void ppmatting_mlff4_low(const BF *__restrict src, BF *__restrict dst,
                                   const BF *__restrict coeff, int32_t start_y, int32_t start_x)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF low[LowRows * LowWidth * Channels];
    alignas(aie::vector_decl_align) BF high[PatchRows * PatchWidth * Channels];
    for (int y = 0; y < LowRows; ++y)
        pointwise<LowWidth>(src + y * LowWidth * Channels, low + y * LowWidth * Channels, coeff);
    for (int y = 0; y < PatchRows; ++y) {
        auto *out = high + y * PatchWidth * Channels;
        if ((y & 1) == 0)
            resized_row<true>(low, out, y, start_y, start_x);
        else
            resized_row<false>(low, out, y, start_y, start_x);
    }
    depthwise<Channels, 32>(high, dst, coeff + PWWeights);
}

namespace {
template <int Lead, int OutputPitch>
void color_branch(const BF *__restrict src, BF *__restrict dst,
                  const BF *__restrict coeff, int32_t start_y, int32_t start_x)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF projected[PatchRows * PatchWidth * ColorChannels];
    for (int y = 0; y < PatchRows; ++y)
        for (int x = 0; x < PatchWidth; ++x) {
            auto *out = projected + (y * PatchWidth + x) * ColorChannels;
            if (!inside(start_y + y - 1, start_x + x - 1)) {
                aie::store_v(out, aie::zeros<BF, ColorChannels>());
                continue;
            }
            const auto values = average_rgb<Lead, Lead == PatchWidth * 16>(src + y * 4 * Lead + x * 16);
            aie::accum<accfloat, ColorChannels> acc(aie::load_v<ColorChannels>(coeff + 24));
            for (int c = 0; c < 3; ++c)
                acc = aie::mac(acc, aie::load_v<ColorChannels>(coeff + c * ColorChannels), values.get(c));
            aie::store_v(out, acc.to_vector<BF>());
        }
    depthwise<ColorChannels, ColorChannels, OutputPitch>(projected, dst, coeff + 32);
}
} // namespace

extern "C" void ppmatting_mlff4_rgb(const BF *__restrict src, BF *__restrict dst,
                                   const BF *__restrict coeff, int32_t start_y, int32_t start_x)
{
    color_branch<PatchWidth * 16, 4>(src, dst, coeff, start_y, start_x);
}

namespace {
constexpr int StemRows = 2 * PatchRows + 1, StemWidth = 2 * PatchWidth + 1;
constexpr int RawWidth = 2 * StemWidth + 2, RawPitch = RawWidth * 4;
constexpr int StemChannels = 32, StemInputChannels = 4;
constexpr int Stem0Panels = 5, Stem1Panels = 9 * StemChannels / 8;

template <int Panels, typename Loader>
void stem_matrix(BF *output, const BF *weights, Loader &&load, int output_pitch,
                 int pixels, int coordinate_y, int coordinate_x, int height, int width)
{
    constexpr int Group = (Panels + 1) * 64;
    for (int x = 0; x < pixels; x += 8) {
        Matrix a(aie::load_v<64>(weights + Panels * 64));
        Matrix b(aie::load_v<64>(weights + Group + Panels * 64));
        Matrix c(aie::load_v<64>(weights + Group * 2 + Panels * 64));
        Matrix d(aie::load_v<64>(weights + Group * 3 + Panels * 64));
        for (int k = 0; k < Panels; ++k) {
            const auto input = load(x, k);
            const BF *p = weights + k * 64;
            a.mac(input, aie::load_v<64>(p));
            b.mac(input, aie::load_v<64>(p + Group));
            c.mac(input, aie::load_v<64>(p + Group * 2));
            d.mac(input, aie::load_v<64>(p + Group * 3));
        }
        const auto av = aie::max(a.to_vector<BF>(), BF(0));
        const auto bv = aie::max(b.to_vector<BF>(), BF(0));
        const auto cv = aie::max(c.to_vector<BF>(), BF(0));
        const auto dv = aie::max(d.to_vector<BF>(), BF(0));
        auto store = [&]<unsigned Lane>() {
            const int at = x + Lane;
            if (at < pixels) {
                const bool valid = static_cast<unsigned>(coordinate_y) < static_cast<unsigned>(height) &&
                                   static_cast<unsigned>(coordinate_x + at) < static_cast<unsigned>(width);
                const auto values = aie::concat(av.template extract<8>(Lane), bv.template extract<8>(Lane),
                                                cv.template extract<8>(Lane), dv.template extract<8>(Lane));
                aie::store_v(output + at * output_pitch, valid ? values : aie::zeros<BF, 32>());
            }
        };
        [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
            (store.template operator()<Lanes>(), ...);
        }(std::make_integer_sequence<unsigned, 8>());
    }
}

inline aie::vector<BF, 8> stem0_sample(const BF *pixel, int panel)
{
    const auto first = [&](int p) {
        const auto *at = pixel + (p / 3) * RawPitch + (p % 3) * StemInputChannels;
        return aie::load_unaligned_v<8>(at, 4);
    };
    const int p = 2 * panel;
    const auto zero = aie::zeros<BF, 8>();
    const auto hi = panel == Stem0Panels - 1 ? zero : aie::shuffle_up_fill(first(p + 1), zero, 4);
    return aie::select(first(p), hi, aie::mask<8>::from_uint32(0xf0u));
}

void stem0_rows(const BF *__restrict rgb, BF *__restrict output, const BF *__restrict weights,
                int start_y, int start_x)
{
    for (int y = 0; y < StemRows; ++y) {
        const auto *row = rgb + y * 2 * RawPitch;
        const auto loader = [&](int begin, int k) {
            const auto read = [&](int lane) {
                return stem0_sample(row + 8 * std::min(begin + lane, StemWidth - 1), k);
            };
            return aie::concat(read(0), read(1), read(2), read(3), read(4), read(5), read(6), read(7));
        };
        stem_matrix<Stem0Panels>(output + y * StemWidth * StemChannels, weights, loader,
                                    StemChannels, StemWidth, 2 * start_y - 3 + y, 2 * start_x - 3,
                                    Height * 2, Width * 2);
    }
}

void stem1_row(const BF *__restrict source, BF *__restrict output, const BF *left, const BF *right,
               int y, int column)
{
    const auto loader = [&](int begin, int k) {
        const auto *tap = source + k / 12 * StemWidth * StemChannels
                         + (k / 4 % 3) * StemChannels + (k % 4) * 8;
        const auto read = [&](int lane) {
            return aie::load_v<8>(tap + 2 * std::min(begin + lane, PatchWidth - 1) * StemChannels);
        };
        return aie::concat(read(0), read(1), read(2), read(3), read(4), read(5), read(6), read(7));
    };
    stem_matrix<Stem1Panels>(output, left, loader, Channels, PatchWidth, y, column, Height, Width);
    stem_matrix<Stem1Panels>(output + 32, right, loader, Channels, PatchWidth, y, column, Height, Width);
}
template <int OutputPitch>
void stem_high_branch(const BF *__restrict rgb, BF *__restrict output,
                      const BF *__restrict head, int32_t start_y, int32_t start_x,
                      const BF *__restrict stem0, const BF *__restrict stem1_left,
                      const BF *__restrict stem1_right)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF stem[StemRows * StemWidth * StemChannels];
    alignas(aie::vector_decl_align) BF row[PatchWidth * Channels];
    alignas(aie::vector_decl_align) BF projected[PatchRows * PatchWidth * Channels];
    stem0_rows(rgb, stem, stem0, start_y, start_x);
    for (int y = 0; y < PatchRows; ++y) {
        auto *dst = projected + y * PatchWidth * Channels;
        stem1_row(stem + (2 * y) * StemWidth * StemChannels, row, stem1_left, stem1_right,
                  start_y + y - 1, start_x - 1);
        pointwise<PatchWidth>(row, dst, head);
        for (int x = 0; x < PatchWidth; ++x)
            if (!inside(start_y + y - 1, start_x + x - 1))
                aie::store_v(dst + x * Channels, aie::zeros<BF, 64>());
    }
    depthwise<Channels, 32, OutputPitch>(projected, output, head + PWWeights);
}
} // namespace

extern "C" void ppmatting_mlff4_stem_high(const BF *__restrict rgb, BF *__restrict output,
                                         const BF *__restrict head, int32_t start_y, int32_t start_x,
                                         const BF *__restrict stem0, const BF *__restrict stem1_left,
                                         const BF *__restrict stem1_right)
{
    stem_high_branch<64>(rgb, output, head, start_y, start_x, stem0, stem1_left, stem1_right);
}

extern "C" void ppmatting_mlff4_stem_color(const BF *__restrict rgb, BF *__restrict output,
                                          const BF *__restrict head, int32_t start_y, int32_t start_x,
                                          const BF *__restrict stem0, const BF *__restrict stem1_left,
                                          const BF *__restrict stem1_right, const BF *__restrict color)
{
    alignas(aie::vector_decl_align) BF high[Block * Rows * Channels];
    stem_high_branch<64>(rgb, high, head, start_y, start_x, stem0, stem1_left, stem1_right);
    for (int i = 0; i < Block * Rows; ++i) {
        auto write = [&]<unsigned Panel>() {
            aie::store_v(output + i * 72 + Panel * 8, aie::load_v<8>(high + i * 64 + Panel * 8));
        };
        [&]<unsigned... Panels>(std::integer_sequence<unsigned, Panels...>) {
            (write.template operator()<Panels>(), ...);
        }(std::make_integer_sequence<unsigned, 8>());
    }
    color_branch<RawPitch, 72>(rgb + 3 * (RawPitch + 4), output + 64, color, start_y, start_x);
}


extern "C" void ppmatting_stdc_stem(const BF *__restrict rgb, BF *__restrict output,
                                     int32_t start_y, int32_t start_x,
                                     const BF *__restrict stem0, const BF *__restrict stem1_left,
                                     const BF *__restrict stem1_right)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF stem[StemRows * StemWidth * StemChannels];
    alignas(aie::vector_decl_align) BF row[PatchWidth * Channels];
    stem0_rows(rgb, stem, stem0, start_y, start_x);
    for (int y = 0; y < Rows; ++y) {
        stem1_row(stem + (2 * (y + 1)) * StemWidth * StemChannels, row, stem1_left, stem1_right,
                  start_y + y, start_x - 1);
        for (int x = 0; x < Block; ++x) {
            const auto *src = row + (x + 1) * Channels;
            auto *dst = output + (y * Block + x) * Channels;
            aie::store_v(dst, aie::load_v<32>(src));
            aie::store_v(dst + 32, aie::load_v<32>(src + 32));
        }
    }
}

// Emit only the interior first-stem activations that this patch owns.
namespace {
template <bool Project>
void stem_shared0(const BF *__restrict rgb, BF *__restrict output,
                                             int32_t start_y, int32_t start_x,
                                             const BF *__restrict stem0, const BF *__restrict left,
                                             const BF *__restrict right, const BF *__restrict projection)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF stem[StemRows * StemWidth * StemChannels];
    alignas(aie::vector_decl_align) BF row[PatchWidth * Channels];
    stem0_rows(rgb, stem, stem0, start_y, start_x);
    for (int y = 0; y < Rows; ++y) {
        stem1_row(stem + 2 * (y + 1) * StemWidth * StemChannels, row, left, right,
                  start_y + y, start_x - 1);
        for (int x = 0; x < Block; ++x) {
            const auto *src = row + (x + 1) * Channels;
            auto *dst = output + (y * Block + x) * Channels;
            aie::store_v(dst, aie::load_v<32>(src));
            aie::store_v(dst + 32, aie::load_v<32>(src + 32));
        }
    }
    constexpr int HighStride = 40;
    auto *high = output + Rows * Block * Channels;
    const auto quarter = BF(0.25f);
    const auto zero = aie::zeros<BF, 8>();
    for (int y = 0; y < 2 * Rows; ++y) {
        const auto *src = stem + ((y + 3) * StemWidth + 3) * StemChannels;
        auto *dst_row = high + y * 2 * Block * HighStride;
        if constexpr (Project)
            mlff2::project<StemChannels, 2 * Block, HighStride>(src, dst_row, projection);
        for (int x = 0; x < 2 * Block; ++x) {
            auto *dst = dst_row + x * HighStride;
            if constexpr (!Project)
                for (int c = 0; c < StemChannels; c += 8)
                    aie::store_v(dst + c, aie::load_v<8>(src + x * StemChannels + c));
            const auto *pixel = rgb + (2 * y + 7) * RawPitch + (2 * x + 7) * 4;
            const auto upper = aie::load_unaligned_v<8>(pixel, 4);
            const auto lower = aie::load_unaligned_v<8>(pixel + RawPitch, 4);
            auto sum = aie::mul(upper, quarter);
            sum = aie::mac(sum, aie::shuffle_down_fill(upper, zero, 4), quarter);
            sum = aie::mac(sum, lower, quarter);
            sum = aie::mac(sum, aie::shuffle_down_fill(lower, zero, 4), quarter);
            const auto color = sum.to_vector<BF>();
            dst[32] = color.get(0);
            dst[33] = color.get(1);
            dst[34] = color.get(2);
            dst[35] = pixel[3];
        }
    }
}
} // namespace

extern "C" void ppmatting_stdc_stem_shared0(const BF *rgb, BF *output, int32_t y, int32_t x,
                                            const BF *stem0, const BF *left, const BF *right)
{
    stem_shared0<false>(rgb, output, y, x, stem0, left, right, nullptr);
}

extern "C" void ppmatting_stdc_stem_projected0(const BF *rgb, BF *output, int32_t y, int32_t x,
                                               const BF *stem0, const BF *left, const BF *right,
                                               const BF *projection)
{
    stem_shared0<true>(rgb, output, y, x, stem0, left, right, projection);
}
