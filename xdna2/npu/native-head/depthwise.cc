#include <aie_api/aie.hpp>
#include <utility>

namespace {
using BF16 = bfloat16;
constexpr int InputChannels = 68;
constexpr int OutputChannels = 72;
constexpr int Width = 27;
constexpr int Weight32 = 10 * 32;

template <int Lanes, bool Pieces, bool Aligned>
inline aie::vector<BF16, Lanes> load_pixels(const BF16 *p)
{
    if constexpr (Aligned)
        return aie::load_v<Lanes>(p);
    else if constexpr (Pieces && Lanes == 32)
        return aie::concat(aie::load_unaligned_v<8>(p), aie::load_unaligned_v<8>(p + 8),
                           aie::load_unaligned_v<8>(p + 16), aie::load_unaligned_v<8>(p + 24));
    else
        return aie::load_unaligned_v<Lanes>(p);
}

template <int Lanes, int WeightStride, bool Pieces = false, int Pitch = InputChannels, bool Aligned = false>
inline aie::vector<BF16, Lanes> convolve(const BF16 *top, const BF16 *center, const BF16 *bottom,
                                       const BF16 *__restrict weights)
{
    aie::accum<accfloat, Lanes> acc(aie::load_v<Lanes>(weights + 9 * WeightStride));
    const BF16 *rows[3] = {top, center, bottom};
    for (int dy = 0; dy < 3; ++dy)
        for (int dx = 0; dx < 3; ++dx)
            acc = aie::mac(acc, load_pixels<Lanes, Pieces, Aligned>(rows[dy] + dx * Pitch),
                           aie::load_v<Lanes>(weights + (dy * 3 + dx) * WeightStride));
    return aie::max(acc.template to_vector<BF16>(), BF16(0));
}
}

template <int Lanes, bool Pieces = false, int Pitch = InputChannels>
__attribute__((always_inline)) static inline void
depthwise(const BF16 *__restrict top,
                                   const BF16 *__restrict center,
                                   const BF16 *__restrict bottom,
                                   BF16 *__restrict cooked,
                                   const BF16 *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int x = 0; x < Width; ++x) {
        const int offset = x * Pitch;
        const auto valid = center[offset + Pitch + 67];
        auto *out = cooked + x * OutputChannels;
        if (float(valid) <= 0) {
            for (int chunk = 0; chunk < OutputChannels; chunk += 8)
                aie::store_v(out + chunk, aie::zeros<BF16, 8>());
            continue;
        }
        for (int branch = 0; branch < 2; ++branch) {
            for (int block = 0; block < 32; block += Lanes) {
                const int channel = branch * 32 + block;
                const auto *coeff = weights + branch * Weight32 + block;
                const auto data = convolve<Lanes, 32, Pieces, Pitch, (Pitch == 96)>(
                    top + offset + channel, center + offset + channel, bottom + offset + channel, coeff);
                auto *dst = out + channel;
                if constexpr (Lanes == 32) {
                    aie::store_v(dst, data.template extract<8>(0));
                    aie::store_v(dst + 8, data.template extract<8>(1));
                    aie::store_v(dst + 16, data.template extract<8>(2));
                    aie::store_v(dst + 24, data.template extract<8>(3));
                } else {
                    aie::store_v(dst, data);
                }
            }
        }
        const auto rgb = convolve<8, 8, false, Pitch>(top + offset + 60, center + offset + 60, bottom + offset + 60,
                                         weights + 2 * Weight32);
        aie::store_v(out + 64, aie::shuffle_down_fill(rgb, aie::zeros<BF16, 8>(), 4));
        out[67] = valid;
    }
}

extern "C" void ppmatting_depthwise(const BF16 *a, const BF16 *b, const BF16 *c, BF16 *d, const BF16 *w)
{
    depthwise<8>(a, b, c, d, w);
}

extern "C" void ppmatting_depthwise32(const BF16 *a, const BF16 *b, const BF16 *c, BF16 *d, const BF16 *w)
{
    depthwise<32>(a, b, c, d, w);
}

extern "C" void ppmatting_depthwise32pieces(const BF16 *a, const BF16 *b, const BF16 *c,
                                           BF16 *d, const BF16 *w)
{
    depthwise<32, true>(a, b, c, d, w);
}

extern "C" void ppmatting_depthwise32pad(const BF16 *a, const BF16 *b, const BF16 *c, BF16 *d, const BF16 *w)
{
    depthwise<32, false, 96>(a, b, c, d, w);
}

extern "C" void ppmatting_depthwise16pad(const BF16 *a, const BF16 *b, const BF16 *c, BF16 *d, const BF16 *w)
{
    depthwise<16, false, 96>(a, b, c, d, w);
}

extern "C" void ppmatting_depthwise8pad(const BF16 *a, const BF16 *b, const BF16 *c, BF16 *d, const BF16 *w)
{
    depthwise<8, false, 96>(a, b, c, d, w);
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

extern "C" void ppmatting_depthwise32pad_timed(const BF16 *top, const BF16 *middle,
                                              const BF16 *bottom, BF16 *out, const BF16 *weights)
{
    const auto start = get_cycles();
    depthwise<32, false, 96>(top, middle, bottom, out, weights);
    const unsigned elapsed = unsigned(get_cycles() - start);
    for (int stage = 0; stage < 3; ++stage)
        for (int digit = 0; digit < 3; ++digit)
            out[stage * OutputChannels + 68 + digit] = middle[73 + stage * 3 + digit];
    for (int digit = 0; digit < 3; ++digit)
        out[3 * OutputChannels + 68 + digit] = BF16((elapsed >> (7 * digit)) & 127);
}

extern "C" void ppmatting_inspect_timed(const BF16 *cooked, BF16 *out, const BF16 *, const BF16 *,
                                       const BF16 *)
{
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 21; ++x) {
            const int i = x % 12;
            out[(y * 21 + x) * 16] = cooked[3 * Width * OutputChannels + (i / 3) * OutputChannels + 68 + i % 3];
        }
}

namespace {
bool in_frame(const BF16 *marker)
{
    return reinterpret_cast<const volatile unsigned char *>(marker)[1] != 0;
}

template<int Lanes, int Stride, bool aligned>
inline aie::vector<BF16, Lanes> packed_dot(
    const BF16 *a, const BF16 *b, const BF16 *c, const BF16 *weights)
{
    aie::accum<accfloat, Lanes> acc(aie::load_v<Lanes>(weights + 9 * Stride));
    const BF16 *lines[3] = {a, b, c};
#pragma clang loop unroll(full)
    for (int dy = 0; dy < 3; ++dy) {
#pragma clang loop unroll(full)
        for (int dx = 0; dx < 3; ++dx) {
            const auto data = load_pixels<Lanes, false, aligned>(lines[dy] + dx * 96);
            acc = aie::mac(acc, data, aie::load_v<Lanes>(weights + (dy * 3 + dx) * Stride));
        }
    }
    return aie::max(acc.template to_vector<BF16>(), BF16(0));
}
}

extern "C" void ppmatting_depthwise32pipe(const BF16 *__restrict top, const BF16 *__restrict center,
                                          const BF16 *__restrict bottom, BF16 *__restrict out,
                                          const BF16 *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    int first = 0, last = Width;
    while (first < last && !in_frame(center + (first + 1) * 96 + 67))
        ++first;
    while (last > first && !in_frame(center + last * 96 + 67))
        --last;

    auto clear = [&](int x) {
        auto *dst = out + x * OutputChannels;
        for (int k = 0; k < OutputChannels; k += 8)
            aie::store_v(dst + k, aie::zeros<BF16, 8>());
    };
    for (int x = 0; x < first; ++x)
        clear(x);
    for (int x = last; x < Width; ++x)
        clear(x);

    for (int branch = 0; branch < 2; ++branch) {
        const auto *coefficient = weights + branch * Weight32;
        for (int x = first; x < last; ++x) {
            const int source = x * 96 + branch * 32;
            const auto data = packed_dot<32, 32, true>(
                top + source, center + source, bottom + source, coefficient);
            auto *dst = out + x * OutputChannels + branch * 32;
            aie::store_v(dst, data.template extract<8>(0));
            aie::store_v(dst + 8, data.template extract<8>(1));
            aie::store_v(dst + 16, data.template extract<8>(2));
            aie::store_v(dst + 24, data.template extract<8>(3));
        }
    }
    const auto *rgb_weights = weights + 2 * Weight32;
    for (int x = first; x < last; ++x) {
        const int source = x * 96 + 60;
        const auto rgb = packed_dot<8, 8, false>(top + source, center + source, bottom + source, rgb_weights);
        auto *dst = out + x * OutputChannels;
        aie::store_v(dst + 64, aie::shuffle_down_fill(rgb, aie::zeros<BF16, 8>(), 4));
        dst[67] = center[(x + 1) * 96 + 67];
    }
}

namespace {
// Two 32-channel branches use the complete 64-lane BF16 datapath.
template <bool Paired>
void depthwise64(const BF16 *__restrict top, const BF16 *__restrict center,
                                         const BF16 *__restrict bottom, BF16 *__restrict out,
                                         const BF16 *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    int first = 0, last = Width;
    while (first < last && !in_frame(center + (first + 1) * 96 + 67))
        ++first;
    while (last > first && !in_frame(center + last * 96 + 67))
        --last;
    const auto zero = aie::zeros<BF16, 8>();
    const auto clear = [&](int x) {
        for (int c = 0; c < OutputChannels; c += 8)
            aie::store_v(out + x * OutputChannels + c, zero);
    };
    for (int x = 0; x < first; ++x)
        clear(x);
    for (int x = last; x < Width; ++x)
        clear(x);

    const BF16 *rows[] = {top, center, bottom};
    auto load = [](const BF16 *p) { return aie::concat(aie::load_v<32>(p), aie::load_v<32>(p + 32)); };
    const auto bias = load(weights + 9 * 64);
    const auto emit = [&](int x, const aie::accum<accfloat, 64> &acc) {
        const auto activated = aie::max(acc.to_vector<BF16>(), BF16(0));
        auto *dst = out + x * OutputChannels;
        [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
            (aie::store_v(dst + I * 8, activated.template extract<8>(I)), ...);
        }(std::make_integer_sequence<unsigned, 8>());
    };
    int x = first;
    if constexpr (!Paired) {
        for (; x + 2 < last; x += 3) {
            aie::accum<accfloat, 64> left(bias), middle(bias), right(bias);
            for (int y = 0; y < 3; ++y) {
                const auto *row = rows[y] + x * 96;
                const auto *coeff = weights + y * 3 * 64;
                auto a = load(row);
                auto b = load(row + 96);
#pragma clang loop unroll(full)
                for (int dx = 0; dx < 3; ++dx) {
                    const auto c = load(row + (dx + 2) * 96);
                    const auto w = load(coeff + dx * 64);
                    left = aie::mac(left, a, w);
                    middle = aie::mac(middle, b, w);
                    right = aie::mac(right, c, w);
                    a = b;
                    b = c;
                }
            }
            emit(x, left);
            emit(x + 1, middle);
            emit(x + 2, right);
        }
    }
    if constexpr (Paired) {
        for (; x + 1 < last; x += 2) {
            aie::accum<accfloat, 64> left(bias), right(bias);
            for (int y = 0; y < 3; ++y) {
                const auto *row = rows[y] + x * 96;
                const auto *coeff = weights + y * 3 * 64;
                auto a = load(row);
#pragma clang loop unroll(full)
                for (int dx = 0; dx < 3; ++dx) {
                    const auto b = load(row + (dx + 1) * 96);
                    const auto w = load(coeff + dx * 64);
                    left = aie::mac(left, a, w);
                    right = aie::mac(right, b, w);
                    a = b;
                }
            }
            emit(x, left);
            emit(x + 1, right);
        }
    }
    for (; x < last; ++x) {
        aie::accum<accfloat, 64> acc(bias);
        for (int y = 0; y < 3; ++y) {
#pragma clang loop unroll(full)
            for (int dx = 0; dx < 3; ++dx) {
                const auto data = load(rows[y] + (x + dx) * 96);
                acc = aie::mac(acc, data, load(weights + (y * 3 + dx) * 64));
            }
        }
        emit(x, acc);
    }
    int color_x = first;
    if constexpr (!Paired) {
        const auto *color_weights = weights + 10 * 64;
        const auto duplicate = [](const BF16 *source) {
            const auto data = aie::load_v<8>(source);
            return aie::concat(data, data, data, data);
        };
        for (; color_x + 3 < last; color_x += 4) {
            aie::accum<accfloat, 32> color(duplicate(color_weights + 9 * 8));
            for (int y = 0; y < 3; ++y) {
                const auto *input = rows[y] + color_x * 96 + 64;
#pragma clang loop unroll(full)
                for (int dx = 0; dx < 3; ++dx) {
                    const auto *pixel = input + dx * 96;
                    const auto values = aie::concat(aie::load_v<8>(pixel), aie::load_v<8>(pixel + 96),
                                                    aie::load_v<8>(pixel + 192), aie::load_v<8>(pixel + 288));
                    color = aie::mac(color, values, duplicate(color_weights + (y * 3 + dx) * 8));
                }
            }
            const auto result = aie::max(color.template to_vector<BF16>(), BF16(0));
            const auto store = [&]<unsigned Lane>() {
                auto *dst = out + (color_x + Lane) * OutputChannels;
                aie::store_v(dst + 64, result.template extract<8>(Lane));
                dst[67] = center[(color_x + Lane + 1) * 96 + 67];
            };
            [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
                (store.template operator()<Lanes>(), ...);
            }(std::make_integer_sequence<unsigned, 4>());
        }
    }
    for (; color_x < last; ++color_x) {
        const auto offset = color_x * 96 + 64;
        const auto color = packed_dot<8, 8, true>(top + offset, center + offset, bottom + offset,
                                                   weights + 10 * 64);
        auto *dst = out + color_x * OutputChannels;
        aie::store_v(dst + 64, color);
        dst[67] = center[offset + 96 + 3];
    }
}
} // namespace

extern "C" void ppmatting_depthwise64pad(const BF16 *top, const BF16 *center, const BF16 *bottom,
                                         BF16 *out, const BF16 *weights)
{
    depthwise64<false>(top, center, bottom, out, weights);
}

extern "C" void ppmatting_depthwise64pair(const BF16 *top, const BF16 *center, const BF16 *bottom,
                                          BF16 *out, const BF16 *weights)
{
    depthwise64<true>(top, center, bottom, out, weights);
}
