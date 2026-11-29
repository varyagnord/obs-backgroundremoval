#include <aie_api/aie.hpp>
#include <utility>

namespace {
using BF16 = bfloat16;
using Mac = aie::mmul<8, 8, 8, BF16, BF16, accauto>;
constexpr int Pitch = 96;
constexpr int Width = 29;
constexpr int PatchOffset = 56;
constexpr int KBlocks = 5;
constexpr int Group = (KBlocks + 1) * 64;

inline aie::vector<BF16, 64> read_panel(const BF16 *row, int start, int k)
{
    auto load = [&](int lane) {
        const int i = start + lane < Width ? start + lane : Width - 1;
        const auto part = aie::load_v<8>(row + i * Pitch + PatchOffset + k * 8);
        if (k != KBlocks - 1)
            return part;
        return aie::select(aie::zeros<BF16, 8>(), part, aie::mask<8>::from_uint32(15u));
    };
    return aie::concat(load(0), load(1), load(2), load(3), load(4), load(5), load(6), load(7));
}
}

extern "C" void ppmatting_stem(BF16 *__restrict row, const BF16 *__restrict coeff)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int start = 0; start < Width; start += 8) {
        Mac a(aie::load_v<64>(coeff + KBlocks * 64));
        Mac b(aie::load_v<64>(coeff + Group + KBlocks * 64));
        Mac c(aie::load_v<64>(coeff + 2 * Group + KBlocks * 64));
        Mac d(aie::load_v<64>(coeff + 3 * Group + KBlocks * 64));
        for (int k = 0; k < KBlocks; ++k) {
            const auto input = read_panel(row, start, k);
            const auto *w = coeff + k * 64;
            a.mac(input, aie::load_v<64>(w));
            b.mac(input, aie::load_v<64>(w + Group));
            c.mac(input, aie::load_v<64>(w + 2 * Group));
            d.mac(input, aie::load_v<64>(w + 3 * Group));
        }
        const auto r0 = aie::max(a.to_vector<BF16>(), BF16(0));
        const auto r1 = aie::max(b.to_vector<BF16>(), BF16(0));
        const auto r2 = aie::max(c.to_vector<BF16>(), BF16(0));
        const auto r3 = aie::max(d.to_vector<BF16>(), BF16(0));
        auto store = [&]<unsigned Lane>() {
            const int x = start + Lane;
            if (x < Width) {
                auto *dst = row + x * Pitch;
                aie::store_v(dst, aie::concat(r0.template extract<8>(Lane), r1.template extract<8>(Lane),
                                             r2.template extract<8>(Lane), r3.template extract<8>(Lane)));
            }
        };
        [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
            (store.template operator()<Lanes>(), ...);
        }(std::make_integer_sequence<unsigned, 8>());
    }

    // Pooling consumes the same four RGB samples as the lower-right 2x2 of
    // the convolution patch.
    for (int x = 0; x < Width; ++x) {
        auto *pixel = row + x * Pitch;
        const auto *rgb = pixel + PatchOffset;
        constexpr int block[4] = {4, 5, 7, 8};
        for (int i = 0; i < 4; ++i)
            for (int channel = 0; channel < 3; ++channel)
                pixel[32 + i * 3 + channel] = rgb[4 * block[i] + channel];
        pixel[44] = rgb[4 * block[0] + 3];
    }
}
