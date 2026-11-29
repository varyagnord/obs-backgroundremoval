#pragma once

#include <aie_api/aie.hpp>
#include <type_traits>
#include <utility>

namespace mlff2 {
using BF16 = bfloat16;
using Mac = aie::mmul<8, 8, 8, BF16, BF16, accauto>;
inline constexpr int PerGroup = 5 * 64;
inline constexpr int Matrix = 4 * PerGroup;

template <int Pitch, int Width>
inline aie::vector<BF16, 64> sample(const BF16 *row, int start, int channel)
{
    auto at = [&](int index) {
        const int pixel = start + index < Width ? start + index : Width - 1;
        return aie::load_v<8>(row + pixel * Pitch + channel);
    };
    return aie::concat(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
}

template <int Pitch, int Width, int OutputPitch = Pitch, bool Packed = false>
__attribute__((always_inline)) inline void project(const BF16 *row, BF16 *output, const BF16 *weights)
{
    using Acc = std::conditional_t<Packed, aie::accum<accfloat, 64>, Mac>;
    for (int start = 0; start < Width; start += 8) {
        Acc a(aie::load_v<64>(weights + (Packed ? 0 : 4 * 64)));
        Acc b(aie::load_v<64>(weights + (Packed ? 64 : PerGroup + 4 * 64)));
        Acc c(aie::load_v<64>(weights + (Packed ? 128 : 2 * PerGroup + 4 * 64)));
        Acc d(aie::load_v<64>(weights + (Packed ? 192 : 3 * PerGroup + 4 * 64)));
        if constexpr (Packed) {
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> panels(
                reinterpret_cast<const bfp16ebs8 *>(weights + 256));
            for (int k = 0; k < 4; ++k) {
                const auto data = ::to_v64bfp16ebs8(Acc(sample<Pitch, Width>(row, start, k * 8)));
                a = ::mac_8x8_8x8T_conf(data, panels.pop().to_native(), a, false, 0, 0);
                b = ::mac_8x8_8x8T_conf(data, panels.pop().to_native(), b, false, 0, 0);
                c = ::mac_8x8_8x8T_conf(data, panels.pop().to_native(), c, false, 0, 0);
                d = ::mac_8x8_8x8T_conf(data, panels.pop().to_native(), d, false, 0, 0);
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                const auto data = sample<Pitch, Width>(row, start, k * 8);
                const auto *panel = weights + k * 64;
                a.mac(data, aie::load_v<64>(panel));
                b.mac(data, aie::load_v<64>(panel + PerGroup));
                c.mac(data, aie::load_v<64>(panel + 2 * PerGroup));
                d.mac(data, aie::load_v<64>(panel + 3 * PerGroup));
            }
        }
        const auto r0 = a.template to_vector<BF16>();
        const auto r1 = b.template to_vector<BF16>();
        const auto r2 = c.template to_vector<BF16>();
        const auto r3 = d.template to_vector<BF16>();
        auto store = [&]<unsigned Lane>() {
            const int x = start + Lane;
            if (x < Width) {
                auto *dst = output + x * OutputPitch;
                if constexpr (OutputPitch % 32 == 0) {
                    aie::store_v(dst, aie::concat(r0.template extract<8>(Lane), r1.template extract<8>(Lane),
                                                 r2.template extract<8>(Lane), r3.template extract<8>(Lane)));
                } else {
                    static_assert(OutputPitch % 8 == 0);
                    aie::store_v(dst, r0.template extract<8>(Lane));
                    aie::store_v(dst + 8, r1.template extract<8>(Lane));
                    aie::store_v(dst + 16, r2.template extract<8>(Lane));
                    aie::store_v(dst + 24, r3.template extract<8>(Lane));
                }
            }
        };
        [&]<unsigned... Lanes>(std::integer_sequence<unsigned, Lanes...>) {
            (store.template operator()<Lanes>(), ...);
        }(std::make_integer_sequence<unsigned, 8>());
    }
}

} // namespace mlff2
