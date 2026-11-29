#include <aie_api/aie.hpp>
#include <cstdint>
#include <utility>

namespace {
using BF = bfloat16;
constexpr int Channels = 64, Pixels = 28;
#ifdef PP_DPP_FIXED
#include "dpp_resize_layout.inc"

template <unsigned P>
__attribute__((always_inline)) inline void merge_fixed(const BF *input, BF *output, const BF *weights)
{
    for (int c = 0; c < Channels; c += 32) {
        aie::accum<accfloat, 32> sum(aie::load_v<32>(input + P * Channels + c));
#pragma clang loop unroll(full)
        for (int t = DppBounds[P]; t < DppBounds[P + 1]; ++t)
            sum = aie::mac(sum, aie::load_v<32>(input + DppOffsets[t] * Channels + c), weights[t]);
        aie::store_v(output + P * Channels + c, sum.to_vector<BF>());
    }
}
#endif
}

extern "C" void ppmatting_dpp_merge(const BF *__restrict input, BF *__restrict output,
                                     const uint16_t *__restrict offsets, const BF *__restrict weights,
                                     const uint16_t *__restrict bounds)
{
#ifdef PP_DPP_TRACE
    event0();
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_DPP_FIXED
    [&]<unsigned... P>(std::integer_sequence<unsigned, P...>) {
        (merge_fixed<P>(input, output, weights), ...);
    }(std::make_integer_sequence<unsigned, Pixels>());
#else
    for (int pixel = 0; pixel < Pixels; ++pixel) {
#ifdef PP_DPP_COMPACT
        const int begin = bounds[pixel], end = bounds[pixel + 1];
#else
        const int begin = pixel * 12, end = begin + 12;
#endif
        for (int c = 0; c < Channels; c += 32) {
            aie::accum<accfloat, 32> sum(aie::load_v<32>(input + pixel * Channels + c));
            // The three resized residuals are added in graph order, from the 6x6 grid to 2x2.
            for (int t = begin; t < end; ++t) {
                sum = aie::mac(sum, aie::load_v<32>(input + offsets[t] * Channels + c), weights[t]);
            }
            aie::store_v(output + pixel * Channels + c, sum.to_vector<BF>());
        }
    }
#endif
#ifdef PP_DPP_TRACE
    event1();
#endif
}
