#include <aie_api/aie.hpp>
#include <cstdint>

namespace {
using BF = bfloat16;
constexpr int In = PP_INPUT, Out = PP_OUTPUT, Block = PP_PIXELS;
constexpr int Width = 2 * Block + 1;
}

extern "C" void PP_NAME(const BF *__restrict input, BF *__restrict output, const BF *__restrict weights,
                         int32_t y, int32_t x, int32_t group)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int p = 0; p < Block; ++p) {
        for (int c = 0; c < Out; c += 32) {
#if PP_AVERAGE || PP_FUSED_REDUCE
            const bool edge_x = x + p == 0;
            const BF mul(y == 0 && edge_x ? 0.25f : y == 0 || edge_x ? 1.0f / 6.0f : 1.0f / 9.0f);
            auto average = aie::zeros<accfloat, 32>();
#endif
#if !PP_AVERAGE
            aie::accum<accfloat, 32> value(aie::load_v<32>(weights + 9 * Out + c));
#endif
            for (int ky = 0; ky < 3; ++ky)
                for (int kx = 0; kx < 3; ++kx) {
                    const BF *pixel = input + (ky * Width + 2 * p + kx) * In + group * Out + c;
                    const auto samples = aie::load_v<32>(pixel);
#if PP_AVERAGE || PP_FUSED_REDUCE
                    average = aie::mac(average, samples, mul);
#endif
#if !PP_AVERAGE
                    value = aie::mac(value, samples, aie::load_v<32>(weights + (ky * 3 + kx) * Out + c));
#endif
                }
#if PP_FUSED_REDUCE
            aie::store_v(output + 2 * p * Out + c, value.to_vector<BF>());
            aie::store_v(output + (2 * p + 1) * Out + c, average.to_vector<BF>());
#elif PP_AVERAGE
            aie::store_v(output + p * Out + c, average.to_vector<BF>());
#else
            aie::store_v(output + p * Out + c, value.to_vector<BF>());
#endif
        }
    }
}
