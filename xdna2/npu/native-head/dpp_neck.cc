#include <aie_api/aie.hpp>
#include <cstdint>

namespace {
template <int C, int Scale>
void pool(const bfloat16 *__restrict input, bfloat16 *__restrict output)
{
    using BF = bfloat16;
    aie::set_rounding(aie::rounding_mode::conv_even);
    const BF weight(1.0f / (Scale * Scale));
    for (int c = 0; c < C; c += 32) {
        auto sum = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable)
        for (int p = 0; p < Scale * Scale; ++p)
            sum = aie::mac(sum, aie::load_v<32>(input + p * C + c), weight);
        aie::store_v(output + c, sum.to_vector<BF>());
    }
}
}
#define PP_DPP_POOL(C, Scale) \
extern "C" void ppmatting_dpp_neck_##C(const bfloat16 *source, bfloat16 *output) { pool<C, Scale>(source, output); }
PP_DPP_POOL(64, 16)
PP_DPP_POOL(256, 8)
PP_DPP_POOL(512, 4)
PP_DPP_POOL(1024, 2)
