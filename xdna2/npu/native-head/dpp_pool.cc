#include <aie_api/aie.hpp>
#include <cstdint>

static void pool(const bfloat16 *__restrict source, bfloat16 *__restrict target,
                                   const uint16_t *__restrict offsets, const bfloat16 *__restrict weights,
                                   const uint16_t *__restrict starts, int32_t tokens, int32_t slice)
{
    using BF = bfloat16;
    constexpr int Channels = 256, Slice = 64;
    aie::set_rounding(aie::rounding_mode::conv_even);
    const int width = slice < 0 ? Channels : Slice;
    const int bias = slice < 0 ? 0 : slice * Slice;
    for (int p = 0; p < tokens; ++p) {
        const int begin = starts[p], end = starts[p + 1];
        for (int c = 0; c < width; c += 32) {
            auto sum = aie::zeros<accfloat, 32>();
            for (int t = begin; t < end; ++t)
                sum = aie::mac(sum, aie::load_v<32>(source + offsets[t] * Channels + bias + c), weights[t]);
            aie::store_v(target + p * width + c, sum.to_vector<BF>());
        }
    }
}

#define PP_POOL_ALIAS(size) \
extern "C" void ppmatting_dpp_pool_##size(const bfloat16 *src, bfloat16 *out, const uint16_t *index, \
                                        const bfloat16 *mix, const uint16_t *starts, int32_t tokens, int32_t part) \
{ pool(src, out, index, mix, starts, tokens, part); }
PP_POOL_ALIAS(2)
PP_POOL_ALIAS(4)
PP_POOL_ALIAS(6)
