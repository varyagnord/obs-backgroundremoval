#include <aie_api/aie.hpp>
#include <utility>
#define PP_STATIC_ATTENTION
#include "spatial_attention.h"

namespace {
using BF = bfloat16;
using Acc = aie::accum<accfloat, 64>;
#if defined(PP_MLFF32)
constexpr int Branch = 256, OutputStride = 8, BranchCount = 2, Block = 2, FirstRows = 2;
#define ppmatting_mlff8_attention ppmatting_mlff32_attention
#define ppmatting_mlff8_projection ppmatting_mlff32_projection
#define ppmatting_split ppmatting_mlff32_attention_split
#define ppmatting_split_cached ppmatting_mlff32_attention_split_cached
#elif defined(PP_MLFF16)
constexpr int Branch = 128, OutputStride = 8, BranchCount = 3, Block = 4, FirstRows = 1;
#define ppmatting_split ppmatting_mlff16_attention_split
#define ppmatting_split_cached ppmatting_mlff16_attention_split_cached
#define ppmatting_mlff8_attention ppmatting_mlff16_attention
#define ppmatting_mlff8_projection ppmatting_mlff16_projection
#else
constexpr int Branch = 96, OutputStride = 16, BranchCount = 3, Block = 4, FirstRows = 1;
#endif
constexpr int Active = BranchCount * Branch, Pitch = Block + 2;
#ifdef PP_WIDE_ATTENTION
constexpr int Channels = Active + 32;
#else
constexpr int Channels = Active + 8;
#endif
#ifdef PP_MLFF_PACKED_ATTENTION
constexpr bool PackedAttention = true;
#else
constexpr bool PackedAttention = false;
#endif
using Attention = ppmatting::SpatialAttention<Channels, Branch, Block + 6, 7, true, BranchCount, Block, FirstRows, PackedAttention>;

inline aie::vector<BF, 64> inputs(const BF *first)
{
    const auto leading = aie::concat(aie::load_v<8>(first), aie::load_v<8>(first + Channels));
    if constexpr (Block == 2)
        return aie::concat(leading, aie::zeros<BF, 16>(), aie::zeros<BF, 16>(), aie::zeros<BF, 16>());
    const auto trailing = aie::concat(aie::load_v<8>(first + 2 * Channels), aie::load_v<8>(first + 3 * Channels));
    return aie::concat(aie::concat(leading, trailing), aie::zeros<BF, 32>());
}
#ifdef PP_MLFF8_CYCLES
void save_cycles(BF *output, unsigned cycles)
{
    for (int digit = 0; digit < 3; ++digit)
        output[digit] = BF((cycles >> (7 * digit)) & 127);
}
#endif
} // namespace

extern "C" void ppmatting_mlff8_attention(BF *__restrict source, const BF *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_MLFF8_CYCLES
    const auto start = get_cycles();
#endif
    Attention::apply(source, weights);
#ifdef PP_MLFF8_CYCLES
    save_cycles(source + (3 * (Block + 6) + 3) * Channels + Active + 1,
                unsigned(get_cycles() - start));
#endif
}


#if defined(PP_MLFF16) || defined(PP_MLFF32)
extern "C" void ppmatting_split(BF *__restrict first, BF *__restrict rest,
                                                const BF *__restrict weights)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    Attention::apply(first, weights, nullptr, false, rest);
}
#ifdef PP_MLFF8_CARRY
extern "C" void ppmatting_split_cached(BF *__restrict first, BF *__restrict rest,
                                                       const BF *__restrict weights,
                                                       BF *__restrict summaries, int32_t patch)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    Attention::apply(first, weights, summaries, patch != 0, rest);
}
#endif
#endif


#ifdef PP_MLFF8_CARRY
extern "C" void ppmatting_mlff8_attention_cached(BF *__restrict source, const BF *__restrict weights,
                                                 BF *__restrict summaries, int32_t patch)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    Attention::apply(source, weights, summaries, patch != 0);
}
#endif

namespace {
constexpr int PanelWords = 36;
constexpr int DotPanels = Active / 8;

__attribute__((noinline)) void accumulate_tap(const BF *__restrict pixel, const BF *__restrict weights,
                                             Acc *__restrict value)
{
    Acc result = *value;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> stream(
        reinterpret_cast<const bfp16ebs8 *>(weights));
#pragma clang loop unroll(disable)
    for (int k = 0; k < Active; k += 8) {
        const auto input = ::to_v64bfp16ebs8(Acc(inputs(pixel + k)));
        result = ::mac_8x8_8x8T_conf(input, stream.pop().to_native(), result, false, 0, 0);
    }
    *value = result;
}

#ifdef PP_MLFF8_PAIR
__attribute__((noinline)) void accumulate_pair(const BF *__restrict pixel,
                                               const BF *__restrict left, const BF *__restrict right,
                                               Acc *__restrict a, Acc *__restrict b)
{
    Acc lo = *a, hi = *b;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> x(reinterpret_cast<const bfp16ebs8 *>(left));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> y(reinterpret_cast<const bfp16ebs8 *>(right));
#pragma clang loop unroll(disable)
    for (int k = 0; k < Active; k += 8) {
        const auto act = ::to_v64bfp16ebs8(Acc(inputs(pixel + k)));
        lo = ::mac_8x8_8x8T_conf(act, x.pop().to_native(), lo, false, 0, 0);
        hi = ::mac_8x8_8x8T_conf(act, y.pop().to_native(), hi, false, 0, 0);
    }
    *a = lo;
    *b = hi;
}
#endif

inline Acc initial(const BF *weights)
{
    const auto bias = aie::load_v<8>(weights);
    return Acc(aie::concat(bias, bias, bias, bias, bias, bias, bias, bias));
}

__attribute__((noinline)) void project_half(const BF *__restrict source, BF *__restrict destination,
                                            const BF *__restrict weights)
{
    alignas(aie::vector_decl_align) Acc result = initial(weights);
    weights += 64;
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            accumulate_tap(source + (y * Pitch + x) * Channels, weights, &result);
            weights += DotPanels * PanelWords;
        }
    const auto v = aie::max(result.to_vector<BF>(), BF(0));
    auto write = [&]<unsigned K>() {
        aie::store_v(destination + K * OutputStride, v.template extract<8>(K));
    };
    [&]<unsigned... K>(std::integer_sequence<unsigned, K...>) {
        (write.template operator()<K>(), ...);
    }(std::make_integer_sequence<unsigned, Block>());
}
} // namespace

extern "C" void ppmatting_mlff8_projection(const BF *__restrict source, BF *__restrict destination,
                                           const BF *__restrict weights)
{
    constexpr int PanelBytes = 72, Panels = 9 * Active / 8;
    constexpr int WeightPart = 64 + Panels * PanelBytes / 2 + 128;
    aie::set_rounding(aie::rounding_mode::conv_even);
#ifdef PP_MLFF8_CYCLES
    const auto start = get_cycles();
#endif
#ifdef PP_MLFF8_PAIR
    const auto *right = weights + WeightPart;
    alignas(aie::vector_decl_align) Acc lo = initial(weights), hi = initial(right);
    weights += 64;
    right += 64;
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            accumulate_pair(source + (y * Pitch + x) * Channels, weights, right, &lo, &hi);
            weights += DotPanels * PanelWords;
            right += DotPanels * PanelWords;
        }
    const auto a = aie::max(lo.to_vector<BF>(), BF(0));
    const auto b = aie::max(hi.to_vector<BF>(), BF(0));
    auto write = [&]<unsigned K>() {
        aie::store_v(destination + K * 16, aie::concat(a.template extract<8>(K), b.template extract<8>(K)));
    };
    [&]<unsigned... K>(std::integer_sequence<unsigned, K...>) {
        (write.template operator()<K>(), ...);
    }(std::make_integer_sequence<unsigned, Block>());
#else
    project_half(source, destination, weights);
    if constexpr (OutputStride > 8)
        project_half(source, destination + 8, weights + WeightPart);
#endif
#ifdef PP_MLFF8_CYCLES
    const auto elapsed = unsigned(get_cycles() - start);
    const auto *input = source + (Pitch + 1) * Channels + Active + 1;
    for (int digit = 0; digit < 3; ++digit)
        destination[digit] = input[digit];
    save_cycles(destination + 3, elapsed);
#endif
}


#ifdef PP_ATTENTION_PROBE
extern "C" void ppmatting_mlff8_probe(const BF *__restrict source, BF *__restrict destination,
                                      const BF *)
{
    for (int x = 0; x < Block; ++x) {
        const auto *center = source + (Pitch + 1 + x) * Channels;
        auto values = aie::zeros<BF, 16>();
        values.set(center[Active + 1], 0);
        values.set(center[Active + 2], 1);
        values.set(center[Active + 3], 2);
        aie::store_v(destination + x * 16, values);
    }
}
#endif
