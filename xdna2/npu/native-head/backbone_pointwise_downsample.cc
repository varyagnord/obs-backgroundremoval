#include <aie_api/aie.hpp>
#include <cstdint>
#include <utility>

namespace {
using BF = bfloat16;
using Acc = aie::accum<accfloat, 64>;
constexpr int In = PP_INPUT, Out = PP_OUTPUT;
constexpr int Block = PP_PIXELS, Width = 2 * Block + 1;
constexpr int PanelStride = (64 + (In / 8) * 36 + 63) / 64 * 64;
constexpr int ReductionOffset = Out / 8 * PanelStride + 64;
constexpr int LiveTail = Width - 8;
static_assert(Block == 7 && (Out == 8 || Out == 16));

template <int Live>
inline aie::vector<BF, 64> input_matrix(const BF *source)
{
    const auto at = [&](int lane) { return aie::load_v<8>(source + (lane < Live ? lane : Live - 1) * In); };
    return aie::concat(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
}

template <int Live>
__attribute__((noinline)) void project(const BF *__restrict source, const BF *left, const BF *right,
                                       Acc *__restrict accum)
{
    auto a = accum[0];
    Acc b;
    if constexpr (Out == 16)
        b = accum[1];
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> lhs(
        reinterpret_cast<const bfp16ebs8 *>(left + 64));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> rhs(
        reinterpret_cast<const bfp16ebs8 *>(right + 64));
#pragma clang loop unroll(disable)
    for (int c = 0; c < In; c += 8) {
        const auto x = ::to_v64bfp16ebs8(Acc(input_matrix<Live>(source + c)));
        a = ::mac_8x8_8x8T_conf(x, lhs.pop().to_native(), a, false, 0, 0);
        if constexpr (Out == 16)
            b = ::mac_8x8_8x8T_conf(x, rhs.pop().to_native(), b, false, 0, 0);
    }
    accum[0] = a;
    if constexpr (Out == 16)
        accum[1] = b;
}

template <int Live>
inline void project_row(const BF *source, BF *target, const BF *weights)
{
    alignas(aie::vector_decl_align) Acc sums[Out / 8];
    sums[0] = Acc(aie::load_v<64>(weights));
    if constexpr (Out == 16)
        sums[1] = Acc(aie::load_v<64>(weights + PanelStride));
    project<Live>(source, weights, weights + PanelStride, sums);
    for (int o = 0; o < Out / 8; ++o) {
        const auto result = aie::max(sums[o].to_vector<BF>(), BF(0));
        [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
            (aie::store_v(target + I * Out + o * 8, result.template extract<8>(I)), ...);
        }(std::make_integer_sequence<unsigned, Live>());
    }
}

inline BF pool_scale(int32_t y, int32_t x)
{
    return BF(y == 0 && x == 0 ? 0.25f : y == 0 || x == 0 ? 1.0f / 6.0f : 1.0f / 9.0f);
}

inline void reduce_window(const BF *const *rows, BF *output, const BF *coeff, int32_t y, int32_t x)
{
#if PP_PACKED_PROJECT_REDUCE
    constexpr int Pixels = 32 / Out;
#else
    constexpr int Pixels = 1;
#endif
    for (int p = 0; p < Block; p += Pixels) {
#if PP_PACKED_PROJECT_REDUCE
        auto multiplier = aie::broadcast<BF, 32>(pool_scale(y, 1));
        multiplier.template insert<Out>(0, aie::broadcast<BF, Out>(pool_scale(y, x + p)));
#else
        const auto multiplier = pool_scale(y, x + p);
#endif
        aie::accum<accfloat, 32> depth(aie::load_v<32>(coeff + 9 * 32));
        auto average = aie::zeros<accfloat, 32>();
        for (int ky = 0; ky < 3; ++ky)
            for (int kx = 0; kx < 3; ++kx) {
                auto samples = aie::zeros<BF, 32>();
#if PP_PACKED_PROJECT_REDUCE
                for (int lane = 0; lane < Pixels; ++lane) {
                    const int at = p + lane < Block ? p + lane : Block - 1;
                    const auto *pixel = rows[ky] + (2 * at + kx) * Out;
                    samples.template insert<Out>(lane, aie::load_v<Out>(pixel));
                }
#else
                const auto *pixel = rows[ky] + (2 * p + kx) * Out;
                samples.template insert<8>(0, aie::load_v<8>(pixel));
                if constexpr (Out == 16)
                    samples.template insert<8>(1, aie::load_v<8>(pixel + 8));
#endif
                depth = aie::mac(depth, samples, aie::load_v<32>(coeff + (ky * 3 + kx) * 32));
                average = aie::mac(average, samples, multiplier);
            }
        const auto depth_result = depth.to_vector<BF>();
        const auto mean_result = average.to_vector<BF>();
        [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
            auto store_lane = [&]<unsigned Lane>() {
                const int at = p + Lane;
                if (at < Block) {
                    aie::store_v(output + 2 * at * Out, depth_result.template extract<Out>(Lane));
                    aie::store_v(output + (2 * at + 1) * Out, mean_result.template extract<Out>(Lane));
                }
            };
            (store_lane.template operator()<I>(), ...);
        }(std::make_integer_sequence<unsigned, Pixels>());
    }
}
inline void project_input(const BF *source, BF *target, const BF *weights, bool left_halo, bool top_halo)
{
    const auto zero = aie::zeros<BF, 8>();
    if (top_halo) {
        for (int i = 0; i < Width * Out; i += 8)
            aie::store_v(target + i, zero);
        return;
    }
    project_row<8>(source, target, weights);
    project_row<LiveTail>(source + 8 * In, target + 8 * Out, weights);
    if (left_halo)
        for (int c = 0; c < Out; c += 8)
            aie::store_v(target + c, zero);
}

}

#if PP_PROJECT_ROW_DMA
#define JOIN_SYMBOLS_IMPL(a, b) a##b
#define JOIN_SYMBOLS(a, b) JOIN_SYMBOLS_IMPL(a, b)
extern "C" void PP_NAME(const BF *__restrict row, BF *__restrict cache, const BF *__restrict weights,
                         int32_t y, int32_t x, int32_t slot)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr int Line = Width * Out;
    auto *base = cache + 3 * (x / Block) * Line;
    const int index = slot == 1 ? 2 : slot == 2 ? y & 1 : 1 - (y & 1);
    project_input(row, base + index * Line, weights, x == 0, slot == 0 && y == 0);
}

extern "C" void JOIN_SYMBOLS(PP_NAME, _finish)(const BF *__restrict cache, BF *__restrict result,
                                              const BF *__restrict weights, int32_t y, int32_t x)
{
    constexpr int Line = Width * Out;
    const auto *base = cache + 3 * (x / Block) * Line;
    const BF *lines[] = {base + (1 - (y & 1)) * Line, base + 2 * Line, base + (y & 1) * Line};
    reduce_window(lines, result, weights + ReductionOffset, y, x);
}
#elif PP_REUSE_PROJECT_ROWS
extern "C" void PP_NAME(const BF *__restrict input, BF *__restrict result, const BF *__restrict weights,
                         int32_t y, int32_t x, int32_t begin, BF *__restrict cache)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr int Line = Width * Out;
    auto *base = cache + 2 * (x / Block) * Line;
    auto *bottom = base + (y & 1) * Line;
    auto *top = base + (1 - (y & 1)) * Line;
    alignas(aie::vector_decl_align) BF middle[Line];
    if (y == begin)
        project_input(input, top, weights, x == 0, y == 0);
    project_input(input + Width * In, middle, weights, x == 0, false);
    project_input(input + 2 * Width * In, bottom, weights, x == 0, false);
    const BF *lines[] = {top, middle, bottom};
    reduce_window(lines, result, weights + ReductionOffset, y, x);
}
#else
extern "C" void PP_NAME(const BF *__restrict input, BF *__restrict result, const BF *__restrict weights,
                         int32_t y, int32_t x, int32_t)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    alignas(aie::vector_decl_align) BF intermediate[3 * Width * Out];
    for (int row = 0; row < 3; ++row)
        project_input(input + row * Width * In, intermediate + row * Width * Out, weights,
                      x == 0, row == 0 && y == 0);
    const BF *lines[] = {intermediate, intermediate + Width * Out, intermediate + 2 * Width * Out};
    reduce_window(lines, result, weights + ReductionOffset, y, x);
}
#endif
