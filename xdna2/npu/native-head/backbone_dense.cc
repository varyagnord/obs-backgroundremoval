#include <aie_api/aie.hpp>
#include <cstdint>
#include <utility>

namespace {
using BF = bfloat16;
using Acc = aie::accum<accfloat, 64>;
constexpr int In = PP_INPUT, Out = PP_OUTPUT, Block = PP_PIXELS, Kernel = PP_KERNEL_SIZE;
constexpr int Pitch = Block + Kernel - 1;
constexpr int Panels = Kernel * Kernel * In / 8;
constexpr int PanelStride = (64 + Panels * 36 + 63) / 64 * 64;

inline aie::vector<BF, 64> input_matrix(const BF *source)
{
    const auto at = [&](int lane) { return aie::load_v<8>(source + (lane < Block ? lane : Block - 1) * In); };
    return aie::concat(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
}

inline Acc bias(const BF *weights)
{
    const auto values = aie::load_v<8>(weights);
    return Acc(aie::concat(values, values, values, values, values, values, values, values));
}

template <bool Pair>
__attribute__((noinline)) void convolution(const BF *__restrict input, const BF *__restrict left,
                                            const BF *__restrict right, Acc *__restrict sums)
{
    auto a = sums[0];
    Acc b;
    if constexpr (Pair)
        b = sums[1];
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> lhs(
        reinterpret_cast<const bfp16ebs8 *>(left + 64));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> rhs(
        reinterpret_cast<const bfp16ebs8 *>(right + 64));
    for (int i = 0; i < Kernel * Kernel; ++i) {
        const auto *window = input + ((i / Kernel) * Pitch + i % Kernel) * In;
#pragma clang loop unroll(disable)
        for (int k = 0; k < In; k += 8) {
            const auto x = ::to_v64bfp16ebs8(Acc(input_matrix(window + k)));
            a = ::mac_8x8_8x8T_conf(x, lhs.pop().to_native(), a, false, 0, 0);
            if constexpr (Pair)
                b = ::mac_8x8_8x8T_conf(x, rhs.pop().to_native(), b, false, 0, 0);
        }
    }
    sums[0] = a;
    if constexpr (Pair)
        sums[1] = b;
}

inline void emit(BF *target, const Acc &result)
{
    const auto y = aie::max(result.to_vector<BF>(), BF(0));
    [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
        (aie::store_v(target + I * Out, y.template extract<8>(I)), ...);
    }(std::make_integer_sequence<unsigned, Block>());
}
}

extern "C" void PP_NAME(const BF *__restrict input, BF *__restrict target, const BF *__restrict weights)
{
#ifdef PP_BACKBONE_TRACE
    event0();
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr bool Pair = Out > 8;
    constexpr int Step = Pair ? 16 : 8;
    for (int o = 0; o < Out; o += Step) {
        const auto *first = weights + o / 8 * PanelStride;
        const auto *second = Pair ? first + PanelStride : first;
        alignas(aie::vector_decl_align) Acc sums[Pair ? 2 : 1];
        sums[0] = bias(first);
        if constexpr (Pair)
            sums[1] = bias(second);
        convolution<Pair>(input, first, second, sums);
        emit(target + o, sums[0]);
        if constexpr (Pair)
            emit(target + o + 8, sums[1]);
    }
#ifdef PP_BACKBONE_TRACE
    event1();
#endif
}

#ifdef PP_STREAM_ROWS
#ifdef PP_RESIDENT_ROWS
extern "C" void PP_STREAM_NAME(const BF *first, const BF *second,
                                BF *__restrict target, const BF *__restrict weights)
{
    static_assert(Out == 8 && Kernel == 3);
    aie::set_rounding(aie::rounding_mode::conv_even);
    auto result = bias(weights);
#pragma clang loop unroll(disable)
    for (int row = 0; row < Kernel; ++row) {
        const auto *source = row & 1 ? second : first;
        acquire_greater_equal(PP_ROW_READY, 1);
        const auto *matrix = weights + 64 + row * Kernel * (In / 8) * 36;
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> coefficients(
            reinterpret_cast<const bfp16ebs8 *>(matrix));
        __builtin_aie2p_sched_barrier();
#pragma clang loop unroll(disable)
        for (int x = 0; x < Kernel; ++x) {
            const auto *window = source + x * In;
#pragma clang loop unroll(disable)
            for (int c = 0; c < In; c += 8) {
                const auto a = ::to_v64bfp16ebs8(Acc(input_matrix(window + c)));
                result = ::mac_8x8_8x8T_conf(a, coefficients.pop().to_native(), result, false, 0, 0);
            }
        }
        __builtin_aie2p_sched_barrier();
        release(PP_ROW_ROOM, 1);
    }
    emit(target, result);
}
#else
namespace {
auto load_partial(const float *state)
{
    return Acc(aie::concat(aie::load_v<16>(state), aie::load_v<16>(state + 16),
                           aie::load_v<16>(state + 32), aie::load_v<16>(state + 48)));
}

void store_partial(float *state, const Acc &result)
{
    const auto v = result.to_vector<float>();
    [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
        (aie::store_v(state + I * 16, v.template extract<16>(I)), ...);
    }(std::make_integer_sequence<unsigned, 4>());
}
}
extern "C" void PP_STREAM_NAME(const BF *__restrict input, BF *__restrict target,
                                const BF *__restrict weights, float *__restrict state, int32_t row)
{
    static_assert(Out == 8 && Kernel == 3);
#ifdef PP_BACKBONE_TRACE
    event0();
#endif
    aie::set_rounding(aie::rounding_mode::conv_even);
    auto result = row == 0 ? bias(weights) : load_partial(state);
    const auto *matrix = weights + 64 + row * Kernel * (In / 8) * 36;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> coefficients(
        reinterpret_cast<const bfp16ebs8 *>(matrix));
    for (int x = 0; x < Kernel; ++x) {
        const auto *window = input + x * In;
#pragma clang loop unroll(disable)
        for (int c = 0; c < In; c += 8) {
            const auto a = ::to_v64bfp16ebs8(Acc(input_matrix(window + c)));
            result = ::mac_8x8_8x8T_conf(a, coefficients.pop().to_native(), result, false, 0, 0);
        }
    }
    if (row == Kernel - 1)
        emit(target, result);
    else
        store_partial(state, result);
#ifdef PP_BACKBONE_TRACE
    event1();
#endif
}
#endif

#endif // PP_STREAM_ROWS
