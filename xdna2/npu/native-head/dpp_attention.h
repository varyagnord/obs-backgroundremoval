#pragma once

#ifdef PP_DPP_SOFTMAX_VEC
#include "common/exp2_bf16.h"
#endif

namespace {
constexpr int Grid = PP_DPP_GRID, Tokens = Grid * Grid, HeadLanes = 32;
constexpr int HeadsHere = Grid == 2 ? 2 : 1;
constexpr int TokenPitch = Grid == 2 ? 64 : 32;
constexpr int HeadWeights = 8 * PanelStride<256> + 64;
#define PP_ATTN_NAME_I(kernel, grid) kernel##_##grid
#define PP_ATTN_NAME(kernel, grid) PP_ATTN_NAME_I(kernel, grid)

#ifdef PP_DPP_SOFTMAX_VEC
constexpr int ScoreWidth = 32, ScorePad = (Tokens + ScoreWidth - 1) / ScoreWidth * ScoreWidth;

inline void apply_values(const BF *qkv, float *scores, BF *output)
{
    using VectorAcc = aie::accum<accfloat, ScoreWidth>;
    alignas(aie::vector_decl_align) BF weights[ScorePad];
    for (int i = Tokens; i < ScorePad; ++i)
        scores[i] = -1000.0f;
    auto top = aie::load_v<ScoreWidth>(scores);
    for (int i = ScoreWidth; i < ScorePad; i += ScoreWidth)
        top = aie::max(top, aie::load_v<ScoreWidth>(scores + i));
    const auto maximum = aie::broadcast<float, ScoreWidth>(aie::reduce_max(top));
    auto norm = aie::zeros<accfloat, ScoreWidth>();
    for (int i = 0; i < ScorePad; i += ScoreWidth) {
        const auto delta = aie::sub(VectorAcc(aie::load_v<ScoreWidth>(scores + i)), maximum);
        const auto d = bf16_limbs(delta);
        auto x = aie::mul(d.hi, BF(1.4453125f));
        x = aie::mac(x, d.mid, BF(1.4453125f));
        const auto probability = exp2_bf16(x.template to_vector<float>());
        norm = aie::add(norm, probability);
        aie::store_v(weights + i, probability);
    }
    const BF inverse(aie::inv(aie::reduce_add(norm.to_vector<float>())));
    for (int i = 0; i < ScorePad; i += ScoreWidth)
        aie::store_v(weights + i, aie::mul(aie::load_v<ScoreWidth>(weights + i), inverse).to_vector<BF>());
    auto value = aie::zeros<accfloat, HeadLanes>();
#pragma clang loop unroll(disable)
    for (int k = 0; k < Tokens; ++k)
        value = aie::mac(value, aie::load_v<HeadLanes>(qkv + k * Channels + 32), weights[k]);
    aie::store_v(output, aie::min(aie::max(value.to_vector<BF>(), BF(0)), BF(6)));
}
#else
inline float exp_negative(float x)
{
    if (x < -20.0f)
        return 0.0f;
    const int n = static_cast<int>(x * 1.4426950408889634f);
    const float r = x - float(n) * 0.6931471805599453f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666667f + r *
                         (0.04166666667f + r * (0.008333333333f + r * 0.001388888889f)))));
    return p * __builtin_bit_cast(float, uint32_t(n + 127) << 23);
}

inline void apply_values(const BF *qkv, float *scores, BF *output)
{
    float maximum = scores[0];
    for (int k = 1; k < Tokens; ++k)
        maximum = std::max(maximum, scores[k]);
    float norm = 0;
    for (int k = 0; k < Tokens; ++k) {
        scores[k] = exp_negative(scores[k] - maximum);
        norm += scores[k];
    }
    const float inv = 1.0f / norm;
    aie::accum<accfloat, HeadLanes> value = aie::zeros<accfloat, HeadLanes>();
#pragma clang loop unroll(disable)
    for (int k = 0; k < Tokens; ++k) {
        const auto v = aie::load_v<HeadLanes>(qkv + k * Channels + 32);
        value = aie::mac(value, v, BF(scores[k] * inv));
    }
    auto bounded = aie::min(aie::max(value.to_vector<BF>(), BF(0)), BF(6));
    aie::store_v(output, bounded);
}
#endif

#ifndef PP_DPP_MATRIX
__attribute__((noinline)) void run_attention(const BF *qkv, BF *output)
{
#ifdef PP_DPP_SOFTMAX_VEC
    alignas(aie::vector_decl_align) float scores[ScorePad];
#else
    alignas(aie::vector_decl_align) float scores[Tokens];
#endif
    for (int i = 0; i < Tokens; ++i) {
        auto q = aie::load_v<16>(qkv + i * Channels);
        for (int j = 0; j < Tokens; ++j) {
            const auto k = aie::load_v<16>(qkv + j * Channels + 16);
            scores[j] = aie::reduce_add(aie::mul(q, k).to_vector<float>());
        }
        apply_values(qkv, scores, output + i * TokenPitch);
    }
}
#else
inline aie::vector<BF, 64> query_or_key(const BF *input, int row)
{
    // Pad the final block with a duplicate of the last token. Its lanes are masked by the loop bounds.
    auto at = [&](int i) { return aie::load_v<8>(input + std::min(row + i, Tokens - 1) * Channels); };
    return aie::concat(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
}

__attribute__((noinline)) void run_attention(const BF *qkv, BF *output)
{
#ifdef PP_DPP_SOFTMAX_VEC
    constexpr int Pad = ScorePad;
#else
    constexpr int Pad = (Tokens + 7) / 8 * 8;
#endif
    alignas(aie::vector_decl_align) float scores[8][Pad];
    for (int i = 0; i < Tokens; i += 8) {
        const auto q0 = ::to_v64bfp16ebs8(Acc(query_or_key(qkv, i)));
        const auto q1 = ::to_v64bfp16ebs8(Acc(query_or_key(qkv + 8, i)));
        for (int j = 0; j < Tokens; j += 8) {
            const auto k0 = ::to_v64bfp16ebs8(Acc(query_or_key(qkv + 16, j)));
            const auto k1 = ::to_v64bfp16ebs8(Acc(query_or_key(qkv + 24, j)));
            auto a = ::mac_8x8_8x8T_conf(q0, k0, aie::zeros<accfloat, 64>(), false, 0, 0);
            a = ::mac_8x8_8x8T_conf(q1, k1, a, false, 0, 0);
            const auto values = Acc(a).to_vector<float>();
            [&]<unsigned... Lane>(std::integer_sequence<unsigned, Lane...>) {
                (aie::store_v(scores[Lane] + j, values.template extract<8>(Lane)), ...);
            }(std::make_integer_sequence<unsigned, 8>());
        }
        for (int lane = 0; lane < std::min(Tokens - i, 8); ++lane)
            apply_values(qkv, scores[lane], output + (i + lane) * TokenPitch);
    }
}
#endif
}

extern "C" void PP_ATTN_NAME(ppmatting_dpp_heads, PP_DPP_GRID)(
    const BF *__restrict source, BF *__restrict output, const BF *__restrict weights,
    BF *__restrict qkv)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    for (int head = 0; head < HeadsHere; ++head) {
        for (int y = 0; y < Grid; ++y)
            pointwise_row<256, Grid>(source + y * Grid * 256, qkv + y * Grid * Channels, weights + head * HeadWeights);
#ifdef PP_DPP_ATTN_TRACE
        event0();
#endif
        run_attention(qkv, output + head * HeadLanes);
#ifdef PP_DPP_ATTN_TRACE
        event1();
#endif
    }
}

extern "C" void PP_ATTN_NAME(ppmatting_dpp_attn_project, PP_DPP_GRID)(
    const BF *__restrict source, const BF *__restrict residual, BF *__restrict output,
    const BF *__restrict weights, int32_t row, int32_t part)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto *input = source + row * Grid * 256;
    const auto *prior = residual + row * Grid * 256 + part * Channels;
    for (int c = 0; c < Channels; c += 16)
        pointwise_pair<256, Grid, true, 256>(input, output + c, weights + c / 8 * PanelStride<256>, prior + c);
}
