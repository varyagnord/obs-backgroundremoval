#pragma once
#include <aie_api/aie.hpp>
#include <cstdint>
#include <utility>
#include "activation/sigmoid_lut.h"

namespace ppmatting {
template <int Channels, int BranchWidth, int SourceWidth, int AttnRows, bool EqualBranches = false, int BranchCount = 3,
          int WindowStep = 4, int FirstRows = 1, bool PackedMatrices = false,
          int StripePatches = 1, int VerticalStep = 0>
struct SpatialAttention {
    using BF16 = bfloat16;
    using Mac = aie::mmul<8, 8, 8, BF16, BF16, accauto>;
    static_assert(BranchWidth == 32 || BranchWidth == 64 || (EqualBranches && BranchWidth % 32 == 0));

    static constexpr int SummaryWidth = SourceWidth;
    static constexpr int MidWidth = SourceWidth - 2;
    static constexpr int AttnChannels = 8;
    static constexpr int AttnPitch = ((MidWidth + 7) / 8 + 1) * 8;
    static constexpr int Valid = (EqualBranches ? BranchCount * BranchWidth : 2 * BranchWidth + 3);
    static constexpr int PayloadWidth = SourceWidth - 4;
    static constexpr int AttnWeightLength = 9 * 64;
    static constexpr int AttnBiasLength = 64;
    static constexpr int PackedPanelWords = 36; // 72 bytes per 8 × 8 BFP16 EBS8 panel.
    static constexpr int PackedLayerWords = ((AttnBiasLength + 9 * PackedPanelWords + 63) / 64) * 64;
    static constexpr bool UseAlignedLoads = EqualBranches ||
        (Channels % 8 == 0 && ((WindowStep == 16 && BranchWidth == 32) ||
                              (PackedMatrices && WindowStep == 8 && BranchWidth == 64)));
    static constexpr bool PairSummaries = PackedMatrices &&
        ((!EqualBranches && UseAlignedLoads && VerticalStep > 0) ||
         (EqualBranches && ((BranchCount == 2 && BranchWidth == 256) ||
                            (BranchCount == 3 && (BranchWidth == 96 || BranchWidth == 128)))));

    static inline void gate_section(BF16 *__restrict position, int length, BF16 scale)
    {
#ifdef PP_WIDE_ATTENTION
        if constexpr (BranchCount == 2) {
            for (int c = 0; c < length; c += 32) {
                const auto activation = aie::load_v<32>(position + c);
                aie::store_v(position + c, aie::mul(activation, scale).to_vector<BF16>());
            }
            return;
        }
#endif
#if defined(PP_TAIL_GATE_VECTOR) || defined(PP_MLFF_PACKED_ATTENTION) || defined(PP_COARSE_SUMMARY_CARRY)
        if constexpr (UseAlignedLoads) {
            static_assert(Channels % 8 == 0 && BranchWidth % 32 == 0);
            // Four aligned groups of eight lanes share one BF16 multiplication.
            for (int c = 0; c < length; c += 32) {
                auto *lanes = position + c;
                const auto activation = aie::concat(aie::load_v<8>(lanes), aie::load_v<8>(lanes + 8),
                                                    aie::load_v<8>(lanes + 16), aie::load_v<8>(lanes + 24));
                const auto gated = aie::mul(activation, scale).to_vector<BF16>();
                aie::store_v(lanes, gated.template extract<8>(0));
                aie::store_v(lanes + 8, gated.template extract<8>(1));
                aie::store_v(lanes + 16, gated.template extract<8>(2));
                aie::store_v(lanes + 24, gated.template extract<8>(3));
            }
            return;
        }
#endif
        for (int c = 0; c < length; c += 8) {
            const auto activation = aie::load_v<8>(position + c);
            aie::store_v(position + c, aie::mul(activation, scale).to_vector<BF16>());
        }
    }

#ifdef PP_COARSE_AUXILIARY_DMA
    // Share the gate body across the four pixel lanes to shrink the tile image.
    __attribute__((noinline))
#endif
    static inline void gate_pixel(BF16 *pixel, BF16 a, BF16 b, BF16 c)
    {
#ifdef PP_ATTENTION_PROBE
        if constexpr (EqualBranches) {
            pixel[Valid + 1] = a;
            pixel[Valid + 2] = b;
            pixel[Valid + 3] = c;
        }
#endif
        gate_section(pixel, BranchWidth, a);
        gate_section(pixel + BranchWidth, BranchWidth, b);
        if constexpr (EqualBranches) {
            if constexpr (BranchCount == 3)
                gate_section(pixel + BranchWidth * 2, BranchWidth, c);
        }
        else {
#ifdef PP_TAIL_GATE_VECTOR
            auto *color = pixel + BranchWidth * 2;
            const auto value = aie::load_v<8>(color);
            const auto scaled = aie::mul(value, c).to_vector<BF16>();
            aie::store_v(color, aie::select(value, scaled, aie::mask<8>::from_uint32(0x07u)));
#else
            for (int channel = BranchWidth * 2; channel < BranchWidth * 2 + 3; ++channel)
                pixel[channel] = BF16(float(pixel[channel]) * float(c));
#endif
        }
    }

    static bool inside(const BF16 *position)
    {
        // The MLFF DMA carries a binary BF16 validity marker.
#ifdef PP_TAIL_GATE_VECTOR
        return __builtin_bit_cast(uint16_t, position[Valid]) != 0;
#else
        if constexpr (BranchWidth == 64 || EqualBranches)
            return __builtin_bit_cast(uint16_t, position[Valid]) != 0;
        return float(position[Valid]) > 0;
#endif
    }

    static inline aie::vector<BF16, 32> load_branch_group(const BF16 *ptr)
    {
#ifdef PP_WIDE_ATTENTION
        if constexpr (BranchCount == 2)
            return aie::load_v<32>(ptr);
#endif
        if constexpr (UseAlignedLoads)
            return aie::concat(aie::load_v<8>(ptr), aie::load_v<8>(ptr + 8),
                               aie::load_v<8>(ptr + 16), aie::load_v<8>(ptr + 24));
        return aie::load_unaligned_v<32>(ptr);
    }

    static inline aie::vector<BF16, 64> attention_samples(const BF16 *ptr)
    {
        if constexpr (UseAlignedLoads)
            return aie::concat(aie::load_v<8>(ptr), aie::load_v<8>(ptr + 8),
                               aie::load_v<8>(ptr + 16), aie::load_v<8>(ptr + 24),
                               aie::load_v<8>(ptr + 32), aie::load_v<8>(ptr + 40),
                               aie::load_v<8>(ptr + 48), aie::load_v<8>(ptr + 56));
        return aie::load_unaligned_v<64>(ptr);
    }

    static inline void summarize_branch_pair(const BF16 *pixel, aie::vector<BF16, AttnChannels> &values)
    {
        const auto first = load_branch_group(pixel);
        const auto second = load_branch_group(pixel + BranchWidth);
        // Interleave the branches while preserving the FP32 reduction order in each.
        using Acc = aie::accum<accfloat, 32>;
        auto first_max = first;
        auto second_max = second;
        const auto halves = [&] {
            if constexpr (EqualBranches && BranchWidth >= 96) {
                Acc first_sum(first), second_sum(second);
                for (int channel = 32; channel < BranchWidth; channel += 32) {
                    const auto first_tail = load_branch_group(pixel + channel);
                    const auto second_tail = load_branch_group(pixel + BranchWidth + channel);
                    first_sum = aie::add(first_sum, first_tail);
                    second_sum = aie::add(second_sum, second_tail);
                    first_max = aie::max(first_max, first_tail);
                    second_max = aie::max(second_max, second_tail);
                }
                const auto [lower, upper] = aie::interleave_zip(
                    first_sum.template to_vector<float>(), second_sum.template to_vector<float>(), 1);
                return aie::add(Acc(lower), Acc(upper));
            } else {
                const auto [lower, upper] = aie::interleave_zip(first, second, 1);
                Acc lower_sum(lower), upper_sum(upper);
                for (int channel = 32; channel < BranchWidth; channel += 32) {
                    const auto first_tail = load_branch_group(pixel + channel);
                    const auto second_tail = load_branch_group(pixel + BranchWidth + channel);
                    const auto [lower_tail, upper_tail] = aie::interleave_zip(first_tail, second_tail, 1);
                    lower_sum = aie::add(lower_sum, lower_tail);
                    upper_sum = aie::add(upper_sum, upper_tail);
                    first_max = aie::max(first_max, first_tail);
                    second_max = aie::max(second_max, second_tail);
                }
                return aie::add(lower_sum, upper_sum);
            }
        }();
        auto sums = aie::add(halves.template extract<16>(0), halves.template extract<16>(1));
        using UpperHalf = aie::detail::filter<accfloat, 16, aie::detail::FilterOp::Odd>;
        sums = aie::add(sums, UpperHalf::run(sums, 8).template grow<16>());
        sums = aie::add(sums, UpperHalf::run(sums, 4).template grow<16>());
        sums = aie::add(sums, UpperHalf::run(sums, 2).template grow<16>());
        if constexpr ((BranchWidth & (BranchWidth - 1)) != 0) {
            const auto reduced = sums.template to_vector<float>();
            values.set(BF16(reduced.get(0) * (1.0f / BranchWidth)), 0);
            values.set(aie::reduce_max(first_max), 1);
            values.set(BF16(reduced.get(1) * (1.0f / BranchWidth)), 2);
            values.set(aie::reduce_max(second_max), 3);
            return;
        }
        const auto rounded = sums.template to_vector<BF16>();
        const auto mean = [&](unsigned lane) -> BF16 {
            const auto value = rounded.get(lane);
            const auto bits = __builtin_bit_cast(uint16_t, value);
            constexpr unsigned exponent_mask = 0x7f80u;
            constexpr unsigned adjustment = unsigned(__builtin_ctz(unsigned(BranchWidth))) << 7;
            constexpr unsigned first_normal = adjustment + (1u << 7);
            const auto exponent = bits & exponent_mask;
            // Rounding commutes with power-of-two scaling when the BF16 result stays normal.
            if (exponent - first_normal < exponent_mask - first_normal)
                return __builtin_bit_cast(BF16, uint16_t(bits - adjustment));
            if ((bits & 0x7fffu) == 0)
                return value;
            return BF16(sums.template to_vector<float>().get(lane) * (1.0f / BranchWidth));
        };
        values.set(mean(0), 0);
        values.set(aie::reduce_max(first_max), 1);
        values.set(mean(1), 2);
        values.set(aie::reduce_max(second_max), 3);
    }

    static void summarize(const BF16 *source, BF16 *summary, int first_x = 0, int last_x = SourceWidth)
    {
        for (int x = first_x; x < last_x; ++x) {
            const auto *pixel = source + x * Channels;
            auto values = aie::zeros<BF16, AttnChannels>();
            if constexpr (PairSummaries)
                summarize_branch_pair(pixel, values);
#ifdef PP_TAIL_SUMMARY_CARRY
#pragma clang loop unroll(full)
#endif
            for (int g = PairSummaries ? 2 : 0; g < (EqualBranches ? BranchCount : 2); ++g) {
                const auto *branch = pixel + g * BranchWidth;
                const auto lo = load_branch_group(branch);
                aie::accum<accfloat, 32> sum(lo);
                auto maximum = lo;
                for (int c = 32; c < BranchWidth; c += 32) {
                    const auto hi = load_branch_group(branch + c);
                    sum = aie::add(sum, hi);
                    maximum = aie::max(maximum, hi);
                }
                values.set(BF16(aie::reduce_add(sum.to_vector<float>()) * (1.0f / BranchWidth)), 2 * g);
                values.set(aie::reduce_max(maximum), 2 * g + 1);
            }
            if constexpr (!EqualBranches) {
                const float a = float(pixel[Valid - 3]), b = float(pixel[Valid - 2]), c = float(pixel[Valid - 1]);
                values.set(BF16((a + b + c) * (1.0f / 3)), 4);
                values.set(BF16(a > b ? (a > c ? a : c) : (b > c ? b : c)), 5);
            }
            aie::store_v(summary + x * AttnChannels, values);
        }
    }

    __attribute__((always_inline)) static inline aie::vector<BF16, 64>
    attention_conv(const BF16 *upper, const BF16 *middle, const BF16 *lower,
                   const BF16 *weights, const aie::vector<BF16, 64>& bias)
    {
        const BF16 *lines[3] = {upper, middle, lower};
        if constexpr (PackedMatrices) {
            using Acc = aie::accum<accfloat, 64>;
            Acc acc(bias);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> panels(
                reinterpret_cast<const bfp16ebs8 *>(weights + AttnBiasLength));
            if constexpr (UseAlignedLoads && !EqualBranches) {
                const auto accumulate = [&](const aie::vector<BF16, 64> &samples) {
                    const auto input = ::to_v64bfp16ebs8(Acc(samples));
                    acc = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), acc, false, 0, 0);
                };
#pragma clang loop unroll(disable)
                for (const auto *line : lines) {
                    // Each window begins at a group of eight pixels in an aligned row.
                    const auto leading = aie::load_v<64>(line);
                    const auto next = aie::load_v<16>(line + 64).template grow<64>();
                    accumulate(leading);
                    accumulate(aie::shuffle_down_fill(leading, next, AttnChannels));
                    accumulate(aie::shuffle_down_fill(leading, next, 2 * AttnChannels));
                }
                return acc.to_vector<BF16>();
            }
            for (const auto *line : lines)
                for (int x = 0; x < 3; ++x) {
                    const auto samples = attention_samples(line + x * AttnChannels);
                    const auto input = ::to_v64bfp16ebs8(Acc(samples));
                    acc = ::mac_8x8_8x8T_conf(input, panels.pop().to_native(), acc, false, 0, 0);
                }
            return acc.to_vector<BF16>();
        }
        Mac acc(bias);
    #ifdef PP_SHIFTED_WINDOWS
        for (int y = 0; y < 3; ++y) {
            const auto leading = aie::load_v<64>(lines[y]);
            const auto next = aie::load_v<16>(lines[y] + 64).template grow<64>();
            acc.mac(leading, aie::load_v<64>(weights));
            acc.mac(aie::shuffle_down_fill(leading, next, 8), aie::load_v<64>(weights + 64));
            acc.mac(aie::shuffle_down_fill(leading, next, 16), aie::load_v<64>(weights + 128));
            weights += 192;
        }
    #else
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x) {
                acc.mac(attention_samples(lines[y] + x * AttnChannels),
                        aie::load_v<64>(weights));
                weights += 64;
            }
    #endif
        return acc.to_vector<BF16>();
    }

    __attribute__((always_inline)) static inline void apply(BF16 *source, const BF16 *weights,
                             BF16 *carry = nullptr, bool reuse = false, BF16 *remaining_rows = nullptr,
                             BF16 *vertical = nullptr, int patch = 0, bool reuse_vertical = false)
    {
        alignas(aie::vector_decl_align) BF16 summaries[3][AttnPitch * AttnChannels];
        alignas(aie::vector_decl_align) BF16 middle[3][AttnPitch * AttnChannels];
        constexpr int layer_words = PackedMatrices ? PackedLayerWords : AttnWeightLength + AttnBiasLength;
        constexpr int bias_offset = PackedMatrices ? 0 : AttnWeightLength;
        const auto bias1 = aie::load_v<AttnBiasLength>(weights + bias_offset);
        const auto *weights2 = weights + layer_words;
        const auto bias2 = aie::load_v<AttnBiasLength>(weights2 + bias_offset);
        constexpr int src_row = SourceWidth * Channels;
        const auto row = [&](int index) {
            return remaining_rows == nullptr ? source + index * src_row :
                   index < FirstRows ? source + index * src_row : remaining_rows + (index - FirstRows) * src_row;
        };
        int upper = 0, middle_row = 1, lower = 2;
        for (int y = 0; y < AttnRows; ++y) {
            const int former_upper = upper;
            upper = middle_row;
            middle_row = lower;
            lower = former_upper;
            auto *summary = summaries[lower];
            if (carry != nullptr) {
                constexpr int Halo = SourceWidth - WindowStep;
                // MLFF2 recomputes its first column to preserve the boundary result.
                constexpr int Guard = EqualBranches ? 0 : 1;
                auto *saved = carry + y * Halo * AttnChannels;

                const auto calculate = [&](int first, int last, int slot) {
                    if constexpr (VerticalStep == 0) {
                        summarize(row(y), summary, first, last);
                    } else {
                        constexpr int TailColumns = Guard + WindowStep;
                        constexpr int CacheWidth = SourceWidth + (StripePatches - 1) * TailColumns;
                        constexpr int CachedRows = AttnRows - VerticalStep;
                        const int patch_start = patch == 0 ? 0 : SourceWidth + (patch - 1) * TailColumns;
                        const int column = patch_start + slot;
                        if (reuse_vertical && y < CachedRows) {
                            const auto *prior = vertical + (y * CacheWidth + column) * AttnChannels;
                            for (int x = first; x < last; ++x)
                                aie::store_v(summary + x * AttnChannels,
                                             aie::load_v<AttnChannels>(prior + (x - first) * AttnChannels));
                        } else {
                            summarize(row(y), summary, first, last);
                        }
                        if (y >= VerticalStep) {
                            // The destination row has already been read in this patch.
                            auto *next = vertical + ((y - VerticalStep) * CacheWidth + column) * AttnChannels;
                            for (int x = first; x < last; ++x)
                                aie::store_v(next + (x - first) * AttnChannels,
                                             aie::load_v<AttnChannels>(summary + x * AttnChannels));
                        }
                    }
                };
                if (reuse) {
                    if constexpr (Guard)
                        calculate(0, Guard, 0);
                    for (int x = Guard; x < Halo; ++x)
                        aie::store_v(summary + x * AttnChannels, aie::load_v<8>(saved + x * AttnChannels));
                }
                calculate(reuse ? Halo : 0, SourceWidth, reuse ? Guard : 0);
                for (int x = 0; x < Halo; ++x)
                    aie::store_v(saved + x * AttnChannels, aie::load_v<8>(summary + (x + WindowStep) * AttnChannels));
            } else {
                summarize(row(y), summary);
            }
            for (int x = SummaryWidth; x < AttnPitch; ++x)
                aie::store_v(summary + x * AttnChannels, aie::zeros<BF16, AttnChannels>());
            if (y < 2)
                continue;
            auto *mid = middle[lower];
            const auto *validity = row(y - 1);
            for (int base = 0; base < MidWidth; base += 8) {
                const int offset = base * AttnChannels;
                const auto values = aie::max(attention_conv(
                                summaries[upper] + offset, summaries[middle_row] + offset,
                                summary + offset, weights, bias1), BF16(0));
                const bool complete = base + 8 <= MidWidth &&
                    inside(validity + (base + 1) * Channels) &&
                    inside(validity + (base + 8) * Channels);
                if (complete) {
                    aie::store_v(mid + offset, values);
                } else if constexpr (PackedMatrices) {
                    const auto valid_lanes = [&](int first) {
                        uint32_t lanes = 0;
#pragma clang loop unroll(disable)
                        for (int lane = 0; lane < 4; ++lane) {
                            const int x = base + first + lane;
                            const bool real = x < MidWidth && inside(validity + (x + 1) * Channels);
                            lanes |= uint32_t(real) << (lane * AttnChannels);
                        }
                        // Expand each valid pixel bit to its eight attention channels.
                        return lanes * 0xffu;
                    };
                    const auto mask = aie::mask<64>::from_uint32(valid_lanes(0), valid_lanes(4));
                    aie::store_v(mid + offset, aie::select(aie::zeros<BF16, 64>(), values, mask));
                } else {
    #ifdef PP_STATIC_ATTENTION
                    auto store = [&]<unsigned Lane>() {
                        const int x = base + Lane;
                        const bool valid = x < MidWidth && inside(validity + (x + 1) * Channels);
                        aie::store_v(mid + x * AttnChannels, valid ? values.template extract<AttnChannels>(Lane)
                                                                 : aie::zeros<BF16, AttnChannels>());
                    };
                    [&]<unsigned... Lane>(std::integer_sequence<unsigned, Lane...>) {
                        (store.template operator()<Lane>(), ...);
                    }(std::make_integer_sequence<unsigned, 8>());
    #else
                    for (int n = 0; n < 8; ++n) {
                        const int x = base + n;
                        const bool valid = x < MidWidth && inside(validity + (x + 1) * Channels);
                        aie::store_v(mid + x * AttnChannels, valid ? values.template extract<AttnChannels>(n)
                                                                 : aie::zeros<BF16, AttnChannels>());
                    }
    #endif
                }
            }
            for (int x = (MidWidth + 7) / 8 * 8; x < AttnPitch; ++x)
                aie::store_v(mid + x * AttnChannels, aie::zeros<BF16, AttnChannels>());
            if (y < 4)
                continue;
            auto *source_row = row(y - 2) + 2 * Channels;
            for (int base = 0; base < PayloadWidth; base += 8) {
                const int offset = base * AttnChannels;
                const auto values = attention_conv(middle[upper] + offset,
                        middle[middle_row] + offset, mid + offset, weights2, bias2);
                const auto packed = aie::filter_even(values, 4);
                for (int half = 0; half < 2; ++half) {
                    const int first = base + half * 4;
                    if constexpr (PayloadWidth % 8 > 0 && PayloadWidth % 8 <= 4) {
                        if (first >= PayloadWidth)
                            break;
                    }
                    const auto scales = sigmoid_lut_bf16(packed.template extract<16>(half));
    #ifdef PP_STATIC_ATTENTION
                    auto gate = [&]<unsigned Lane>() {
                        const int x = first + Lane;
                        if (x < PayloadWidth)
                            gate_pixel(source_row + x * Channels, scales.get(Lane * 4),
                                       scales.get(Lane * 4 + 1), scales.get(Lane * 4 + 2));
                    };
                    [&]<unsigned... Lane>(std::integer_sequence<unsigned, Lane...>) {
                        (gate.template operator()<Lane>(), ...);
                    }(std::make_integer_sequence<unsigned, 4>());
    #else
                    for (int n = 0; n < 4; ++n) {
                        const int x = first + n;
                        if (x < PayloadWidth)
                            gate_pixel(source_row + x * Channels, scales.get(n * 4),
                                       scales.get(n * 4 + 1), scales.get(n * 4 + 2));
                    }
    #endif
                }
            }
        }
    }
};
}
