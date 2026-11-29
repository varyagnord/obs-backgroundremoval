#pragma once

#include "native_rgb_layout.h"

#include <cstdint>

namespace shared_input_layout {
inline constexpr std::size_t Slots = 3;
inline constexpr std::size_t PairSlots = 6;
inline constexpr std::size_t LegacyComparisonBytes = model_layout::Width * (model_layout::Height / 16) * 4;
inline constexpr std::uint8_t CompactComparisonTag = 0x80;
inline constexpr std::size_t RowsPerComparison = 64;
inline constexpr std::size_t ComparisonCount = model_layout::Width * (model_layout::Height / RowsPerComparison);
inline constexpr std::size_t ComparisonBytes = ComparisonCount * 4;
static_assert(model_layout::Height % RowsPerComparison == 0);
}
