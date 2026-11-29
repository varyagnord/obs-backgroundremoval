#pragma once
#include <array>
#include <cstddef>
namespace model_layout {
inline constexpr std::array<size_t,11> Words = {5095680, 163840, 152320, 296960, 293216, 563840, 697376, 607744, 1123360, 862848, 114688};
inline constexpr size_t Width = 448, Height = 256, Shared = 9, Output = 10;
inline constexpr size_t RgbOffset = 321408, RgbWords = 541440, RgbPadding = 13;
inline constexpr size_t RgbPixelStride = 4, RgbRowStride = 1920;
struct Marker { size_t buffer, offset, rows, columns, row_stride, pixel_stride; };
inline constexpr Marker Markers[] = {
    {2, 34784, 8, 14, 10880, 544},
    {4, 41544, 16, 28, 13328, 392},
    {6, 56232, 32, 56, 18352, 296},
    {8, 48683, 64, 112, 16048, 136},
    {9, 18032, 64, 112, 4464, 36},
};
}
