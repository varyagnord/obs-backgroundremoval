#pragma once

#include <cstddef>
#include <cstdint>

namespace host_pixels {
void rgb_scalar(const uint8_t *rgba, float *rgb, std::size_t pixels);
void alpha_scalar(const float *mask, uint8_t *result, std::size_t pixels);
bool same_rgb_scalar(const uint8_t *left, const uint8_t *right, std::size_t pixels);

struct Converters {
    decltype(&rgb_scalar) rgb;
    decltype(&alpha_scalar) alpha;
    decltype(&same_rgb_scalar) same_rgb;
    // rgb contains the normalized planes for previous. Return true when the RGB input changed.
    bool (*update_rgb)(const uint8_t *rgba, const uint8_t *previous, float *rgb, std::size_t pixels);
};

const Converters &converters();
}
