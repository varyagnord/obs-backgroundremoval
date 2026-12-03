#pragma once

#include <cstdint>

namespace matte_output {

constexpr int tail_height = 256, tail_width = 448, tail_channels = 8;
#ifdef PP_TAIL_TILE_WIDTH
constexpr int tail_tile_width = PP_TAIL_TILE_WIDTH;
#else
constexpr int tail_tile_width = 64;
#endif
#ifdef PP_TAIL_TILE_HEIGHT
constexpr int tail_tile_height = PP_TAIL_TILE_HEIGHT;
#else
constexpr int tail_tile_height = 16;
#endif
static_assert(tail_tile_height > 0 && tail_height % tail_tile_height == 0);
static_assert(tail_tile_width > 0 && tail_tile_width % 8 == 0 && tail_width % tail_tile_width == 0);
constexpr int tail_tile_columns = tail_width / tail_tile_width;
constexpr int tail_tile_count = tail_height / tail_tile_height * tail_tile_columns;

enum class TailKernel {
    Direct, PlanarSparse, PlanarDense, DirectRelu, PlanarSparseRelu, PlanarDenseRelu, PackedSparse, PackedSparseRelu,
    PlanarCodes, PackedCodes, PlanarMask, PackedMask
};

struct TailQuantizer {
    int zero_point = 0;
    float scale = 1.0f;
};

bool tail_supported();
void tail_tile(const float *features, const float *weights, const float *bias, const float *projection,
               float *logits, int tile, TailKernel kernel);
void tail_codes_tile(const uint8_t *features, const float *weights, const float *bias, const float *projection,
                     float *logits, int tile, TailKernel kernel, TailQuantizer quantizer);
void tail_codes_bytes_tile(const uint8_t *features, const float *weights, const float *bias, const float *projection,
                           uint8_t *mask, int tile, TailKernel kernel, TailQuantizer quantizer);

} // namespace matte_output
