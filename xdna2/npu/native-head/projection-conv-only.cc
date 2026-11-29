#include <aie_api/aie.hpp>

namespace {
using BF16 = bfloat16;
using Mac = aie::mmul<8, 8, 8, BF16, BF16, accauto>;
constexpr int Channels = 72;
constexpr int SourceWidth = 26;
constexpr int Width = 21;
constexpr int Rows = 4;
constexpr int Out = 16;
constexpr int WeightElements = 9 * Channels * 8;
constexpr int Valid = 67;

inline aie::vector<BF16, 64> samples(const BF16 *p)
{
    return aie::concat(
        aie::load_v<8>(p), aie::load_v<8>(p + Channels),
        aie::load_v<8>(p + 2 * Channels), aie::load_v<8>(p + 3 * Channels),
        aie::load_v<8>(p + 4 * Channels), aie::load_v<8>(p + 5 * Channels),
        aie::load_v<8>(p + 6 * Channels), aie::load_v<8>(p + 7 * Channels));
}

inline bool valid(const BF16 *source, int y, int x)
{
    return float(source[((y + 1) * SourceWidth + x + 1) * Channels + Valid]) > 0;
}

inline void project_line(const BF16 *__restrict row, BF16 *__restrict out,
                         const BF16 *__restrict left, const BF16 *__restrict right,
                         const aie::vector<BF16, 64>& bias_left,
                         const aie::vector<BF16, 64>& bias_right)
{
    for (int x = 0; x < Width; x += 8) {
        Mac a(bias_left);
        Mac b(bias_right);
        const auto *w0 = left;
        const auto *w1 = right;
        for (int dy = 0; dy < 3; ++dy) {
            for (int dx = 0; dx < 3; ++dx) {
                for (int k = 0; k < Channels; k += 8) {
                    const auto data = samples(row + (dy * SourceWidth + x + dx) * Channels + k);
                    a.mac(data, aie::load_v<64>(w0));
                    b.mac(data, aie::load_v<64>(w1));
                    w0 += 64;
                    w1 += 64;
                }
            }
        }
        const auto c = aie::max(a.to_vector<BF16>(), BF16(0));
        const auto d = aie::max(b.to_vector<BF16>(), BF16(0));
        for (int pixel = 0; pixel < 8 && x + pixel < Width; ++pixel) {
            aie::store_v(out + (x + pixel) * Out, c.template extract<8>(pixel));
            aie::store_v(out + (x + pixel) * Out + 8, d.template extract<8>(pixel));
        }
    }
}
}

extern "C" void ppmatting_project(const BF16 *__restrict source, BF16 *__restrict output,
                                 const BF16 *__restrict left, const BF16 *__restrict right)
{
    aie::set_rounding(aie::rounding_mode::conv_even);
    const auto bias_left = aie::load_v<64>(left + WeightElements);
    const auto bias_right = aie::load_v<64>(right + WeightElements);
    for (int y = 0; y < Rows; ++y) {
        int sy = y;
        if (!valid(source, y, Width / 2)) {
            while (sy < Rows && !valid(source, sy, Width / 2))
                ++sy;
            if (sy == Rows) {
                sy = y - 1;
                while (sy > 0 && !valid(source, sy, Width / 2))
                    --sy;
            }
        }
        auto *row = output + y * Width * Out;
        project_line(source + sy * SourceWidth * Channels, row,
                     left, right, bias_left, bias_right);

        // Resize uses edge extension. The convolution itself still sees zero padding.
        if (!valid(source, sy, 0)) {
            int x = 0;
            while (!valid(source, sy, x))
                ++x;
            const auto border = aie::load_v<16>(row + x * Out);
            for (int i = 0; i < x; ++i)
                aie::store_v(row + i * Out, border);
        }
        if (!valid(source, sy, Width - 1)) {
            int x = Width - 1;
            while (!valid(source, sy, x))
                --x;
            const auto border = aie::load_v<16>(row + x * Out);
            for (int i = x + 1; i < Width; ++i)
                aie::store_v(row + i * Out, border);
        }
    }
}
