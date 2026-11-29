#include "native_rgb.h"
#include "native_rgb_layout.h"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <stdexcept>

namespace ppmatting {
namespace {
std::uint16_t bfloat(float value) noexcept
{
    const auto n = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((n + 0x7fffu + ((n >> 16) & 1u)) >> 16);
}
}

struct NativeRgb::Impl {
    xrt::device device;
    xrt::elf image;
    xrt::hw_context context;
    xrt::kernel kernel;
    xrt::run run;
    std::array<xrt::bo, model_layout::Words.size()> buffers;
    std::array<std::uint16_t *, model_layout::Words.size()> map;
    bool ready = false;
    bool failed = false;

    Impl(const std::string &name, unsigned index)
        : device(index), image(name), context(device, image),
          kernel(xrt::ext::kernel(context, "program_configuration:compose_sequence")), run(kernel)
    {
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            buffers[i] = xrt::bo(device, model_layout::Words[i] * sizeof(std::uint16_t), xrt::bo::flags::host_only, 0);
            map[i] = buffers[i].map<std::uint16_t *>();
            std::fill_n(map[i], model_layout::Words[i], std::uint16_t{0});
            run.set_arg(static_cast<int>(i), buffers[i]);
        }
        constexpr std::uint16_t one = 0x3f80;
        for (const auto &marker : model_layout::Markers)
            for (std::size_t y = 0; y < marker.rows; ++y)
                for (std::size_t x = 0; x < marker.columns; ++x)
                    map[marker.buffer][marker.offset + y * marker.row_stride + x * marker.pixel_stride] = one;
        for (std::size_t y = 0; y < height; ++y) {
            auto *row = rgb_row(y);
            for (std::size_t x = 0; x < width; ++x)
                row[x * model_layout::RgbPixelStride + 3] = one;
        }
        for (auto &bo : buffers)
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    std::uint16_t *rgb_row(std::size_t y) noexcept
    {
        using namespace model_layout;
        return map[Shared] + RgbOffset + (y + RgbPadding) * RgbRowStride + RgbPadding * RgbPixelStride;
    }
};

NativeRgb::NativeRgb(const std::string &image, unsigned device_index)
    : impl_(std::make_unique<Impl>(image, device_index))
{
    static_assert(width == model_layout::Width && height == model_layout::Height);
}
NativeRgb::~NativeRgb() = default;

void NativeRgb::prepare(std::span<const float> rgb)
{
    if (rgb.size() != pixels * 3)
        throw std::invalid_argument("PP-MattingV2 requires 448x256 planar RGB");
    if (impl_->failed)
        throw std::runtime_error("The XRT session must be recreated after a failed dispatch");
    for (std::size_t y = 0; y < height; ++y) {
        const float *r = rgb.data() + y * width;
        const float *g = r + pixels;
        const float *b = g + pixels;
        auto *out = impl_->rgb_row(y);
        for (std::size_t x = 0; x < width; ++x) {
            out[4 * x] = bfloat(r[x]);
            out[4 * x + 1] = bfloat(g[x]);
            out[4 * x + 2] = bfloat(b[x]);
        }
    }
    auto &shared = impl_->buffers[model_layout::Shared];
    shared.sync(XCL_BO_SYNC_BO_TO_DEVICE, model_layout::RgbWords * 2, model_layout::RgbOffset * 2);
    impl_->ready = true;
}

std::span<const std::uint16_t> NativeRgb::dispatch()
{
    if (!impl_->ready || impl_->failed)
        throw std::runtime_error("No prepared frame for the XRT session");
    try {
        impl_->run.start();
        if (impl_->run.wait(std::chrono::milliseconds(2500)) != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("The PP-MattingV2 XRT command failed to finish");
        impl_->buffers[model_layout::Output].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        return {impl_->map[model_layout::Output], pixels};
    } catch (...) {
        impl_->failed = true;
        throw;
    }
}

float NativeRgb::alpha(std::uint16_t bits) noexcept
{
    return std::bit_cast<float>(std::uint32_t(bits) << 16);
}
}
