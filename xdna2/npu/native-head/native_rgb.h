#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace ppmatting {

class NativeRgb {
public:
    static constexpr std::size_t width = 448;
    static constexpr std::size_t height = 256;
    static constexpr std::size_t pixels = width * height;

    explicit NativeRgb(const std::string &image, unsigned device_index = 0);
    ~NativeRgb();
    NativeRgb(const NativeRgb &) = delete;
    NativeRgb &operator=(const NativeRgb &) = delete;

    // One instance serves one inference thread. The mask remains mapped until the next dispatch.
    void prepare(std::span<const float> normalized_rgb_chw);
    [[nodiscard]] std::span<const std::uint16_t> dispatch();
    [[nodiscard]] static float alpha(std::uint16_t bits) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
