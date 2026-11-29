#include "native_rgb.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using ppmatting::NativeRgb;

static double milliseconds(std::chrono::steady_clock::time_point from)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
}

static double percentile(std::vector<double> data, double p)
{
    std::sort(data.begin(), data.end());
    double position = (data.size() - 1) * p;
    auto lo = static_cast<std::size_t>(position);
    return data[lo] + (position - lo) * (data[std::min(lo + 1, data.size() - 1)] - data[lo]);
}

int main(int argc, char *argv[])
try {
    if (argc != 5 && argc != 6)
        throw std::invalid_argument("Usage: run_native_rgb MODEL.elf RGB.f32 ALPHA.f32 REPEATS [PREPARE_PASSES]");
    const int repeats = std::stoi(argv[4]);
    const int prepare_passes = argc == 6 ? std::stoi(argv[5]) : 0;
    if (repeats <= 0)
        throw std::invalid_argument("REPEATS must be positive");
    if (prepare_passes < 0)
        throw std::invalid_argument("PREPARE_PASSES must be non-negative");
    NativeRgb model(argv[1]);
    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3], std::ios::binary);
    if (!in || !out)
        throw std::runtime_error("Could not open the RGB or mask file");
    std::vector<float> rgb(NativeRgb::pixels * 3);
    std::vector<float> alpha(NativeRgb::pixels);
    std::vector<double> varied, warm, prepare, dispatch, prepare_warm;
    while (in.read(reinterpret_cast<char *>(rgb.data()), rgb.size() * sizeof(float))) {
        const auto start = std::chrono::steady_clock::now();
        model.prepare(rgb);
        const auto submitted = std::chrono::steady_clock::now();
        const auto mask = model.dispatch();
        const auto finished = std::chrono::steady_clock::now();
        std::transform(mask.begin(), mask.end(), alpha.begin(), NativeRgb::alpha);
        varied.push_back(milliseconds(start));
        prepare.push_back(std::chrono::duration<double, std::milli>(submitted - start).count());
        dispatch.push_back(std::chrono::duration<double, std::milli>(finished - submitted).count());
        out.write(reinterpret_cast<const char *>(alpha.data()), alpha.size() * sizeof(float));
        if (!out)
            throw std::runtime_error("Could not write the mask");
    }
    if (!in.eof() || in.gcount() != 0 || varied.empty())
        throw std::runtime_error("The RGB file contains an incomplete frame");
    for (int i = 0; i < 5; ++i)
        (void)model.dispatch();
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        (void)model.dispatch();
        warm.push_back(milliseconds(start));
    }
    for (int i = 0; i < prepare_passes; ++i) {
        const auto start = std::chrono::steady_clock::now();
        model.prepare(rgb);
        prepare_warm.push_back(milliseconds(start));
    }
    std::cout << "{\"frames\":" << varied.size() << ",\"repeat_p50_ms\":" << percentile(warm, 0.5)
              << ",\"repeat_p95_ms\":" << percentile(warm, 0.95) << ",\"frame_p95_ms\":" << percentile(varied, 0.95)
              << ",\"prepare_p50_ms\":" << percentile(prepare, 0.5)
              << ",\"prepare_p95_ms\":" << percentile(prepare, 0.95)
              << ",\"dispatch_p95_ms\":" << percentile(dispatch, 0.95)
              << ",\"prepare_warm\":";
    if (prepare_warm.empty())
        std::cout << "null";
    else
        std::cout << "{\"p50_ms\":" << percentile(prepare_warm, 0.5)
                  << ",\"p95_ms\":" << percentile(prepare_warm, 0.95) << "}";
    std::cout << "}\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
