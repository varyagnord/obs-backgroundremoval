#include "shared-blob.hpp"
#include "spatial-op.hpp"
#ifdef PP_HEAD_RESIZE
#include "head-resize/resize-join.hpp"
#endif
#ifdef PP_REDUCE_CONCAT
#include "cpu-properties/reduce-concat-op.hpp"
#endif
#ifdef PP_MLFF_GATE_JOIN
#include "cpu-properties/gate-join.hpp"
#endif
#ifdef PP_MLFF_RESIZE_DEPTHWISE
#include "cpu-properties/resize-depthwise-op.hpp"
#endif
#ifdef PP_TAIL_CONV
#include "output-fusion/tail-conv-op.hpp"
#endif
#include "activation-sparsity/pointwise-op.hpp"
#ifdef PP_SPARSE_COMPACT
#include "cache-loader.hpp"
#endif
#include "cpu-runtime.hpp"
#include "cpu-affinity.hpp"
#include "cpu-pacing.hpp"

#include <openvino/openvino.hpp>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>

extern "C" void sigmoid_r8(const float *input, uint8_t *output, std::size_t count, bool skip);

namespace {
#ifdef PP_RESERVE_PROFILE
void trace_reserve(const char *event, int threads, bool r8 = false)
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    std::fprintf(stderr, "[reserve-probe] %s %d %d %lld\n", event, threads, r8,
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()));
}
#endif
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

bool ensure_cache_directory(const fs::path &path)
{
    if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST)
        return false;
    struct stat status{};
    return ::lstat(path.c_str(), &status) == 0 && S_ISDIR(status.st_mode) &&
           status.st_uid == ::geteuid() && !(status.st_mode & (S_IWGRP | S_IWOTH));
}

fs::path cache_directory(int threads, int streams, bool external_weights)
{
    const char *xdg = std::getenv("XDG_CACHE_HOME");
    const char *home = std::getenv("HOME");
    fs::path path;
    if (xdg && fs::path(xdg).is_absolute())
        path = xdg;
    else if (home && fs::path(home).is_absolute())
        path = fs::path(home) / ".cache";
    else
        return {};

    // A cached graph is executable model data. Use a user-owned cache tree.
    if (!ensure_cache_directory(path))
        return {};
    for (const std::string &name : {std::string("obs-ppmatting-xdna"), std::string("openvino"),
                                    "s" + std::to_string(streams) + "-t" + std::to_string(threads) +
                                        (external_weights ? "-ir" : "")}) {
        path /= name;
        if (!ensure_cache_directory(path))
            return {};
    }
    return path;
}

ov::CompiledModel compile_cpu(const std::string &path, int threads, int streams, int cache_threads, bool allow_r8, sparse_cache::SharedBlob &blob)
{
    static ov::Core core;
    const auto performance = streams == 1 ? ov::hint::PerformanceMode::LATENCY : ov::hint::PerformanceMode::THROUGHPUT;
    ov::AnyMap properties{
        ov::hint::performance_mode(performance), ov::hint::inference_precision(ov::element::f32),
        ov::streams::num(streams), ov::inference_num_threads(threads), ov::hint::enable_hyper_threading(false)
    };
    if (CpuAffinity::current_uses_intel_p_cores()) {
        properties.emplace(ov::hint::scheduling_core_type(ov::hint::SchedulingCoreType::PCORE_ONLY));
        // The worker is already confined to P-cores. Let Linux move a single
        // stream within that set when an application occupies its preferred cores.
        if (streams == 1)
            properties.emplace(ov::hint::enable_cpu_pinning(false));
    }
#ifdef PP_RESERVE_PROFILE
    std::error_code canonical_error;
    auto model_path = fs::canonical(path, canonical_error);
    if (canonical_error) model_path = path;
#else
    const fs::path model_path(path);
#endif
    const auto weights = fs::path(model_path).replace_extension(".bin");
    std::error_code file_error;
    const bool external_weights = model_path.extension() == ".xml" && fs::is_regular_file(weights, file_error);
    if (allow_r8 && external_weights && model_path.filename() == "ppmatting-int8.xml" &&
        (threads == 3 || threads == 5) && streams == 1 && CpuAffinity::current_uses_intel_p_cores() &&
        __builtin_cpu_is("raptorlake") && __builtin_cpu_supports("avxvnni") &&
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        try {
            static std::once_flag extension;
            std::call_once(extension, [&] {
                core.add_extension(std::make_shared<ov::OpExtension<sparse_spatial::Spatial>>());
                core.add_extension(std::make_shared<ov::OpExtension<sparse_pointwise::Pointwise>>());
                core.add_extension(std::make_shared<ov::OpExtension<sparse_pointwise::Pool>>());
#ifdef PP_HEAD_RESIZE
                core.add_extension(std::make_shared<ov::OpExtension<head_resize::ResizeJoin>>());
#endif
#ifdef PP_REDUCE_CONCAT
                core.add_extension(std::make_shared<ov::OpExtension<PPMattingReduceConcat>>());
#endif
#ifdef PP_MLFF_GATE_JOIN
                core.add_extension(std::make_shared<ov::OpExtension<mlff_gate::GateJoin>>());
#endif
#ifdef PP_MLFF_RESIZE_DEPTHWISE
                core.add_extension(std::make_shared<ov::OpExtension<mlff_resize_depthwise::ResizeDepthwise>>());
#endif
#ifdef PP_TAIL_CONV
                core.add_extension(std::make_shared<ov::OpExtension<matte_output::TailConvolution>>());
#endif
            });
#ifdef PP_SPARSE_COMPACT
            auto compiled = blob.import(core, model_path, weights, properties);
#else
            const auto sparse = model_path.parent_path() / "ppmatting-int8.sparse.xml";
            auto compiled = core.compile_model(sparse, "CPU", properties);
#endif
            if (compiled.get_property(ov::inference_num_threads) != threads ||
                compiled.get_property(ov::num_streams) != streams)
                throw std::runtime_error("Sparse model did not honor the requested CPU schedule");
            std::fprintf(stderr, "[ppmatting-sparse] compiled sparse CPU model\n");
            return compiled;
        } catch (const std::exception &error) {
            std::fprintf(stderr, "[ppmatting-sparse] using ordinary CPU model (%s)\n", error.what());
        }
    }
    const auto dir = cache_directory(cache_threads, streams, external_weights);
    if (!dir.empty()) {
        auto cached_properties = properties;
        cached_properties.emplace(ov::cache_dir(dir.string()));
        if (external_weights) {
            cached_properties.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
            cached_properties.emplace(ov::enable_weightless(true));
            cached_properties.emplace(ov::weights_path(weights.string()));
        }
        try {
            auto compiled = core.compile_model(model_path.string(), "CPU", cached_properties);
            // The one-stream CPU blob is reusable with different executor sizes.
            if (compiled.get_property(ov::inference_num_threads) != threads ||
                compiled.get_property(ov::num_streams) != streams)
                throw std::runtime_error("Cached OpenVINO model did not honor the requested CPU schedule");
#ifdef PP_RESERVE_PROFILE
            trace_reserve(compiled.get_property(ov::loaded_from_cache) ? "cache_hit" : "cache_miss", threads);
#endif
            return compiled;
        } catch (const std::exception &) {
            // A stale or unavailable cache must not prevent ordinary compilation.
        }
    }
    return core.compile_model(model_path.string(), "CPU", properties);
}

bool supported_alpha(ov::element::Type type, bool allow_r8)
{
    return type == ov::element::f32 || (allow_r8 && type == ov::element::u8);
}

class CpuNetworks {
public:
    using Source = std::list<Clock::time_point>::iterator;

    struct Plan {
        const int threads;
        const int streams;
        std::unique_ptr<ov::CompiledModel> model;
        bool failed = false;
    };

    CpuNetworks(const std::string &path, int single_threads, int parallel_threads, bool start_paced, bool allow_r8)
        : fast{single_threads, 1, {}}, camera{3, 1, {}}, reserve{4, 1, {}}, parallel{parallel_threads, 2, {}},
          primary(start_paced && single_threads == 5 ? camera : fast), path(path), allow_r8(allow_r8)
    {
        primary.model = std::make_unique<ov::CompiledModel>(compile_cpu(path, primary.threads, 1, fast.threads, allow_r8, blob));
    }

    Source attach()
    {
        std::lock_guard lock(mutex);
        return sources.emplace(sources.end(), Clock::time_point{});
    }

    void detach(Source source)
    {
        std::lock_guard lock(mutex);
        sources.erase(source);
        if (sources.size() < 2)
            parallel_until = {};
    }

    Plan &select(Source source, CpuPacing::Plan paced_plan, bool paced)
    {
        if (!parallel.threads && fast.threads != 5)
            return fast;
        std::lock_guard lock(mutex);
        const auto now = Clock::now();
        sources.splice(sources.begin(), sources, source);
        *source = now;
        const auto other = std::next(source);
        if (other != sources.end() && *other != Clock::time_point{} &&
            now - *other <= std::chrono::milliseconds(200))
            parallel_until = now + std::chrono::milliseconds(600);
        if (now < parallel_until)
            return parallel.threads ? prepared(parallel, parallel_compiler) : prepared(fast, alternate_compiler);
        if (fast.threads == 5) {
            if (paced_plan == CpuPacing::Plan::Camera && !camera.failed)
                return prepared(camera, alternate_compiler);
            if (paced_plan == CpuPacing::Plan::Reserve && !reserve.failed) {
                auto &selected = prepared(reserve, reserve_compiler);
                if (!reserve.failed)
                    return selected;
            }
        }
        auto &selected = prepared(fast, alternate_compiler);
        // Continue with the ready reserve while a paced source's fast plan is loading.
        if (paced && &selected != &fast && reserve.model && !reserve.failed)
            return reserve;
        return selected;
    }

    void disable(Plan &plan)
    {
        std::lock_guard lock(mutex);
        plan.failed = true;
        // An existing request may still be using this model.
    }

    Plan fast, camera, reserve, parallel;
    Plan &primary;

private:
    // Called with mutex held. Inference on the existing plan continues during compilation.
    Plan &prepared(Plan &plan, std::jthread &compiler)
    {
        if (plan.failed) return primary;
        if (plan.model) return plan;
        if (!compiler.joinable()) {
            try {
                compiler = std::jthread([this, &plan] {
                    try {
                        const int cache_threads = plan.streams == 1 ? fast.threads : plan.threads;
#ifdef PP_RESERVE_PROFILE
                        trace_reserve("compile_begin", plan.threads);
#endif
                        auto compiled = std::make_unique<ov::CompiledModel>(
                            compile_cpu(path, plan.threads, plan.streams, cache_threads, allow_r8, blob));
#ifdef PP_RESERVE_PROFILE
                        trace_reserve("compile_end", plan.threads);
#endif
                        const auto in = compiled->input(), out = compiled->output();
                        if (in.get_element_type() != primary.model->input().get_element_type() ||
                            !supported_alpha(out.get_element_type(), allow_r8) ||
                            in.get_shape() != primary.model->input().get_shape() ||
                            out.get_shape() != primary.model->output().get_shape())
                            throw std::runtime_error("PP-MattingV2 tensor format changed");
                        std::lock_guard lock(mutex);
                        plan.model = std::move(compiled);
                    } catch (...) {
                        disable(plan);
                    }
                });
            } catch (const std::exception &) {
                plan.failed = true;
            }
        }
        return primary;
    }

    const std::string path;
    const bool allow_r8;
    sparse_cache::SharedBlob blob;
    std::mutex mutex;
    std::list<Clock::time_point> sources;
    Clock::time_point parallel_until{};
    // Joined before destruction of plans or mutex.
    std::jthread parallel_compiler, alternate_compiler, reserve_compiler;
};

std::shared_ptr<CpuNetworks> open_networks(const char *model, int single_threads, int parallel_threads,
                                          bool start_paced, bool allow_r8)
{
    using Key = std::tuple<std::string, int, int, std::string, bool>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<CpuNetworks>> cache;
    cpu_set_t allowed{};
    if (::sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
        return std::make_shared<CpuNetworks>(model, single_threads, parallel_threads, start_paced, allow_r8);
    // Executor threads inherit the opener's CPU affinity. Only share a pool across compatible workers.
    std::string affinity(reinterpret_cast<const char *>(&allowed), sizeof(allowed));
    std::lock_guard lock(mutex);
    std::erase_if(cache, [](const auto &entry) { return entry.second.expired(); });
    auto &entry = cache[{model, single_threads, parallel_threads, std::move(affinity), allow_r8}];
    if (auto existing = entry.lock())
        return existing;
    auto networks = std::make_shared<CpuNetworks>(model, single_threads, parallel_threads, start_paced, allow_r8);
    entry = networks;
    return networks;
}

class CpuModel {
public:
    CpuModel(const char *model, int single_threads, int parallel_threads, bool start_paced, std::size_t width, std::size_t height,
             bool allow_r8)
        : networks(open_networks(model, single_threads, parallel_threads, start_paced, allow_r8)),
          rgb_shape{1, 3, height, width}, alpha_shape{1, 1, height, width}
    {
        const auto input = networks->primary.model->input();
        const auto output = networks->primary.model->output();
        if (input.get_element_type() != ov::element::f32 || input.get_shape() != rgb_shape ||
            !supported_alpha(output.get_element_type(), allow_r8) || output.get_shape() != alpha_shape)
            throw std::runtime_error("Unexpected PP-MattingV2 tensor format");
        source = networks->attach();
    }

    ~CpuModel() { networks->detach(source); }

    int run(float *rgb, float *alpha, uint8_t *r8, bool paced_camera, bool &written_r8)
    {
        const auto now = Clock::now();
        auto &plan = networks->select(source, pacing.select(paced_camera, now), paced_camera);
#ifdef PP_RESERVE_PROFILE
        trace_reserve("request_begin", plan.threads);
        if (first_request == Clock::time_point{}) first_request = now;
        const auto elapsed = now - first_request;
        const char *test_pressure = std::getenv("PP_TEST_RESERVE_PRESSURE");
        if (test_pressure && elapsed >= std::chrono::seconds(3) &&
            elapsed < std::chrono::seconds(test_pressure[0] == 'l' ? 8 : 4)) {
            if (&plan == &networks->camera) std::this_thread::sleep_for(std::chrono::milliseconds(12));
            if (&plan == &networks->reserve) std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        trace_reserve("infer_begin", plan.threads);
#endif
        try {
            written_r8 = bind(*plan.model, rgb, alpha, r8);
            if (plan.streams > 1) {
                request.start_async();
                request.wait();
            } else {
                request.infer();
            }
            written_r8 = finish_alpha(alpha, r8, written_r8);
#ifdef PP_RESERVE_PROFILE
            trace_reserve("infer_end", plan.threads, written_r8);
#endif
        } catch (const std::exception &) {
            if (&plan == &networks->primary) throw;
            request = {};
            compiled = nullptr;
            networks->disable(plan);
            written_r8 = bind(*networks->primary.model, rgb, alpha, r8);
            request.infer();
            written_r8 = finish_alpha(alpha, r8, written_r8);
#ifdef PP_RESERVE_PROFILE
            trace_reserve("infer_end", plan.threads, written_r8);
#endif
            pacing.reset();
            last_streams.store(1, std::memory_order_relaxed);
            return networks->primary.threads;
        }
        const auto used = &plan == &networks->camera ? CpuPacing::Plan::Camera :
                          &plan == &networks->reserve ? CpuPacing::Plan::Reserve : CpuPacing::Plan::Fast;
        pacing.observe(used, paced_camera, now, Clock::now());
        last_streams.store(plan.streams, std::memory_order_relaxed);
        return plan.threads;
    }

    std::atomic_int last_streams{0};

private:
    bool finish_alpha(const float *alpha, uint8_t *r8, bool produced_bytes) const
    {
        if (!output_logits) return produced_bytes;
        sigmoid_r8(alpha, r8, alpha_shape[2] * alpha_shape[3], true);
        return true;
    }

    bool bind(ov::CompiledModel &selected, float *rgb, float *alpha, uint8_t *r8)
    {
        if (compiled != &selected) {
            request = selected.create_infer_request();
            compiled = &selected;
            bound_rgb = nullptr;
            bound_alpha = nullptr;
            alpha_type = selected.output().get_element_type();
            output_logits = selected.output().get_names().contains("ppmatting_logits");
            if (output_logits && (alpha_type != ov::element::f32 || alpha_shape[2] * alpha_shape[3] % 32))
                throw std::runtime_error("Unsupported PP-MattingV2 logits tensor");
        }
        if (rgb != bound_rgb) {
            request.set_input_tensor(ov::Tensor(ov::element::f32, rgb_shape, rgb));
            bound_rgb = rgb;
        }
        const bool byte = alpha_type == ov::element::u8;
        void *output = byte ? static_cast<void *>(r8) : static_cast<void *>(alpha);
        if (!output || (output_logits && !r8)) throw std::invalid_argument("Missing OpenVINO output buffer");
        if (output != bound_alpha) {
            request.set_output_tensor(ov::Tensor(alpha_type, alpha_shape, output));
            bound_alpha = output;
        }
        return byte;
    }

    const std::shared_ptr<CpuNetworks> networks;
    const ov::Shape rgb_shape, alpha_shape;
    CpuNetworks::Source source;
    CpuPacing pacing;
#ifdef PP_RESERVE_PROFILE
    Clock::time_point first_request{};
#endif
    ov::InferRequest request;
    const ov::CompiledModel *compiled = nullptr;
    const float *bound_rgb = nullptr;
    const void *bound_alpha = nullptr;
    ov::element::Type alpha_type;
    bool output_logits = false;
};

void report_error(char *buffer, std::size_t size, const char *message) noexcept
{
    if (buffer && size)
        std::snprintf(buffer, size, "%s", message);
}
}

static void *open_cpu(const char *model, int single_threads, int parallel_threads, bool start_paced,
                            std::size_t width, std::size_t height, bool allow_r8, char *error, std::size_t error_size) noexcept
{
    try {
        if (!model || !*model || single_threads < 1 || parallel_threads < 0 || !width || !height)
            throw std::invalid_argument("Invalid OpenVINO model parameters");
        if (__builtin_cpu_supports("avx2") && !ppmatting_openvino_cpu_supported())
            throw std::runtime_error("The OpenVINO AVX2 kernels require FMA");
        return new CpuModel(model, single_threads, parallel_threads, start_paced, width, height, allow_r8);
    } catch (const std::exception &exception) {
        report_error(error, error_size, exception.what());
    } catch (...) {
        report_error(error, error_size, "Unknown OpenVINO initialization error");
    }
    return nullptr;
}

extern "C" __attribute__((visibility("default")))
void *ppmatting_cpu_open_v3(const char *model, int single_threads, int parallel_threads, bool start_paced,
                            std::size_t width, std::size_t height, char *error, std::size_t error_size) noexcept
{
    return open_cpu(model, single_threads, parallel_threads, start_paced, width, height, false, error, error_size);
}

extern "C" __attribute__((visibility("default")))
void *ppmatting_cpu_open_v4(const char *model, int single_threads, int parallel_threads, bool start_paced,
                            std::size_t width, std::size_t height, char *error, std::size_t error_size) noexcept
{
    return open_cpu(model, single_threads, parallel_threads, start_paced, width, height, true, error, error_size);
}

extern "C" __attribute__((visibility("default")))
void *ppmatting_cpu_open_v2(const char *model, int single_threads, int parallel_threads,
                            std::size_t width, std::size_t height, char *error, std::size_t error_size) noexcept
{
    return ppmatting_cpu_open_v3(model, single_threads, parallel_threads, false, width, height, error, error_size);
}

extern "C" __attribute__((visibility("default")))
void *ppmatting_cpu_open(const char *model, int threads, std::size_t width, std::size_t height,
                         char *error, std::size_t error_size) noexcept
{
    return ppmatting_cpu_open_v2(model, threads, 0, width, height, error, error_size);
}

extern "C" __attribute__((visibility("default")))
bool ppmatting_cpu_run(void *model, float *rgb, float *alpha, char *error, std::size_t error_size) noexcept
{
    return ppmatting_cpu_run_v2(model, rgb, alpha, false, nullptr, error, error_size);
}

extern "C" __attribute__((visibility("default")))
bool ppmatting_cpu_run_v2(void *model, float *rgb, float *alpha, bool paced_camera, int *threads,
                          char *error, std::size_t error_size) noexcept
{
    bool written_r8 = false;
    return ppmatting_cpu_run_v3(model, rgb, alpha, nullptr, paced_camera, threads, &written_r8, error, error_size);
}

extern "C" __attribute__((visibility("default")))
bool ppmatting_cpu_run_v3(void *model, float *rgb, float *alpha, uint8_t *r8, bool paced_camera,
                          int *threads, bool *written_r8, char *error, std::size_t error_size) noexcept
{
    try {
        if (!model || !rgb || !alpha || !written_r8)
            throw std::invalid_argument("Missing OpenVINO model or frame buffers");
        const int used = static_cast<CpuModel *>(model)->run(rgb, alpha, r8, paced_camera, *written_r8);
        if (threads) *threads = used;
        return true;
    } catch (const std::exception &exception) {
        report_error(error, error_size, exception.what());
    } catch (...) {
        report_error(error, error_size, "Unknown OpenVINO inference error");
    }
    return false;
}

extern "C" __attribute__((visibility("default")))
int ppmatting_cpu_streams(void *model) noexcept
{
    return model ? static_cast<CpuModel *>(model)->last_streams.load(std::memory_order_relaxed) : 0;
}

extern "C" __attribute__((visibility("default")))
void ppmatting_cpu_close(void *model) noexcept
{
    delete static_cast<CpuModel *>(model);
}
