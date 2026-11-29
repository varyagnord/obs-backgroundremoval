#include <obs-module.h>
#include <graphics/vec4.h>
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <bit>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cpu-affinity.hpp"
#include "frame-timeline.hpp"
#include "npu-adapter.hpp"
#include "shared-input.hpp"
#include "shared-npu-session.hpp"

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-ppmatting-xdna", "en-US")

namespace {
constexpr uint32_t width = 448, height = 256;
constexpr size_t pixels = width * height;
constexpr int host_threads = 4;
constexpr std::array<int64_t, 4> shape_rgb{1, 3, height, width}, shape_alpha{1, 1, height, width};
using Clock = std::chrono::steady_clock;
enum class SharedResult { Updated, Reused, Dropped };
constexpr auto pair_budget = std::chrono::microseconds(31200);
constexpr int late_mask_limit = 31;

bool low_output_rate()
{
    obs_video_info video{};
    return obs_get_video_info(&video) && video.fps_num && video.fps_den &&
           uint64_t(video.fps_num) <= 40 * uint64_t(video.fps_den);
}

std::chrono::nanoseconds pair_deadline()
{
    obs_video_info video{};
    if (!obs_get_video_info(&video) || !video.fps_num || !video.fps_den)
        return {};
    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(double(video.fps_den) / video.fps_num));
    // One run normally fits in a 20 ms frame. A pair needs two capture intervals.
    if (period >= std::chrono::milliseconds(20) || 2 * period <= pair_budget)
        return {};
    return 3 * period;
}

bool same_host_input(const std::vector<uint8_t> &current, const std::vector<uint8_t> &previous,
                     bool rgb_only)
{
    if (std::memcmp(current.data(), previous.data(), current.size()) == 0)
        return true;
    if (!rgb_only)
        return false;
    // The NPU normalizes three color channels and writes its own fourth input value.
    for (std::size_t offset = 0; offset < current.size(); offset += 4) {
        if (std::memcmp(current.data() + offset, previous.data() + offset, 3) != 0)
            return false;
    }
    return true;
}

struct Bfree { void operator()(char *p) const { bfree(p); } };
std::string module_path(const char *name)
{
    std::unique_ptr<char, Bfree> path(obs_module_file(name));
    if (!path)
        throw std::runtime_error(std::string("Missing plugin file ") + name);
    return path.get();
}

class Backend {
public:
    explicit Backend(const std::string &mode, const SharedInputTextures *textures)
        : cpu_affinity(mode == "cpu" ? host_threads : 0), npu(nullptr, ppmatting_obs_close)
    {
        if (mode == "npu") {
            const auto model = module_path("ppmatting.elf"), weights = module_path("weights.u16le");
            if (textures) {
                const auto fds = textures->descriptors();
                auto [session, source] = SharedNpuSession::open(model.c_str(), weights.c_str(), fds.data(),
                                                               static_cast<unsigned>(textures->count()));
                if (session) {
                    pair_available = session->supports_source_pair();
                    pooled = std::move(session);
                    pooled_source = source;
                    shared_input = true;
                    return;
                }
                if (textures->count() == shared_input_layout::PairSlots) {
                    npu.reset(ppmatting_obs_open_shared_pairs(model.c_str(), weights.c_str(), fds.data()));
                    pair_available = bool(npu);
                }
                if (!npu) npu.reset(ppmatting_obs_open_shared(model.c_str(), weights.c_str(), fds.data()));
                shared_input = !!npu;
            }
            if (!npu) npu.reset(ppmatting_obs_open(model.c_str(), weights.c_str()));
            if (!npu)
                throw std::runtime_error("XRT could not initialize the NPU model");
            return;
        }
        env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "obs-ppmatting-xdna");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(host_threads).SetInterOpNumThreads(1).SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        if (mode == "gpu") {
            if (!dlopen("libmigraphx_c.so.3", RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE))
                throw std::runtime_error(dlerror());
            options.DisableMemPattern();
            const char *root = std::getenv("XDG_CACHE_HOME");
            std::filesystem::path cache;
            if (root && *root)
                cache = root;
            else if (const char *home = std::getenv("HOME"))
                cache = std::filesystem::path(home) / ".cache";
            else
                throw std::runtime_error("No user cache directory for MIGraphX");
            cache /= "obs-ppmatting-xdna/migraphx";
            std::filesystem::create_directories(cache);
            options.AppendExecutionProvider("MIGraphX", {{"device_id", "0"}, {"migraphx_model_cache_dir", cache.string()}});
            if (const char *prefix = std::getenv("PPMATTING_OBS_GPU_PROFILE")) {
                options.EnableProfiling(prefix);
                profiling = true;
            }
        }
        session = std::make_unique<Ort::Session>(*env, module_path("ppmatting.onnx").c_str(), options);
        if (session->GetInputCount() != 1 || session->GetOutputCount() != 1)
            throw std::runtime_error("Unexpected PP-MattingV2 input or output count");
        const auto rgb_type = session->GetInputTypeInfo(0);
        const auto alpha_type = session->GetOutputTypeInfo(0);
        check_shape(rgb_type, shape_rgb);
        check_shape(alpha_type, shape_alpha);
        Ort::AllocatorWithDefaultOptions allocator;
        input = session->GetInputNameAllocated(0, allocator).get();
        output = session->GetOutputNameAllocated(0, allocator).get();
    }

    bool uses_shared_input() const { return shared_input; }
    bool can_enable_pairs() const { return pair_available; }
    bool allows_source_pair() const { return !pooled || pooled->allows_source_pair(pooled_source); }
    bool aligns_triplet_capture() const { return pooled && pooled->aligns_triplet_capture(); }
    bool contends_for_device() const { return pooled && pooled->contends_for_device(); }
    NpuCommandTurn wait_turn(bool first_frame) { return pooled->wait_turn(pooled_source, first_frame); }
    bool enable_pairs()
    {
        return std::exchange(pair_available, false) &&
               (pooled ? pooled->enable_pair() : ppmatting_obs_enable_pair(npu.get()));
    }

    SharedResult run_shared(int slot, bool compare, uint64_t video_tick, Clock::time_point deadline,
                            bool first_mask, bool first_single, uint8_t *result)
    {
        const auto status = pooled ? pooled->run(pooled_source, static_cast<unsigned>(slot), compare, video_tick,
                                                 deadline, first_mask, first_single, result)
                                   : ppmatting_obs_run_shared(npu.get(), static_cast<unsigned>(slot), compare, result);
        if (status < 0) throw std::runtime_error("XRT shared input execution failed");
        if (status == 2) return SharedResult::Dropped;
        return status == 0 ? SharedResult::Updated : SharedResult::Reused;
    }

    bool shared_changed(unsigned slot)
    {
        const auto status = pooled ? pooled->compare_input(pooled_source, slot)
                                   : ppmatting_obs_shared_changed(npu.get(), slot);
        if (status < 0) throw std::runtime_error("XRT comparison failed");
        return status != 0;
    }

    void run_shared_pair(unsigned first, unsigned second, uint8_t *alpha_first, uint8_t *alpha_second)
    {
        const bool ok = pooled ? pooled->run_source_pair(pooled_source, first, second, alpha_first, alpha_second)
                               : ppmatting_obs_run_shared_pair(npu.get(), first, second, alpha_first, alpha_second);
        if (!ok)
            throw std::runtime_error("XRT two-frame execution failed");
    }

    ~Backend()
    {
        if (pooled)
            pooled->leave(pooled_source);
        if (profiling && session) {
            try {
                Ort::AllocatorWithDefaultOptions allocator;
                auto file = session->EndProfilingAllocated(allocator);
                blog(LOG_INFO, "[obs-ppmatting-xdna] GPU profile: %s", file.get());
            } catch (const std::exception &e) {
                blog(LOG_WARNING, "[obs-ppmatting-xdna] GPU profile: %s", e.what());
            }
        }
    }

    void run(const uint8_t *rgba, uint8_t *result, float *rgb, float *mask)
    {
        if (npu) {
            if (!ppmatting_obs_run_rgba(npu.get(), rgba, result))
                throw std::runtime_error("XRT frame execution failed");
            return;
        }
        for (size_t i = 0; i < pixels; ++i) {
            for (size_t c = 0; c < 3; ++c)
                rgb[c * pixels + i] = rgba[4 * i + c] * (2.0f / 255.0f) - 1.0f;
        }
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto from = Ort::Value::CreateTensor<float>(memory, rgb, 3 * pixels, shape_rgb.data(), shape_rgb.size());
        auto to = Ort::Value::CreateTensor<float>(memory, mask, pixels, shape_alpha.data(), shape_alpha.size());
        const char *in = input.c_str(), *out = output.c_str();
        session->Run(Ort::RunOptions{nullptr}, &in, &from, 1, &out, &to, 1);
        for (size_t i = 0; i < pixels; ++i) {
            const float value = std::isfinite(mask[i]) ? std::clamp(mask[i], 0.0f, 1.0f) : 0.0f;
            result[i] = static_cast<uint8_t>(value * 255.0f + 0.5f);
        }
    }

private:
    static void check_shape(const Ort::TypeInfo &type, const std::array<int64_t, 4> &shape)
    {
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        const auto actual = tensor.GetShape();
        if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            !std::equal(actual.begin(), actual.end(), shape.begin(), shape.end()))
            throw std::runtime_error("Unexpected PP-MattingV2 tensor format");
    }
    CpuAffinity cpu_affinity;
    std::unique_ptr<void, decltype(&ppmatting_obs_close)> npu;
    std::shared_ptr<SharedNpuSession> pooled;
    unsigned pooled_source = 0;
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::string input, output;
    bool profiling = false;
    bool shared_input = false;
    bool pair_available = false;
};

struct SharedFrame {
    int slot = -1;
    uint64_t id = 0, serial = 0, reference = 0, video_tick = 0;
    Clock::time_point captured{};
    SharedFence fence{};
};

enum class InputPath { Disabled, Host, Shared };
enum class PairState { Unavailable, Pending, Ready };

struct Filter {
    obs_source_t *source;
    gs_texrender_t *capture = nullptr;
    gs_stagesurf_t *staging = nullptr;
    gs_texture_t *matte = nullptr;
    gs_effect_t *effect = nullptr;
    std::mutex mutex;
    std::condition_variable wake;
    std::string mode;
    std::vector<uint8_t> frame;
    std::vector<uint8_t> mask = std::vector<uint8_t>(pixels);
    std::vector<uint8_t> upload = std::vector<uint8_t>(pixels);
    const std::chrono::nanoseconds pair_window = pair_deadline();
    std::vector<uint8_t> next_mask = std::vector<uint8_t>(pair_window.count() ? pixels : 0);
    uint64_t next_mask_frame = 0;
    Clock::time_point mask_captured_at{}, next_mask_captured_at{};
    uint64_t late_masks = 0;
    bool next_published = false;
    uint64_t generation = 0;
    uint64_t staging_failed_generation = 0;
    uint64_t captured = 0, pending_frame = 0, published_frame = 0;
    bool stopping = false, pending = false, published = false, clear = true, have_mask = false;
    std::unique_ptr<SharedInputTextures> shared;
    bool shared_prepared = false, shared_failed = false, packing_shared = false;
    InputPath input_path = InputPath::Disabled;
    PairState pair_state = PairState::Unavailable;
    SharedFrame queued, older;
    int busy_slot = -1, busy_older_slot = -1, previous_slot = -1;
    uint64_t shared_serial = 0, previous_serial = 0, busy_serial = 0;
    SharedFence last_shared_fence;
    FrameTimeline timeline;
    std::thread worker;

    explicit Filter(obs_source_t *owner)
        : source(owner), timeline(std::getenv("PPMATTING_OBS_TIMELINE_DIR"), obs_source_get_uuid(owner)) {}

    ~Filter()
    {
        {
            std::lock_guard guard(mutex);
            stopping = true;
        }
        wake.notify_one();
        if (worker.joinable())
            worker.join();
        obs_enter_graphics();
        shared.reset();
        gs_effect_destroy(effect);
        gs_texture_destroy(matte);
        gs_stagesurface_destroy(staging);
        gs_texrender_destroy(capture);
        obs_leave_graphics();
        if (!timeline.write())
            blog(LOG_WARNING, "[obs-ppmatting-xdna] Frame timeline is incomplete");
    }

    void select(obs_data_t *settings)
    {
        std::string next = obs_data_get_string(settings, "device");
        if (next != "gpu" && next != "cpu")
            next = "npu";
        {
            std::lock_guard guard(mutex);
            if (mode == next)
                return;
            mode = std::move(next);
            ++generation;
            pending = published = false;
            next_published = false;
            input_path = mode == "npu" ? InputPath::Disabled : InputPath::Host;
            pair_state = PairState::Unavailable;
            queued = {};
            older = {};
            clear = true;
        }
        wake.notify_one();
    }

    // Runs with the OBS graphics context current, including on a switch from CPU or GPU to NPU.
    InputPath prepare_shared_input()
    {
        {
            std::lock_guard guard(mutex);
            if (mode != "npu" || shared_prepared) return input_path;
        }
        std::unique_ptr<SharedInputTextures> textures;
        const auto *setting = std::getenv("PPMATTING_OBS_DMA_BUF");
        if (!setting || std::strcmp(setting, "0") != 0) {
            // A 25 ms render interval usually leaves time for the preceding NPU frame to finish.
            const bool snapshots = !low_output_rate();
            if (pair_window.count()) {
                try {
                    auto candidate = std::make_unique<SharedInputTextures>();
                    candidate->open(shared_input_layout::PairSlots, snapshots);
                    textures = std::move(candidate);
                } catch (const std::exception &error) {
                    blog(LOG_INFO, "[obs-ppmatting-xdna] Using three shared inputs: %s", error.what());
                }
            }
            try {
                if (!textures) {
                    auto candidate = std::make_unique<SharedInputTextures>();
                    candidate->open(shared_input_layout::Slots, snapshots);
                    textures = std::move(candidate);
                }
            } catch (const std::exception &error) {
                blog(LOG_INFO, "[obs-ppmatting-xdna] Using host input for NPU: %s", error.what());
            }
        }
        {
            std::lock_guard guard(mutex);
            shared = std::move(textures);
            shared_prepared = true;
            wake.notify_one();
            return input_path;
        }
    }

    void publish_result(uint64_t id, Clock::time_point captured_at, std::vector<uint8_t> &result)
    {
        if (pair_state == PairState::Ready && published) {
            if (next_published) {
                mask.swap(next_mask);
                published_frame = next_mask_frame;
                mask_captured_at = next_mask_captured_at;
            }
            next_mask.swap(result);
            next_mask_frame = id;
            next_mask_captured_at = captured_at;
            next_published = true;
        } else {
            mask.swap(result);
            published_frame = id;
            mask_captured_at = captured_at;
            published = true;
        }
        timeline.worker("publish", id);
    }

    void process()
    {
        std::unique_ptr<Backend> engine;
        std::vector<uint8_t> local, previous, first_result;
        std::vector<uint8_t> result(pixels);
        std::vector<float> rgb, alpha;
        uint64_t active = 0;
        bool schedule_device = true;
        uint64_t equivalent_serial = 0;
        unsigned measured = 0;
        bool previous_valid = false;
        for (;;) {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] {
                return stopping || (generation == active ? pending : mode != "npu" || shared_prepared);
            });
            if (stopping)
                return;
            if (generation != active) {
                // Retire queued GPU writes before a new XRT session initializes the shared surfaces.
                wake.wait(lock, [&] { return stopping || !packing_shared; });
                if (stopping) return;
                active = generation;
                schedule_device = true;
                measured = 0;
                previous_valid = false;
                previous_slot = -1;
                previous_serial = 0;
                equivalent_serial = 0;
                late_masks = 0;
                const auto requested = mode;
                const auto *textures = shared_failed ? nullptr : shared.get();
                auto previous_capture = std::move(last_shared_fence);
                lock.unlock();
                engine.reset();
                try {
                    timeline.worker("open", 0);
                    if (textures && previous_capture.valid()) {
                        try { previous_capture.wait(); }
                        catch (const std::exception &error) {
                            blog(LOG_WARNING, "[obs-ppmatting-xdna] Shared capture restart: %s", error.what());
                            textures = nullptr;
                            std::lock_guard guard(mutex);
                            shared_failed = true;
                        }
                    }
                    auto opened = std::make_unique<Backend>(requested, textures);
                    if (!opened->uses_shared_input()) {
                        local.resize(4 * pixels);
                        previous.resize(4 * pixels);
                    }
                    if (requested != "npu") {
                        rgb.resize(3 * pixels);
                        alpha.resize(pixels);
                    }
                    engine = std::move(opened);
                    {
                        std::lock_guard guard(mutex);
                        if (generation == active) {
                            input_path = engine->uses_shared_input() ? InputPath::Shared : InputPath::Host;
                            if (input_path == InputPath::Shared) {
                                pair_state = engine->can_enable_pairs() ? PairState::Pending : PairState::Unavailable;
                                pending = false;
                                blog(LOG_INFO, "[obs-ppmatting-xdna] Shared GPU input enabled for XDNA2");
                            }
                        }
                    }
                    timeline.worker("ready", 0);
                    blog(LOG_INFO, "[obs-ppmatting-xdna] Selected %s", requested.c_str());
                } catch (const std::exception &e) {
                    blog(LOG_ERROR, "[obs-ppmatting-xdna] %s: %s", requested.c_str(), e.what());
                }
                continue;
            }
            if (!engine || (queued.slot < 0 && engine->uses_shared_input())) {
                pending = false;
                continue;
            }
            std::optional<NpuCommandTurn> turn;
            if (schedule_device && engine->contends_for_device()) {
                // Keep the queue open for newer captures until the NPU command can start.
                lock.unlock();
                try {
                    turn.emplace(engine->wait_turn(measured == 0));
                } catch (const std::exception &error) {
                    blog(LOG_WARNING, "[obs-ppmatting-xdna] NPU command scheduling: %s", error.what());
                    schedule_device = false;
                }
                lock.lock();
                if (!stopping && generation == active && pending && queued.slot >= 0 && turn &&
                    !turn->runs_first_single() && engine->aligns_triplet_capture()) {
                    const auto tick = queued.video_tick;
                    const auto captured_at = queued.captured;
                    lock.unlock();
                    const auto capture = turn->triplet_capture_plan(tick, captured_at, pair_window);
                    lock.lock();
                    wake.wait_until(lock, capture.deadline, [&] {
                        return stopping || generation != active || queued.video_tick >= capture.tick;
                    });
                }
                if (stopping)
                    return;
                if (generation != active || !pending || queued.slot < 0)
                    continue;
            }
            auto input = std::exchange(queued, SharedFrame{});
            SharedFrame first;
            const auto slot = input.slot;
            const bool first_single = turn && turn->runs_first_single();
            // The GPU may have compared with an older mask while the worker completed another frame.
            const bool compare = previous_slot >= 0 && input.reference != 0 &&
                (input.reference == previous_serial || input.reference == equivalent_serial);
            if (slot >= 0) {
                busy_slot = slot;
                busy_serial = input.serial;
                if (!first_single && pair_state != PairState::Unavailable && older.slot >= 0 && engine->allows_source_pair() &&
                    std::popcount(late_masks) < late_mask_limit &&
                    Clock::now() - older.captured + pair_budget <= pair_window) {
                    first = std::exchange(older, SharedFrame{});
                    busy_older_slot = first.slot;
                }
            } else {
                frame.swap(local);
            }
            older = {};
            const bool compare_first = first.slot >= 0 && previous_slot >= 0 && first.reference == previous_serial;
            const bool prepare_pair = first.slot >= 0 && pair_state == PairState::Pending;
            const uint64_t frame_id = slot >= 0 ? input.id : pending_frame;
            pending = false;
            const auto requested = mode;
            lock.unlock();
            timeline.worker("dequeue", frame_id);
            if (slot < 0 && previous_valid && same_host_input(local, previous, requested == "npu")) {
                // Keep the latest alpha bytes so identical RGBA frames use the full-frame comparison.
                previous.swap(local);
                timeline.worker("reuse", frame_id);
                continue;
            }
            try {
                const auto start = std::chrono::steady_clock::now();
                if (compare_first) {
                    first.fence.wait();
                    if (!engine->shared_changed(first.slot)) {
                        timeline.worker("dequeue", first.id);
                        timeline.worker("reuse", first.id);
                        timeline.worker("pair_reuse", first.id);
                        first = {};
                        std::lock_guard guard(mutex);
                        busy_older_slot = -1;
                    }
                }
                if (prepare_pair && first.slot >= 0) {
                    const bool ready = engine->enable_pairs();
                    if (ready) first_result.resize(pixels);
                    std::lock_guard guard(mutex);
                    if (generation != active) {
                        busy_slot = -1;
                        busy_older_slot = -1;
                        continue;
                    }
                    pair_state = ready ? PairState::Ready : PairState::Unavailable;
                    if (ready) blog(LOG_INFO, "[obs-ppmatting-xdna] Shared two-frame dispatch enabled");
                    if (!ready) older = {};
                    if (!ready || Clock::now() - first.captured + pair_budget > pair_window) {
                        first = {};
                        busy_older_slot = -1;
                    }
                }
                const bool pair = first.slot >= 0;
                if (pair) timeline.worker("dequeue", first.id);
                if (slot >= 0) {
                    input.fence.wait();
                    if (pair) {
                        if (!compare_first) first.fence.wait();
                        timeline.worker("pair", first.id);
                        engine->run_shared_pair(first.slot, slot, first_result.data(), result.data());
                        timeline.worker("computed", first.id);
                    } else {
                        const auto status = engine->run_shared(slot, compare, input.video_tick,
                                                               input.captured + pair_window, measured == 0,
                                                               first_single, result.data());
                        if (status != SharedResult::Updated) {
                            turn.reset();
                            std::lock_guard guard(mutex);
                            busy_slot = -1;
                            if (generation == active && status == SharedResult::Reused) {
                                equivalent_serial = previous_serial;
                                previous_slot = slot;
                                previous_serial = input.serial;
                            }
                            timeline.worker(status == SharedResult::Reused ? "reuse" : "discard", frame_id);
                            continue;
                        }
                    }
                } else {
                    engine->run(local.data(), result.data(), rgb.data(), alpha.data());
                }
                turn.reset();
                timeline.worker("computed", frame_id);
                const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                ++measured;
                const bool log_frame = measured == 1 || measured == 30;
                double low = 0.0, high = 0.0;
                if (log_frame) {
                    const auto extrema = std::minmax_element(result.begin(), result.end());
                    low = *extrema.first / 255.0;
                    high = *extrema.second / 255.0;
                }
                {
                    std::lock_guard guard(mutex);
                    busy_slot = -1;
                    busy_older_slot = -1;
                    if (generation != active)
                        continue;
                    equivalent_serial = 0;
                    if (slot >= 0 && previous_slot >= 0 && !pair) {
                        // The newest mask may be pending or already handed to the render thread.
                        const auto &latest = next_published ? next_mask : published ? mask : upload;
                        if (std::memcmp(result.data(), latest.data(), pixels) == 0)
                            equivalent_serial = previous_serial;
                    }
                    previous_slot = slot;
                    previous_serial = input.serial;
                    if (pair) publish_result(first.id, first.captured, first_result);
                    publish_result(frame_id, input.captured, result);
                }
                if (slot < 0) {
                    previous.swap(local);
                    previous_valid = true;
                }
                if (log_frame) {
                    blog(LOG_INFO, "[obs-ppmatting-xdna] %s frame %u computed in %.2f ms (alpha %.4f–%.4f)",
                         requested.c_str(), measured, ms, low, high);
                }
            } catch (const std::exception &e) {
                turn.reset();
                blog(LOG_ERROR, "[obs-ppmatting-xdna] %s: %s", requested.c_str(), e.what());
                engine.reset();
                std::lock_guard guard(mutex);
                busy_slot = -1;
                busy_older_slot = -1;
                if (generation == active) {
                    published = false;
                    next_published = false;
                    clear = true;
                    if (slot >= 0) reject_shared();
                    else if (mode == "npu") input_path = InputPath::Disabled;
                }
            }
        }
    }

    void reject_shared()
    {
        input_path = InputPath::Disabled;
        pair_state = PairState::Unavailable;
        shared_failed = true;
        pending = false;
        queued = {};
        older = {};
        next_published = false;
        ++generation;
    }
};

void *create(obs_data_t *settings, obs_source_t *source)
{
    try {
        auto f = std::make_unique<Filter>(source);
        const auto effect = module_path("matte.effect");
        obs_enter_graphics();
        f->effect = gs_effect_create_from_file(effect.c_str(), nullptr);
        f->capture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        f->matte = gs_texture_create(width, height, GS_R8, 1, nullptr, GS_DYNAMIC);
        if (f->effect && f->capture && f->matte) {
            f->select(settings);
            f->prepare_shared_input();
        }
        obs_leave_graphics();
        if (!f->effect || !f->capture || !f->matte)
            throw std::runtime_error("Could not create graphics resources");
        auto *ptr = f.get();
        f->worker = std::thread([ptr] { ptr->process(); });
        return f.release();
    } catch (const std::exception &e) {
        blog(LOG_ERROR, "[obs-ppmatting-xdna] %s", e.what());
        return nullptr;
    }
}

bool stage_shared(Filter &f, gs_texture_t *source, uint64_t frame_id, Clock::time_point captured_at)
{
    int slot = -1;
    int previous = -1;
    uint64_t generation = 0, serial = 0, reference = 0;
    {
        std::lock_guard guard(f.mutex);
        // Skip host staging while the NPU opens its input path.
        if (f.input_path != InputPath::Shared) return f.input_path == InputPath::Disabled;
        generation = f.generation;
        serial = ++f.shared_serial;
        // The active slot is safe to compare through its graphics-only snapshot.
        const bool use_active = f.busy_slot >= 0 && f.shared->has_snapshots();
        previous = use_active ? f.busy_slot : f.previous_slot;
        reference = use_active ? f.busy_serial : f.previous_serial;
        // Keep every queued or submitted input and the comparison source reserved.
        const bool keep_two = f.pair_state != PairState::Unavailable;
        const int count = keep_two ? shared_input_layout::PairSlots : shared_input_layout::Slots;
        for (int candidate = 0; candidate < count; ++candidate) {
            if (candidate == f.busy_slot || candidate == f.busy_older_slot ||
                candidate == f.previous_slot || candidate == f.older.slot)
                continue;
            if (keep_two && candidate == f.queued.slot) continue;
            slot = candidate;
            if (candidate != f.queued.slot) break;
        }
        if (slot < 0) return true;
        if (slot == f.queued.slot) {
            f.pending = false;
            f.queued = {};
        }
        f.packing_shared = true;
    }
    try {
        auto fence = f.shared->pack(source, static_cast<unsigned>(slot), previous);
        auto retained = fence.duplicate();
        f.timeline.render("stage", frame_id);
        std::lock_guard guard(f.mutex);
        f.last_shared_fence = std::move(retained);
        f.packing_shared = false;
        f.wake.notify_one();
        if (f.generation != generation || f.input_path != InputPath::Shared) return true;
        if (f.pair_state != PairState::Unavailable) f.older = std::move(f.queued);
        const auto video_tick = obs_get_video_frame_time();
        f.queued = {slot, frame_id, serial, reference, video_tick, captured_at, std::move(fence)};
        f.pending = true;
        f.timeline.render("queue", frame_id);
        return true;
    } catch (const std::exception &error) {
        blog(LOG_WARNING, "[obs-ppmatting-xdna] Shared capture: %s", error.what());
        std::lock_guard guard(f.mutex);
        f.packing_shared = false;
        f.shared_failed = true;
        if (generation == f.generation && f.input_path == InputPath::Shared) {
            f.reject_shared();
        }
        f.wake.notify_one();
        return f.input_path != InputPath::Host;
    }
}

void stage_host(Filter &f, gs_texture_t *texture, uint64_t frame_id)
{
    if (!f.staging) {
        std::lock_guard guard(f.mutex);
        if (f.input_path != InputPath::Host || f.staging_failed_generation == f.generation) return;
        try {
            f.frame.resize(4 * pixels);
            f.staging = gs_stagesurface_create(width, height, GS_RGBA);
            if (!f.staging)
                throw std::runtime_error("Could not create staging surface");
        } catch (const std::exception &error) {
            f.staging_failed_generation = f.generation;
            blog(LOG_ERROR, "[obs-ppmatting-xdna] Host input buffer: %s", error.what());
            return;
        }
    }
    gs_stage_texture(f.staging, texture);
    f.timeline.render("stage", frame_id);
    f.timeline.render("map_begin", frame_id);
    uint8_t *source = nullptr;
    uint32_t stride = 0;
    if (gs_stagesurface_map(f.staging, &source, &stride)) {
        f.timeline.render("map", frame_id);
        if (stride >= width * 4) {
            std::lock_guard guard(f.mutex);
            if (f.input_path == InputPath::Host) {
                for (size_t y = 0; y < height; ++y)
                    std::copy_n(source + y * stride, width * 4, f.frame.data() + y * width * 4);
                f.pending = true;
                f.pending_frame = frame_id;
                f.timeline.render("queue", frame_id);
                f.wake.notify_one();
            }
        }
        gs_stagesurface_unmap(f.staging);
    }
}

void render(void *data, gs_effect_t *)
{
    auto &f = *static_cast<Filter *>(data);
    const auto captured_at = Clock::now();
    const auto input_path = f.prepare_shared_input();
    const auto frame_id = f.timeline.enabled() ? ++f.captured : 0;
    f.timeline.render("begin", frame_id);
    struct TraceRenderEnd {
        FrameTimeline &timeline;
        uint64_t frame;
        ~TraceRenderEnd() { timeline.render("end", frame); }
    } trace_end{f.timeline, frame_id};
    if (input_path == InputPath::Disabled) {
        obs_source_skip_video_filter(f.source);
        return;
    }
    auto *target = obs_filter_get_target(f.source);
    const auto cx = target ? obs_source_get_base_width(target) : 0;
    const auto cy = target ? obs_source_get_base_height(target) : 0;
    gs_texrender_reset(f.capture);
    if (!cx || !cy || !gs_texrender_begin(f.capture, width, height)) {
        obs_source_skip_video_filter(f.source);
        return;
    }
    vec4 transparent{};
    gs_clear(GS_CLEAR_COLOR, &transparent, 0, 0);
    gs_ortho(0, static_cast<float>(cx), 0, static_cast<float>(cy), -100, 100);
    gs_blend_state_push();
    gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
    auto *parent = obs_filter_get_parent(f.source);
    if (target == parent && !(obs_source_get_output_flags(parent) & (OBS_SOURCE_CUSTOM_DRAW | OBS_SOURCE_ASYNC)))
        obs_source_default_render(target);
    else
        obs_source_video_render(target);
    gs_blend_state_pop();
    gs_texrender_end(f.capture);
    f.timeline.render("scale", frame_id);
    auto *texture = gs_texrender_get_texture(f.capture);
    if (!stage_shared(f, texture, frame_id, captured_at)) stage_host(f, texture, frame_id);
    bool new_matte = false;
    uint64_t uploaded_frame = 0;
    {
        std::lock_guard guard(f.mutex);
        if (f.clear) {
            f.have_mask = false;
            f.clear = false;
        }
        if (f.published) {
            if (f.pair_state == PairState::Ready) {
                // Distinguish masks uploaded after two ticks from those uploaded after three.
                const auto late = Clock::now() - f.mask_captured_at > f.pair_window * 5 / 6;
                f.late_masks = (f.late_masks << 1) | late;
            }
            f.upload.swap(f.mask);
            uploaded_frame = f.published_frame;
            f.published = f.next_published;
            if (f.next_published) {
                f.mask.swap(f.next_mask);
                f.published_frame = f.next_mask_frame;
                f.mask_captured_at = f.next_mask_captured_at;
                f.next_published = false;
            }
            f.have_mask = new_matte = true;
        }
    }
    if (new_matte) {
        gs_texture_set_image(f.matte, f.upload.data(), width, false);
        f.timeline.render("upload", uploaded_frame);
    }
    if (!f.have_mask) {
        obs_source_skip_video_filter(f.source);
        return;
    }
    if (!obs_source_process_filter_begin(f.source, GS_RGBA, OBS_NO_DIRECT_RENDERING))
        return;
    gs_effect_set_texture(gs_effect_get_param_by_name(f.effect, "matte"), f.matte);
    gs_blend_state_push();
    gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
    obs_source_process_filter_tech_end(f.source, f.effect, cx, cy, "Mask");
    gs_blend_state_pop();
}
} // namespace

bool obs_module_load()
{
    static obs_source_info info{};
    info.id = "ppmatting_xdna_filter";
    info.type = OBS_SOURCE_TYPE_FILTER;
    info.output_flags = OBS_SOURCE_VIDEO;
    info.get_name = [](void *) { return obs_module_text("Filter"); };
    info.create = create;
    info.destroy = [](void *data) { delete static_cast<Filter *>(data); };
    info.update = [](void *data, obs_data_t *settings) { static_cast<Filter *>(data)->select(settings); };
    info.video_render = render;
    info.get_defaults = [](obs_data_t *settings) { obs_data_set_default_string(settings, "device", "npu"); };
    info.get_properties = [](void *) {
        auto *properties = obs_properties_create();
        auto *list = obs_properties_add_list(properties, "device", obs_module_text("Device"),
                                             OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(list, "NPU (AMD XDNA2)", "npu");
        obs_property_list_add_string(list, "GPU (AMD MIGraphX)", "gpu");
        obs_property_list_add_string(list, "CPU", "cpu");
        return properties;
    };
    obs_register_source(&info);
    blog(LOG_INFO, "[obs-ppmatting-xdna] Registered PP-MattingV2 filter");
    return true;
}
