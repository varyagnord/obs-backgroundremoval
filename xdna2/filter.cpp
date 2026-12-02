#include <obs-module.h>
#include <graphics/vec4.h>
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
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

#include "async-host-capture.hpp"
#include "cpu-affinity.hpp"
#include "cpu-runtime.hpp"
#include "frame-timeline.hpp"
#include "host-pixels.hpp"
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

bool has_sparse_alpha(const uint8_t *mask)
{
    unsigned transparent = 0;
    for (uint32_t y = height / 16; y < height; y += height / 8)
        for (uint32_t x = width / 16; x < width; x += width / 8)
            transparent += mask[y * width + x] == 0;
    return transparent >= 32;
}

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

struct Bfree { void operator()(char *p) const { bfree(p); } };

std::string module_path(const char *name)
{
    std::unique_ptr<char, Bfree> path(obs_module_file(name));
    if (!path)
        throw std::runtime_error(std::string("Missing plugin file ") + name);
    return path.get();
}

class OpenVinoInference {
    struct CloseLibrary {
        void operator()(void *library) const { dlclose(library); }
    };

public:
    OpenVinoInference(const char *library, const std::string &model_path, int threads, int parallel_threads, bool start_paced)
        : library(dlopen(library, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE)),
          run_frame(resolve<decltype(&ppmatting_cpu_run)>("ppmatting_cpu_run")),
          model(nullptr, resolve<decltype(&ppmatting_cpu_close)>("ppmatting_cpu_close"))
    {
        std::array<char, 512> error{};
        const auto open = reinterpret_cast<decltype(&ppmatting_cpu_open_v2)>(dlsym(this->library.get(), "ppmatting_cpu_open_v2"));
        const auto open_v3 = reinterpret_cast<decltype(&ppmatting_cpu_open_v3)>(dlsym(this->library.get(), "ppmatting_cpu_open_v3"));
        const auto open_v4 = reinterpret_cast<decltype(&ppmatting_cpu_open_v4)>(dlsym(this->library.get(), "ppmatting_cpu_open_v4"));
        run_v3 = reinterpret_cast<decltype(run_v3)>(dlsym(this->library.get(), "ppmatting_cpu_run_v3"));
        const auto open_with_pacing = open_v4 && run_v3 ? open_v4 : open_v3;
        if (open_with_pacing) {
            model.reset(open_with_pacing(model_path.c_str(), threads, parallel_threads, start_paced, width, height, error.data(), error.size()));
            if (!model && start_paced && threads == 5)
                model.reset(open_with_pacing(model_path.c_str(), threads, parallel_threads, false, width, height, error.data(), error.size()));
        } else if (open) {
            model.reset(open(model_path.c_str(), threads, parallel_threads, width, height, error.data(), error.size()));
        } else {
            const auto legacy = resolve<decltype(&ppmatting_cpu_open)>("ppmatting_cpu_open");
            model.reset(legacy(model_path.c_str(), threads, width, height, error.data(), error.size()));
        }
        if (!open_v4) run_v3 = nullptr;
        run_v2 = reinterpret_cast<decltype(run_v2)>(dlsym(this->library.get(), "ppmatting_cpu_run_v2"));
        streams = reinterpret_cast<decltype(streams)>(dlsym(this->library.get(), "ppmatting_cpu_streams"));
        if (!model)
            throw std::runtime_error(error.data());
    }

    bool run(float *rgb, float *alpha, uint8_t *r8, bool paced_camera)
    {
        std::array<char, 512> error{};
        int used = 0;
        bool written_r8 = false;
        const bool ok = run_v3 ? run_v3(model.get(), rgb, alpha, r8, paced_camera, &used, &written_r8,
                                        error.data(), error.size()) :
                        run_v2 ? run_v2(model.get(), rgb, alpha, paced_camera, &used, error.data(), error.size())
                               : run_frame(model.get(), rgb, alpha, error.data(), error.size());
        if (!ok)
            throw std::runtime_error(error.data());
        if (written_r8 != last_r8) {
            blog(LOG_INFO, "[obs-ppmatting-xdna] OpenVINO alpha output: %s", written_r8 ? "R8" : "FP32");
            last_r8 = written_r8;
        }
        if (used && used != last_threads) {
            blog(LOG_INFO, "[obs-ppmatting-xdna] OpenVINO using %d CPU threads", used);
            last_threads = used;
        }
        if (streams) {
            const int count = streams(model.get());
            if (count != last_streams) {
                blog(LOG_INFO, "[obs-ppmatting-xdna] OpenVINO using %d inference stream(s)", count);
                last_streams = count;
            }
        }
        return written_r8;
    }

private:
    template <class Function>
    Function resolve(const char *name) const
    {
        if (!library)
            throw std::runtime_error(dlerror());
        if (const auto address = dlsym(library.get(), name))
            return reinterpret_cast<Function>(address);
        throw std::runtime_error(dlerror());
    }

    const std::unique_ptr<void, CloseLibrary> library;
    const decltype(&ppmatting_cpu_run) run_frame;
    decltype(&ppmatting_cpu_streams) streams = nullptr;
    decltype(&ppmatting_cpu_run_v2) run_v2 = nullptr;
    decltype(&ppmatting_cpu_run_v3) run_v3 = nullptr;
    bool last_r8 = false;
    int last_threads = 0, last_streams = 0;
    std::unique_ptr<void, decltype(&ppmatting_cpu_close)> model;
};

class Backend {
public:
    explicit Backend(const std::string &mode, const SharedInputTextures *textures, bool start_paced)
        : cpu_affinity(mode == "cpu" ? host_threads : 0)
    {
        if (mode == "npu") {
            adapter = &NpuAdapter::load(module_path("xrt/libppmatting_xdna.so"));
            npu = NpuAdapter::Model(nullptr, adapter->close);
            const auto model = module_path("ppmatting.elf"), weights = module_path("weights.u16le");
            if (textures) {
                const auto fds = textures->descriptors();
                auto [session, source] = SharedNpuSession::open(*adapter, model.c_str(), weights.c_str(), fds.data(),
                                                               static_cast<unsigned>(textures->count()));
                if (session) {
                    pair_available = session->supports_source_pair();
                    pooled = std::move(session);
                    pooled_source = source;
                    shared_input = true;
                    return;
                }
                if (textures->count() == shared_input_layout::PairSlots) {
                    npu.reset(adapter->open_shared_pairs(model.c_str(), weights.c_str(), fds.data()));
                    pair_available = bool(npu);
                }
                if (!npu) npu.reset(adapter->open_shared(model.c_str(), weights.c_str(), fds.data()));
                shared_input = !!npu;
            }
            if (!npu) npu.reset(adapter->open(model.c_str(), weights.c_str()));
            if (!npu)
                throw std::runtime_error("XRT could not initialize the NPU model");
            return;
        }
        if (mode == "cpu" && ppmatting_openvino_cpu_supported()) {
            const std::unique_ptr<char, Bfree> library(obs_module_file("cpu/ppmatting-cpu.so"));
            if (library) {
                try {
                    const std::unique_ptr<char, Bfree> quantized(obs_module_file("cpu/ppmatting-int8.onnx"));
                    const bool has_vnni = __builtin_cpu_supports("avxvnni");
                    const int cores = cpu_affinity.cores();
                    const int threads = has_vnni && cpu_affinity.fast_cores() >= 5 ? 5 : std::min(host_threads, cores);
                    const bool allow_parallel = cpu_affinity.fast_cores() >= 6 || cores >= 8;
                    const int parallel_threads = allow_parallel ? 6 : 0;
                    const std::unique_ptr<char, Bfree> ir(obs_module_file("cpu/ppmatting-int8.xml"));
                    if (ir) {
                        try {
                            openvino = std::make_unique<OpenVinoInference>(library.get(), ir.get(), threads, parallel_threads, start_paced);
                        } catch (const std::exception &error) {
                            blog(LOG_WARNING, "[obs-ppmatting-xdna] OpenVINO IR: %s. Loading ONNX", error.what());
                        }
                    }
                    const bool using_ir = bool(openvino);
                    if (!openvino)
                        openvino = std::make_unique<OpenVinoInference>(library.get(),
                            quantized ? quantized.get() : module_path("ppmatting.onnx"), threads, parallel_threads, start_paced);
                    blog(LOG_INFO, "[obs-ppmatting-xdna] OpenVINO CPU (%s, %s, fast plan %d threads)",
                         using_ir ? "mixed INT8/FP32 IR" : quantized ? "mixed INT8/FP32 ONNX" : "FP32",
                         has_vnni ? "AVX-VNNI available" : "AVX2", threads);
                    return;
                } catch (const std::exception &error) {
                    blog(LOG_WARNING, "[obs-ppmatting-xdna] OpenVINO CPU initialization: %s. Using ONNX Runtime",
                         error.what());
                }
            }
        }
        if (mode == "cpu" && __builtin_cpu_supports("avx2") && !__builtin_cpu_supports("fma"))
            blog(LOG_INFO, "[obs-ppmatting-xdna] AVX2 without FMA: using the original FP32 model in ONNX Runtime");
        open_ort(mode);
    }

private:
    void open_ort(const std::string &mode)
    {
        env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "obs-ppmatting-xdna");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(std::min(host_threads, cpu_affinity.cores())).SetInterOpNumThreads(1).SetGraphOptimizationLevel(ORT_ENABLE_ALL);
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

public:
    bool uses_shared_input() const { return shared_input; }
    bool can_enable_pairs() const { return pair_available; }
    bool allows_source_pair() const { return !pooled || pooled->allows_source_pair(pooled_source); }
    bool aligns_triplet_capture() const { return pooled && pooled->aligns_triplet_capture(); }
    bool contends_for_device() const { return pooled && pooled->contends_for_device(); }
    NpuCommandTurn wait_turn(bool first_frame) { return pooled->wait_turn(pooled_source, first_frame); }
    bool enable_pairs()
    {
        return std::exchange(pair_available, false) &&
               (pooled ? pooled->enable_pair() : adapter->enable_pair(npu.get()));
    }

    SharedResult run_shared(int slot, bool compare, uint64_t video_tick, Clock::time_point deadline,
                            bool first_mask, bool first_single, uint8_t *result)
    {
        const auto status = pooled ? pooled->run(pooled_source, static_cast<unsigned>(slot), compare, video_tick,
                                                 deadline, first_mask, first_single, result)
                                   : adapter->run_shared(npu.get(), static_cast<unsigned>(slot), compare, result);
        if (status < 0) throw std::runtime_error("XRT shared input execution failed");
        if (status == 2) return SharedResult::Dropped;
        return status == 0 ? SharedResult::Updated : SharedResult::Reused;
    }

    bool shared_changed(unsigned slot)
    {
        const auto status = pooled ? pooled->compare_input(pooled_source, slot)
                                   : adapter->shared_changed(npu.get(), slot);
        if (status < 0) throw std::runtime_error("XRT comparison failed");
        return status != 0;
    }

    void run_shared_pair(unsigned first, unsigned second, uint8_t *alpha_first, uint8_t *alpha_second)
    {
        const bool ok = pooled ? pooled->run_source_pair(pooled_source, first, second, alpha_first, alpha_second)
                               : adapter->run_shared_pair(npu.get(), first, second, alpha_first, alpha_second);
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

    bool run(const uint8_t *rgba, uint8_t *result, float *rgb, float *mask, bool paced_camera,
             const uint8_t *previous_rgb_frame)
    {
        if (npu) {
            if (!adapter->run_rgba(npu.get(), rgba, result))
                throw std::runtime_error("XRT frame execution failed");
            return true;
        }
        const auto &converters = host_pixels::converters();
        if (previous_rgb_frame) {
            if (!converters.update_rgb(rgba, previous_rgb_frame, rgb, pixels)) return false;
        } else {
            converters.rgb(rgba, rgb, pixels);
        }
        if (openvino) {
            try {
                if (openvino->run(rgb, mask, result, paced_camera)) return true;
            } catch (const std::exception &error) {
                blog(LOG_WARNING, "[obs-ppmatting-xdna] OpenVINO CPU inference: %s. Using ONNX Runtime", error.what());
                open_ort("cpu");
                openvino.reset();
            }
        }
        if (!openvino) {
            if (!ort_input || bound_rgb != rgb || bound_mask != mask) {
                const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                ort_input = Ort::Value::CreateTensor<float>(memory, rgb, 3 * pixels, shape_rgb.data(), shape_rgb.size());
                ort_output = Ort::Value::CreateTensor<float>(memory, mask, pixels, shape_alpha.data(), shape_alpha.size());
                bound_rgb = rgb;
                bound_mask = mask;
            }
            const char *in = input.c_str(), *out = output.c_str();
            session->Run(Ort::RunOptions{nullptr}, &in, &ort_input, 1, &out, &ort_output, 1);
        }
        converters.alpha(mask, result, pixels);
        return true;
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
    const NpuAdapter *adapter = nullptr;
    NpuAdapter::Model npu{nullptr, nullptr};
    std::shared_ptr<SharedNpuSession> pooled;
    unsigned pooled_source = 0;
    std::unique_ptr<OpenVinoInference> openvino;
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    Ort::Value ort_input{nullptr}, ort_output{nullptr};
    const float *bound_rgb = nullptr, *bound_mask = nullptr;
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

struct ReadbackFrame {
    AsyncHostCapture::Pin pin;
    AsyncHostCapture::Fence fence;
};

enum class InputPath { Disabled, Host, Shared };
enum class PairState { Unavailable, Pending, Ready };

bool direct_progressive_camera(obs_source_t *parent, obs_source_t *target)
{
    return target && target == parent && !(obs_source_get_output_flags(target) & OBS_SOURCE_CUSTOM_DRAW) &&
           std::strcmp(obs_source_get_unversioned_id(target), "v4l2_input") == 0 &&
           obs_source_get_deinterlace_mode(target) == OBS_DEINTERLACE_MODE_DISABLE;
}

bool paced_output()
{
    return obs_get_frame_interval_ns() >= 33'333'333;
}

struct Filter {
    obs_source_t *source;
    gs_texrender_t *capture = nullptr;
    gs_stagesurf_t *staging = nullptr;
    gs_texture_t *matte = nullptr;
    gs_effect_t *effect = nullptr;
    gs_eparam_t *matte_parameter = nullptr;
    std::atomic_uint64_t camera_sequence{0};
    std::atomic_bool paced_camera{false};
    bool observed_fast_camera = false;
    uint64_t cadence_tick = 0, cadence_sequence = 0;
    unsigned slow_windows = 0;

    // Called on the graphics thread for a direct, progressive camera or media source. Count new
    // input frames over OBS clock time, independently of inference speed and render fan-out.
    void observe_camera(uint64_t tick, uint64_t sequence)
    {
        if (!sequence || !cadence_tick || tick < cadence_tick || tick - cadence_tick > 1'000'000'000) {
            observed_fast_camera = false;
            cadence_tick = sequence ? tick : 0;
            cadence_sequence = sequence;
            slow_windows = 0;
            paced_camera.store(false, std::memory_order_relaxed);
        } else if (tick - cadence_tick >= 250'000'000) {
            const auto elapsed = tick - cadence_tick;
            const auto frames = sequence - cadence_sequence;
            const auto scaled_frames = frames * 1'000'000'000;
            if (scaled_frames >= 38 * elapsed) observed_fast_camera = true;
            // A 30 FPS camera can deliver nine frames in one 250 ms observation window.
            const bool slow = slow_windows == 3 ? scaled_frames < 38 * elapsed : scaled_frames <= 32 * elapsed;
            if (frames && slow)
                slow_windows = std::min(slow_windows + 1, 3u);
            else
                slow_windows = 0;
            paced_camera.store(slow_windows == 3, std::memory_order_relaxed);
            cadence_tick = tick;
            cadence_sequence = sequence;
        }
    }

    std::atomic_bool paced_input{false};
    uint64_t cpu_start_generation = 0;
    bool start_paced_input = false;
    uint64_t last_cpu_tick = 0, last_cpu_generation = 0, last_camera_sequence = 0;
    obs_source_t *last_cpu_target = nullptr;
    uint32_t last_cpu_width = 0, last_cpu_height = 0;
    std::mutex mutex;
    std::condition_variable wake;
    std::string mode;
    std::unique_ptr<uint8_t[]> frame;
    std::vector<uint8_t> mask = std::vector<uint8_t>(pixels);
    std::vector<uint8_t> upload = std::vector<uint8_t>(pixels);
    bool sparse_matte_supported = false;
    bool sparse_matte = false;
    const std::chrono::nanoseconds pair_window = pair_deadline();
    std::vector<uint8_t> next_mask;
    uint64_t next_mask_frame = 0;
    Clock::time_point mask_captured_at{}, next_mask_captured_at{};
    uint64_t late_masks = 0;
    bool next_published = false;
    uint64_t generation = 0;
    uint64_t staging_failed_generation = 0;
    uint64_t captured = 0, pending_frame = 0, published_frame = 0;
    bool stopping = false, pending = false, published = false, clear = true, have_mask = false;
    std::unique_ptr<AsyncHostCapture> host_capture;
    ReadbackFrame pending_readback;
    bool readback_failed = false;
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
        pending_readback = {};
        host_capture.reset();
        shared.reset();
        gs_effect_destroy(effect);
        gs_texture_destroy(matte);
        gs_stagesurface_destroy(staging);
        gs_texrender_destroy(capture);
        obs_leave_graphics();
        if (!timeline.write())
            blog(LOG_WARNING, "[obs-ppmatting-xdna] Frame timeline is incomplete");
    }

    // Called with mutex held. Start compilation as soon as the target is known so the
    // first scene cut does not expose the unfiltered source while a model is opened.
    void prepare_cpu(obs_source_t *parent)
    {
        if (mode == "cpu" && parent && cpu_start_generation != generation) {
            start_paced_input = paced_output() || direct_progressive_camera(parent, obs_filter_get_target(source));
            cpu_start_generation = generation;
            wake.notify_one();
        }
    }

    void attached(obs_source_t *parent)
    {
        std::lock_guard guard(mutex);
        prepare_cpu(parent);
    }

    void select(obs_data_t *settings)
    {
        std::string next = obs_data_get_string(settings, "device");
        if (next != "gpu" && next != "cpu")
            next = NpuAdapter::available() ? "npu" : "cpu";
        {
            std::lock_guard guard(mutex);
            const bool retry_cpu = next == "cpu" && input_path == InputPath::Disabled;
            if (mode == next && !retry_cpu)
                return;
            mode = std::move(next);
            ++generation;
            pending = published = false;
            next_published = false;
            input_path = mode == "npu" ? InputPath::Disabled : InputPath::Host;
            pair_state = PairState::Unavailable;
            queued = {};
            older = {};
            pending_readback = {};
            clear = true;
            prepare_cpu(obs_filter_get_parent(source));
        }
        wake.notify_one();
    }

    // Runs with the OBS graphics context current, including on a switch from CPU or GPU to NPU.
    InputPath prepare_shared_input(bool rendering = false)
    {
        {
            std::lock_guard guard(mutex);
            if (rendering && mode == "cpu" && cpu_start_generation != generation)
                prepare_cpu(obs_filter_get_parent(source));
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
        AsyncHostCapture::Pin previous_pin;
        std::unique_ptr<uint8_t[]> local, previous;
        std::vector<uint8_t> first_result;
        std::vector<uint8_t> result(pixels);
        // Both tensors keep the same cache-line-aligned address for the worker lifetime.
        struct AlignedFree { void operator()(float *p) const { std::free(p); } };
        std::unique_ptr<float, AlignedFree> rgb, alpha;
        static_assert((pixels * sizeof(float)) % 64 == 0);
        std::unique_ptr<Backend> engine;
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
                previous_pin = {};
                previous_slot = -1;
                previous_serial = 0;
                equivalent_serial = 0;
                late_masks = 0;
                const auto requested = mode;
                const auto *textures = shared_failed ? nullptr : shared.get();
                auto previous_capture = std::move(last_shared_fence);
                lock.unlock();
                engine.reset();
                bool start_paced = false;
                if (requested == "cpu") {
                    lock.lock();
                    wake.wait(lock, [&] { return stopping || generation != active || cpu_start_generation == active; });
                    if (stopping) return;
                    if (generation != active) continue;
                    start_paced = start_paced_input;
                    lock.unlock();
                }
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
                    auto opened = std::make_unique<Backend>(requested, textures, start_paced);
                    if (!opened->uses_shared_input()) {
                        // Each staging buffer is written completely before its first read.
                        // Leave its pages untouched when asynchronous capture supplies pinned pixels.
                        if (!local) local = std::make_unique_for_overwrite<uint8_t[]>(4 * pixels);
                        if (!previous) previous = std::make_unique_for_overwrite<uint8_t[]>(4 * pixels);
                    }
                    if (requested != "npu" && (!rgb || !alpha)) {
                        rgb.reset(static_cast<float *>(std::aligned_alloc(64, 3 * pixels * sizeof(float))));
                        alpha.reset(static_cast<float *>(std::aligned_alloc(64, pixels * sizeof(float))));
                        if (!rgb || !alpha) throw std::bad_alloc();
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
                    std::lock_guard guard(mutex);
                    if (generation == active && mode == "cpu") stop_cpu_capture();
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
            ReadbackFrame readback;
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
            } else if (pending_readback.pin) {
                readback = std::exchange(pending_readback, ReadbackFrame{});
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
            const uint8_t *rgba = local.get();
            if (readback.pin) {
                try {
                    timeline.worker("readback_wait", frame_id);
                    readback.fence.wait();
                    rgba = readback.pin.data();
                    timeline.worker("readback_ready", frame_id);
                } catch (const std::exception &error) {
                    blog(LOG_WARNING, "[obs-ppmatting-xdna] CPU capture: %s", error.what());
                    std::lock_guard guard(mutex);
                    if (generation == active) reject_readback();
                    continue;
                }
            }
            const uint8_t *previous_rgba = previous_pin ? previous_pin.data() : previous.get();
            if (slot < 0 && previous_valid && requested != "cpu" &&
                host_pixels::converters().same_rgb(rgba, previous_rgba, pixels)) {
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
                    if (ready) next_mask.resize(pixels);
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
                    const auto *prior = requested == "cpu" && previous_valid ? previous_rgba : nullptr;
                    if (!engine->run(rgba, result.data(), rgb.get(), alpha.get(),
                                     paced_input.load(std::memory_order_relaxed), prior)) {
                        timeline.worker("reuse", frame_id);
                        continue;
                    }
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
                    previous_pin = std::move(readback.pin);
                    if (!previous_pin)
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
                    else if (mode == "cpu") stop_cpu_capture();
                    else if (mode == "npu") input_path = InputPath::Disabled;
                }
            }
        }
    }

    // Called with mutex held after CPU inference and its fallback are unavailable.
    void stop_cpu_capture()
    {
        input_path = InputPath::Disabled;
        pending = false;
        pending_readback = {};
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

    void reject_readback()
    {
        readback_failed = true;
        if (pending_readback.pin) {
            pending_readback = {};
            pending = false;
        }
    }
};

void *create(obs_data_t *settings, obs_source_t *source)
{
    try {
        auto f = std::make_unique<Filter>(source);
        const auto effect = module_path("matte.effect");
        obs_enter_graphics();
        f->effect = gs_effect_create_from_file(effect.c_str(), nullptr);
        if (f->effect && gs_get_device_type() == GS_DEVICE_OPENGL) {
            const auto *renderer = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
            f->sparse_matte_supported = renderer && std::strstr(renderer, "Iris(R) Xe") &&
                gs_effect_get_technique(f->effect, "SparseMask");
        }
        if (f->effect) f->matte_parameter = gs_effect_get_param_by_name(f->effect, "matte");
        f->capture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
        f->matte = gs_texture_create(width, height, GS_R8, 1, nullptr, GS_DYNAMIC);
        if (f->matte_parameter && f->capture && f->matte) {
            f->select(settings);
            f->prepare_shared_input();
        }
        obs_leave_graphics();
        if (!f->matte_parameter || !f->capture || !f->matte)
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

enum class CaptureStatus { Queued, Skipped, UseStaging };

CaptureStatus stage_async_host(Filter &f, gs_texture_t *texture, uint64_t frame_id)
{
    static const bool enabled = [] {
        const auto *value = std::getenv("PPMATTING_OBS_ASYNC_HOST");
        return !value || std::strcmp(value, "0") != 0;
    }();
    if (!enabled)
        return CaptureStatus::UseStaging;

    uint64_t generation;
    {
        std::lock_guard guard(f.mutex);
        if (f.input_path != InputPath::Host)
            return CaptureStatus::Skipped;
        if (f.mode != "cpu" || f.readback_failed)
            return CaptureStatus::UseStaging;
        generation = f.generation;
    }
    try {
        const bool first = !f.host_capture;
        std::unique_ptr<AsyncHostCapture> candidate;
        if (first) {
            candidate = std::make_unique<AsyncHostCapture>(4 * pixels);
            candidate->open();
        }
        auto &capture = first ? *candidate : *f.host_capture;
        auto pin = capture.try_acquire();
        if (!pin) return CaptureStatus::Skipped;
        auto fence = capture.submit(texture, pin);
        if (first) {
            capture.verify(texture, pin, fence, width, height);
            f.host_capture = std::move(candidate);
            blog(LOG_INFO, "[obs-ppmatting-xdna] Asynchronous CPU capture matches OBS staging");
        }
        f.timeline.render("stage", frame_id);
        std::lock_guard guard(f.mutex);
        if (f.generation != generation || f.input_path != InputPath::Host)
            return CaptureStatus::Skipped;
        if (f.readback_failed)
            return CaptureStatus::UseStaging;
        f.pending_readback = {std::move(pin), std::move(fence)};
        f.pending = true;
        f.pending_frame = frame_id;
        f.timeline.render("queue", frame_id);
        f.wake.notify_one();
        return CaptureStatus::Queued;
    } catch (const std::exception &error) {
        blog(LOG_WARNING, "[obs-ppmatting-xdna] CPU capture: %s", error.what());
        std::lock_guard guard(f.mutex);
        if (f.generation == generation) f.reject_readback();
        return CaptureStatus::UseStaging;
    }
}

bool stage_host(Filter &f, gs_texture_t *texture, uint64_t frame_id)
{
    const auto status = stage_async_host(f, texture, frame_id);
    if (status != CaptureStatus::UseStaging)
        return status == CaptureStatus::Queued;
    if (!f.staging) {
        std::lock_guard guard(f.mutex);
        if (f.input_path != InputPath::Host || f.staging_failed_generation == f.generation) return false;
        try {
            f.frame = std::make_unique_for_overwrite<uint8_t[]>(4 * pixels);
            f.staging = gs_stagesurface_create(width, height, GS_RGBA);
            if (!f.staging)
                throw std::runtime_error("Could not create staging surface");
        } catch (const std::exception &error) {
            f.staging_failed_generation = f.generation;
            blog(LOG_ERROR, "[obs-ppmatting-xdna] Host input buffer: %s", error.what());
            return false;
        }
    }
    gs_stage_texture(f.staging, texture);
    f.timeline.render("stage", frame_id);
    f.timeline.render("map_begin", frame_id);
    uint8_t *source = nullptr;
    uint32_t stride = 0;
    bool queued = false;
    if (gs_stagesurface_map(f.staging, &source, &stride)) {
        f.timeline.render("map", frame_id);
        if (stride >= width * 4) {
            std::lock_guard guard(f.mutex);
            if (f.input_path == InputPath::Host) {
                if (stride == width * 4)
                    std::memcpy(f.frame.get(), source, 4 * pixels);
                else
                    for (size_t y = 0; y < height; ++y)
                        std::memcpy(f.frame.get() + y * width * 4, source + y * stride, width * 4);
                f.pending_readback = {};
                f.pending = true;
                f.pending_frame = frame_id;
                f.timeline.render("queue", frame_id);
                queued = true;
                f.wake.notify_one();
            }
        }
        gs_stagesurface_unmap(f.staging);
    }
    return queued;
}

bool capture_input(Filter &f, obs_source_t *target, uint32_t cx, uint32_t cy, InputPath path,
                   uint64_t frame_id, Clock::time_point captured_at)
{
    // A projector, preview and program output can render this filter in the same OBS tick.
    // Always composite each view; enqueue one CPU inference input for the same target and size.
    uint64_t tick = 0, generation = 0, sequence = 0;
    auto *parent = obs_filter_get_parent(f.source);
    if (path == InputPath::Host) {
        {
            std::lock_guard guard(f.mutex);
            if (f.mode == "cpu") {
                tick = obs_get_video_frame_time();
                generation = f.generation;
            }
        }
        const bool camera = tick && direct_progressive_camera(parent, target);
        if (camera)
            sequence = f.camera_sequence.load(std::memory_order_relaxed);
        // The media source can update its texture through preload or seek. Observe decoded
        // frames only for scheduling; every distinct video tick still captures the real texture.
        const bool media = tick && target == parent && !camera && target &&
            std::strcmp(obs_source_get_unversioned_id(target), "ffmpeg_source") == 0 &&
            obs_source_get_deinterlace_mode(target) == OBS_DEINTERLACE_MODE_DISABLE;
        const auto cadence = media ? f.camera_sequence.load(std::memory_order_relaxed) : sequence;
        if (cadence || f.cadence_tick) f.observe_camera(tick, cadence);
        // The output clock bounds the work even for a fast file or a chain of effects.
        // Direct cameras provisionally use three threads until a measured fast window.
        f.paced_input.store((tick && paced_output()) ||
                            ((camera || media) && f.paced_camera.load(std::memory_order_relaxed)) ||
                            (camera && !f.observed_fast_camera),
                            std::memory_order_relaxed);

        if (tick && generation == f.last_cpu_generation && target == f.last_cpu_target &&
            cx == f.last_cpu_width && cy == f.last_cpu_height) {
            if (tick == f.last_cpu_tick) {
                f.timeline.render("repeat_view", frame_id);
                return true;
            }
            // Refresh even a stalled camera periodically (e.g. hot-unplug or a source settings change).
            if (sequence && sequence == f.last_camera_sequence && tick > f.last_cpu_tick &&
                tick - f.last_cpu_tick < 250'000'000) {
                f.timeline.render("repeat_camera", frame_id);
                return true;
            }
        }
    }
    gs_texrender_reset(f.capture);
    if (!gs_texrender_begin(f.capture, width, height)) {
        return false;
    }
    vec4 transparent{};
    gs_clear(GS_CLEAR_COLOR, &transparent, 0, 0);
    gs_ortho(0, static_cast<float>(cx), 0, static_cast<float>(cy), -100, 100);
    gs_blend_state_push();
    gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
    if (target == parent && !(obs_source_get_output_flags(parent) & (OBS_SOURCE_CUSTOM_DRAW | OBS_SOURCE_ASYNC)))
        obs_source_default_render(target);
    else
        obs_source_video_render(target);
    gs_blend_state_pop();
    gs_texrender_end(f.capture);
    f.timeline.render("scale", frame_id);
    auto *texture = gs_texrender_get_texture(f.capture);
    if ((path == InputPath::Host || !stage_shared(f, texture, frame_id, captured_at)) &&
        !stage_host(f, texture, frame_id))
        return true; // An existing mask still composites normally. Retry capture on the next render.
    f.last_camera_sequence = sequence;
    f.last_cpu_tick = tick;
    f.last_cpu_generation = generation;
    f.last_cpu_target = target;
    f.last_cpu_width = cx;
    f.last_cpu_height = cy;
    return true;
}

void render(void *data, gs_effect_t *)
{
    auto &f = *static_cast<Filter *>(data);
    const auto captured_at = Clock::now();
    const auto input_path = f.prepare_shared_input(true);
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
    if (!cx || !cy || !capture_input(f, target, cx, cy, input_path, frame_id, captured_at)) {
        obs_source_skip_video_filter(f.source);
        return;
    }
    bool new_matte = false;
    bool same_matte = false;
    bool inspect_matte = false;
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
            // The currently sampled texture already contains these exact alpha bytes.
            same_matte = f.mode == "cpu" && f.have_mask &&
                         std::memcmp(f.upload.data(), f.mask.data(), pixels) == 0;
            if (!same_matte)
                f.upload.swap(f.mask);
            inspect_matte = !same_matte && f.sparse_matte_supported && f.mode == "cpu";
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
        if (same_matte) {
            f.timeline.render("mask_unchanged", uploaded_frame);
        } else {
            // Sampling only selects the shader. Both techniques use exact R8 alpha.
            f.sparse_matte = inspect_matte && has_sparse_alpha(f.upload.data());
            gs_texture_set_image(f.matte, f.upload.data(), width, false);
        }
        f.timeline.render("upload", uploaded_frame);
    }
    if (!f.have_mask) {
        obs_source_skip_video_filter(f.source);
        return;
    }
    if (!obs_source_process_filter_begin(f.source, GS_RGBA, OBS_NO_DIRECT_RENDERING))
        return;
    gs_effect_set_texture(f.matte_parameter, f.matte);
    gs_blend_state_push();
    gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
    obs_source_process_filter_tech_end(f.source, f.effect, cx, cy, f.sparse_matte ? "SparseMask" : "Mask");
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
    info.filter_add = [](void *data, obs_source_t *parent) { static_cast<Filter *>(data)->attached(parent); };
    info.video_render = render;
    info.filter_video = [](void *data, obs_source_frame *frame) {
        if (frame)
            static_cast<Filter *>(data)->camera_sequence.fetch_add(1, std::memory_order_relaxed);
        return frame;
    };
    info.get_defaults = [](obs_data_t *settings) {
        obs_data_set_default_string(settings, "device", NpuAdapter::available() ? "npu" : "cpu");
    };
    info.get_properties = [](void *) {
        auto *properties = obs_properties_create();
        auto *list = obs_properties_add_list(properties, "device", obs_module_text("Device"),
                                             OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        const bool npu_available = NpuAdapter::available();
        const auto npu = obs_property_list_add_string(list, npu_available ? "NPU (AMD XDNA2)" :
                                                      obs_module_text("NpuUnavailable"), "npu");
        obs_property_list_item_disable(list, npu, !npu_available);
        obs_property_list_add_string(list, "GPU (AMD MIGraphX)", "gpu");
        obs_property_list_add_string(list, "CPU", "cpu");
        return properties;
    };
    obs_register_source(&info);
    blog(LOG_INFO, "[obs-ppmatting-xdna] Registered PP-MattingV2 filter");
    return true;
}
