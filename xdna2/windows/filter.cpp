// SPDX-License-Identifier: GPL-3.0-or-later
#include <windows.h>
#include <obs-module.h>
#include <graphics/vec4.h>
#include <openvino/c/openvino.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../host-pixels.hpp"

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-ppmatting-xdna", "en-US")

namespace {
constexpr uint32_t width = 448, height = 256;
constexpr size_t pixels = width * height;
using Bytes = std::vector<uint8_t>;

struct Bfree { void operator()(char *value) const { bfree(value); } };

std::filesystem::path module_path(const char *file)
{
    std::unique_ptr<char, Bfree> path(obs_module_file(file));
    if (!path)
        throw std::runtime_error(std::string("Missing plug-in file: ") + file);
    const auto *utf8 = reinterpret_cast<const char8_t *>(path.get());
    return std::filesystem::path(utf8);
}

class Inference {
    struct LibraryClose {
        void operator()(HMODULE value) const { FreeLibrary(value); }
    };

    static HMODULE load_runtime()
    {
        auto path = std::filesystem::absolute(module_path("cpu/openvino_c.dll")).make_preferred();
        auto library = LoadLibraryExW(path.c_str(), nullptr,
                                      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!library) {
            const auto code = GetLastError();
            throw std::runtime_error("OpenVINO DLL load failed (Windows error " + std::to_string(code) + ")");
        }
        return library;
    }

    std::unique_ptr<std::remove_pointer_t<HMODULE>, LibraryClose> library{load_runtime()};

    template<class T> T symbol(const char *name)
    {
        if (const auto address = GetProcAddress(library.get(), name))
            return reinterpret_cast<T>(address);
        throw std::runtime_error(std::string("Missing OpenVINO function: ") + name);
    }

#define OV_API(name) decltype(&::name) name = symbol<decltype(&::name)>(#name)
    OV_API(ov_core_create);
    OV_API(ov_core_free);
    OV_API(ov_core_compile_model_from_file_unicode);
    OV_API(ov_compiled_model_free);
    OV_API(ov_compiled_model_create_infer_request);
    OV_API(ov_infer_request_free);
    OV_API(ov_tensor_create_from_host_ptr);
    OV_API(ov_tensor_free);
    OV_API(ov_infer_request_set_input_tensor);
    OV_API(ov_infer_request_set_output_tensor);
    OV_API(ov_infer_request_infer);
    OV_API(ov_get_last_err_msg);
    OV_API(ov_get_error_info);
    OV_API(ov_free);
#undef OV_API

    std::vector<float> rgb = std::vector<float>(3 * pixels);
    std::vector<float> alpha = std::vector<float>(pixels);
    std::unique_ptr<ov_core_t, decltype(ov_core_free)> core{nullptr, ov_core_free};
    std::unique_ptr<ov_compiled_model_t, decltype(ov_compiled_model_free)> model{nullptr, ov_compiled_model_free};
    std::unique_ptr<ov_tensor_t, decltype(ov_tensor_free)> input{nullptr, ov_tensor_free}, output{nullptr, ov_tensor_free};
    std::unique_ptr<ov_infer_request_t, decltype(ov_infer_request_free)> request{nullptr, ov_infer_request_free};

    void check(ov_status_e status, const char *action)
    {
        if (status == OK)
            return;
        std::unique_ptr<const char, decltype(ov_free)> detail(ov_get_last_err_msg(), ov_free);
        throw std::runtime_error(std::string(action) + ": " + (detail ? detail.get() : ov_get_error_info(status)));
    }

public:
    Inference()
    {
        ov_core_t *cpu = nullptr;
        check(ov_core_create(&cpu), "Create OpenVINO core");
        core.reset(cpu);
        const auto threads = std::to_string(std::clamp(std::thread::hardware_concurrency(), 1u, 4u));
        ov_compiled_model_t *compiled = nullptr;
        check(ov_core_compile_model_from_file_unicode(core.get(), module_path("cpu/ppmatting-int8.xml").c_str(),
              "CPU", 6, &compiled, "NUM_STREAMS", "1", "INFERENCE_NUM_THREADS", threads.c_str(),
              "INFERENCE_PRECISION_HINT", "f32"), "Compile PP-MattingV2");
        model.reset(compiled);
        ov_infer_request_t *job = nullptr;
        check(ov_compiled_model_create_infer_request(model.get(), &job), "Create inference request");
        request.reset(job);
        int64_t rgb_shape[] = {1, 3, height, width};
        int64_t alpha_shape[] = {1, 1, height, width};
        ov_tensor_t *tensor = nullptr;
        check(ov_tensor_create_from_host_ptr(F32, {4, rgb_shape}, rgb.data(), &tensor), "Bind RGB storage");
        input.reset(tensor);
        tensor = nullptr;
        check(ov_tensor_create_from_host_ptr(F32, {4, alpha_shape}, alpha.data(), &tensor), "Bind alpha storage");
        output.reset(tensor);
        check(ov_infer_request_set_input_tensor(request.get(), input.get()), "Set RGB tensor");
        check(ov_infer_request_set_output_tensor(request.get(), output.get()), "Set alpha tensor");
        blog(LOG_INFO, "[obs-ppmatting-xdna] OpenVINO CPU (mixed INT8/FP32 IR, %s threads, R8 mask)", threads.c_str());
    }

    bool run(const uint8_t *rgba, const uint8_t *previous, uint8_t *result)
    {
        const auto &convert = host_pixels::converters();
        if (previous) {
            if (!convert.update_rgb(rgba, previous, rgb.data(), pixels))
                return false;
        } else {
            convert.rgb(rgba, rgb.data(), pixels);
        }
        check(ov_infer_request_infer(request.get()), "Run PP-MattingV2");
        convert.alpha(alpha.data(), result, pixels);
        return true;
    }
};

struct ScopedGraphics {
    ScopedGraphics() { obs_enter_graphics(); }
    ~ScopedGraphics() { obs_leave_graphics(); }
};

struct Filter {
    explicit Filter(obs_source_t *owner) : source(owner) {}
    ~Filter()
    {
        {
            const std::lock_guard lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        if (worker.joinable())
            worker.join();

        const ScopedGraphics graphics;
        for (auto *surface : staging)
            if (surface) gs_stagesurface_destroy(surface);
        if (capture) gs_texrender_destroy(capture);
        if (matte) gs_texture_destroy(matte);
        if (effect) gs_effect_destroy(effect);
    }

    void init()
    {
        {
            const ScopedGraphics graphics;
            const auto shader = module_path("matte.effect");
            const auto shader_name = shader.u8string();
            effect = gs_effect_create_from_file(reinterpret_cast<const char *>(shader_name.c_str()), nullptr);
            if (effect)
                matte_parameter = gs_effect_get_param_by_name(effect, "matte");
            capture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
            matte = gs_texture_create(width, height, GS_R8, 1, nullptr, GS_DYNAMIC);
            for (auto &surface : staging)
                surface = gs_stagesurface_create(width, height, GS_RGBA);
            if (!matte_parameter || !capture || !matte || !staging[0] || !staging[1])
                throw std::runtime_error("Could not allocate PP-MattingV2 graphics resources");
        }
        worker = std::thread([this] { work(); });
    }

    void work()
    {
        try {
            Bytes current(4 * pixels), previous(4 * pixels), result(pixels);
            uint64_t previous_generation = 0;
            uint64_t computed = 0;
            std::unique_ptr<Inference> inference;
            for (;;) {
                uint64_t generation;
                {
                    std::unique_lock lock(mutex);
                    wake.wait(lock, [&] { return stopping || pending; });
                    if (stopping) return;
                    generation = pending_generation;
                    current.swap(queued);
                    pending = false;
                }
                if (!inference)
                    inference = std::make_unique<Inference>();
                if (!inference->run(current.data(), generation == previous_generation ? previous.data() : nullptr,
                                    result.data()))
                    continue;
                previous.swap(current);
                previous_generation = generation;
                {
                    const std::lock_guard lock(mutex);
                    if (stopping) return;
                    published.swap(result);
                    published_generation = generation;
                    ready = true;
                }
                if (++computed == 1 || computed == 30)
                    blog(LOG_INFO, "[obs-ppmatting-xdna] cpu frame %llu computed", static_cast<unsigned long long>(computed));
            }
        } catch (const std::exception &error) {
            const std::lock_guard lock(mutex);
            failed = true;
            blog(LOG_ERROR, "[obs-ppmatting-xdna] %s", error.what());
        }
    }

    bool stage(obs_source_t *target, uint32_t cx, uint32_t cy)
    {
        gs_texrender_reset(capture);
        if (!gs_texrender_begin(capture, width, height))
            return false;
        const vec4 transparent{};
        gs_clear(GS_CLEAR_COLOR, &transparent, 0, 0);
        gs_ortho(0, static_cast<float>(cx), 0, static_cast<float>(cy), -100, 100);
        gs_blend_state_push();
        gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
        if (target == obs_filter_get_parent(source) &&
            !(obs_source_get_output_flags(target) & (OBS_SOURCE_CUSTOM_DRAW | OBS_SOURCE_ASYNC)))
            obs_source_default_render(target);
        else
            obs_source_video_render(target);
        gs_blend_state_pop();
        gs_texrender_end(capture);

        const unsigned next = staged ^ 1;
        gs_stage_texture(staging[next], gs_texrender_get_texture(capture));
        if (staged_valid) {
            uint8_t *data = nullptr;
            uint32_t stride = 0;
            if (gs_stagesurface_map(staging[staged], &data, &stride)) {
                if (stride >= width * 4) {
                    const std::lock_guard lock(mutex);
                    if (stride == width * 4)
                        std::memcpy(queued.data(), data, 4 * pixels);
                    else
                        for (size_t y = 0; y < height; ++y)
                            std::memcpy(queued.data() + y * width * 4, data + y * stride, width * 4);
                    pending_generation = generation;
                    pending = true;
                    wake.notify_one();
                }
                gs_stagesurface_unmap(staging[staged]);
            }
        }
        staged = next;
        staged_valid = true;
        return true;
    }

    void render()
    {
        auto *target = obs_filter_get_target(source);
        const auto cx = target ? obs_source_get_base_width(target) : 0;
        const auto cy = target ? obs_source_get_base_height(target) : 0;
        if (!cx || !cy) {
            obs_source_skip_video_filter(source);
            return;
        }
        if (target != last_target || cx != last_width || cy != last_height) {
            last_target = target;
            last_width = cx;
            last_height = cy;
            ++generation;
            staged_valid = have_mask = false;
            last_tick = 0;
        }
        bool running;
        bool upload_mask = false;
        {
            const std::lock_guard lock(mutex);
            running = !failed;
            if (failed) have_mask = false;
            if (ready && running && published_generation == generation) {
                upload_mask = !have_mask || published != upload;
                if (upload_mask) published.swap(upload);
                have_mask = true;
            }
            ready = false;
        }
        if (upload_mask)
            gs_texture_set_image(matte, upload.data(), width, false);
        const uint64_t tick = obs_get_video_frame_time();
        if (running && (!tick || tick != last_tick) && stage(target, cx, cy))
            last_tick = tick;

        if (!have_mask) {
            obs_source_skip_video_filter(source);
            return;
        }
        if (!obs_source_process_filter_begin(source, GS_RGBA, OBS_NO_DIRECT_RENDERING))
            return;
        gs_effect_set_texture(matte_parameter, matte);
        gs_blend_state_push();
        gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
        obs_source_process_filter_tech_end(source, effect, cx, cy, "Mask");
        gs_blend_state_pop();
    }

    obs_source_t *source;
    gs_effect_t *effect = nullptr;
    gs_eparam_t *matte_parameter = nullptr;
    gs_texrender_t *capture = nullptr;
    gs_texture_t *matte = nullptr;
    std::array<gs_stagesurf_t *, 2> staging{};
    unsigned staged = 0;
    bool staged_valid = false, have_mask = false;
    obs_source_t *last_target = nullptr;
    uint32_t last_width = 0, last_height = 0;
    uint64_t last_tick = 0, generation = 0;
    Bytes upload = Bytes(pixels);

    std::mutex mutex;
    std::condition_variable wake;
    Bytes queued = Bytes(4 * pixels), published = Bytes(pixels);
    uint64_t pending_generation = 0, published_generation = 0;
    bool stopping = false, failed = false, pending = false, ready = false;
    std::thread worker;
};

void *create(obs_data_t *, obs_source_t *source)
{
    try {
        auto filter = std::make_unique<Filter>(source);
        filter->init();
        return filter.release();
    } catch (const std::exception &error) {
        blog(LOG_ERROR, "[obs-ppmatting-xdna] %s", error.what());
        return nullptr;
    }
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
    info.video_render = [](void *data, gs_effect_t *) { static_cast<Filter *>(data)->render(); };
    obs_register_source(&info);
    blog(LOG_INFO, "[obs-ppmatting-xdna] Registered PP-MattingV2 filter");
    return true;
}
