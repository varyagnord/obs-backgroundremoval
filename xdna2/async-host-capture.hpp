#pragma once

#include <obs-module.h>
#include "shared-input.hpp"

#include <atomic>
#include <cstring>
#include <limits>
#include <string_view>

class AsyncHostCapture {
public:
    // The worker can keep the last inferred frame and the current frame while OBS
    // has one frame queued and writes the next frame.
    static constexpr int slot_count = 4;

private:
    struct Slot {
        std::atomic<bool> reserved{false};
        const uint8_t *mapped = nullptr;
    };

    struct State {
        std::array<Slot, slot_count> slots{};
        EGLDisplay display = EGL_NO_DISPLAY;
        PFNEGLCREATESYNCKHRPROC create_sync = nullptr;
        PFNEGLDESTROYSYNCKHRPROC destroy_sync = nullptr;
        PFNEGLCLIENTWAITSYNCKHRPROC client_wait = nullptr;
        PFNEGLDUPNATIVEFENCEFDANDROIDPROC duplicate_fd = nullptr;
        std::atomic<bool> use_fd_wait{false};
    };

public:
    class Pin {
    public:
        Pin() = default;
        Pin(Pin &&) noexcept = default;
        Pin &operator=(Pin &&other) noexcept
        {
            if (this != &other) {
                release();
                state = std::move(other.state);
                index = other.index;
            }
            return *this;
        }
        ~Pin() { release(); }
        explicit operator bool() const noexcept { return bool(state); }
        const uint8_t *data() const noexcept { return state ? state->slots[index].mapped : nullptr; }

    private:
        friend class AsyncHostCapture;
        Pin(const std::shared_ptr<State> &owner, int slot) : state(owner), index(slot) {}
        void release() noexcept
        {
            if (state)
                state->slots[index].reserved.store(false, std::memory_order_release);
        }
        std::shared_ptr<State> state;
        int index = 0;
    };

    class Fence {
    public:
        Fence() = default;
        Fence(Fence &&other) noexcept { *this = std::move(other); }
        Fence &operator=(Fence &&other) noexcept
        {
            if (this != &other) {
                release();
                state = std::move(other.state);
                sync = std::exchange(other.sync, EGL_NO_SYNC_KHR);
                exportable = other.exportable;
            }
            return *this;
        }
        ~Fence() { release(); }

        void wait() const
        {
            if (!sync)
                throw std::runtime_error("Missing OpenGL capture fence");
            if (state->client_wait && (!exportable || !state->use_fd_wait.load(std::memory_order_relaxed))) {
                // The producer flushed the fence in the OBS graphics context. The
                // CPU worker needs no current graphics context for an EGL client wait.
                const EGLint status = state->client_wait(state->display, sync, 0, 1'000'000'000);
                if (status == EGL_CONDITION_SATISFIED_KHR) return;
                if (status == EGL_TIMEOUT_EXPIRED_KHR)
                    throw std::runtime_error("The OpenGL capture fence did not signal within one second");
                if (!exportable)
                    throw std::runtime_error("Could not wait for the OpenGL capture fence");
            }

            // Preserve the known native-fd path for drivers that reject a direct
            // client wait. Usually neither a duplicated fd nor a poll is necessary.
            if (!exportable)
                throw std::runtime_error("Could not export the OpenGL capture fence");
            SharedFence fallback(state->duplicate_fd(state->display, sync));
            if (!fallback.valid())
                throw std::runtime_error("Could not export the OpenGL capture fence");
            fallback.wait();
            state->use_fd_wait.store(true, std::memory_order_relaxed);
        }

    private:
        friend class AsyncHostCapture;
        Fence(const std::shared_ptr<State> &owner, EGLSyncKHR handle, bool native)
            : state(owner), sync(handle), exportable(native) {}
        void release() noexcept
        {
            if (sync)
                state->destroy_sync(state->display, sync);
        }
        std::shared_ptr<State> state;
        EGLSyncKHR sync = EGL_NO_SYNC_KHR;
        bool exportable = false;
    };

    explicit AsyncHostCapture(std::size_t bytes) : size(static_cast<GLsizei>(bytes))
    {
        if (!bytes || bytes > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max()))
            throw std::runtime_error("Invalid OpenGL capture buffer size");
        state->display = eglGetCurrentDisplay();
        if (gs_get_device_type() != GS_DEVICE_OPENGL || state->display == EGL_NO_DISPLAY)
            throw std::runtime_error("Persistent capture requires the OBS OpenGL EGL context");
        GLint major = 0, minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &major);
        glGetIntegerv(GL_MINOR_VERSION, &minor);
        if (major < 4 || (major == 4 && minor < 5))
            throw std::runtime_error("Persistent capture requires OpenGL 4.5");
        const char *extensions = eglQueryString(state->display, EGL_EXTENSIONS);
        const auto supports = [list = std::string_view(extensions ? extensions : "")](std::string_view name) {
            const auto offset = list.find(name);
            return offset != list.npos && (!offset || list[offset - 1] == ' ') &&
                   (offset + name.size() == list.size() || list[offset + name.size()] == ' ');
        };
        plain_fence = supports("EGL_KHR_fence_sync");
        state->create_sync = reinterpret_cast<PFNEGLCREATESYNCKHRPROC>(eglGetProcAddress("eglCreateSyncKHR"));
        state->destroy_sync = reinterpret_cast<PFNEGLDESTROYSYNCKHRPROC>(eglGetProcAddress("eglDestroySyncKHR"));
        state->client_wait = reinterpret_cast<PFNEGLCLIENTWAITSYNCKHRPROC>(eglGetProcAddress("eglClientWaitSyncKHR"));
        if (supports("EGL_ANDROID_native_fence_sync"))
            state->duplicate_fd = reinterpret_cast<PFNEGLDUPNATIVEFENCEFDANDROIDPROC>(eglGetProcAddress("eglDupNativeFenceFDANDROID"));
        native_fence = state->duplicate_fd != nullptr;
        if (!state->create_sync || !state->destroy_sync || (!native_fence && !(plain_fence && state->client_wait)))
            throw std::runtime_error("Persistent capture requires EGL fences");
    }

    void open()
    {
        constexpr GLbitfield flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
        glCreateBuffers(slot_count, buffers.data());
        for (int index = 0; index < slot_count; ++index) {
            glNamedBufferStorage(buffers[index], size, nullptr, flags | GL_CLIENT_STORAGE_BIT);
            auto &slot = state->slots[index];
            slot.mapped = static_cast<const uint8_t *>(glMapNamedBufferRange(buffers[index], 0, size, flags));
            if (!slot.mapped)
                throw std::runtime_error("Could not map an OpenGL capture buffer");
        }
    }

    ~AsyncHostCapture()
    {
        // The GL owner destroys the pool after the worker joins. The driver
        // retires any outstanding GPU writes and implicitly unmaps on deletion.
        // A dropped queue entry can still release its pin bookkeeping afterwards.
        for (auto &slot : state->slots) slot.mapped = nullptr;
        glDeleteBuffers(slot_count, buffers.data());
    }

    AsyncHostCapture(const AsyncHostCapture &) = delete;
    AsyncHostCapture &operator=(const AsyncHostCapture &) = delete;

    Pin try_acquire() const noexcept
    {
        for (int index = 0; index < slot_count; ++index) {
            bool expected = false;
            if (state->slots[index].reserved.compare_exchange_strong(expected, true, std::memory_order_acquire))
                return Pin(state, index);
        }
        return {};
    }

    Fence submit(gs_texture_t *texture, const Pin &pin)
    {
        if (pin.state != state || !pin.data() || !texture)
            throw std::runtime_error("Invalid capture texture or pin");
        const auto *name = static_cast<const GLuint *>(gs_texture_get_obj(texture));
        if (!name || !*name)
            throw std::runtime_error("OBS did not return an OpenGL capture texture");
        GLint previous = 0, row_length = 0, skip_rows = 0, skip_pixels = 0, alignment = 4;
        glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &previous);
        glGetIntegerv(GL_PACK_ROW_LENGTH, &row_length);
        glGetIntegerv(GL_PACK_SKIP_ROWS, &skip_rows);
        glGetIntegerv(GL_PACK_SKIP_PIXELS, &skip_pixels);
        // Any supported alignment works for an even-width RGBA8 row.
        if (gs_texture_get_width(texture) % 2) glGetIntegerv(GL_PACK_ALIGNMENT, &alignment);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, buffers[pin.index]);
        if (row_length) glPixelStorei(GL_PACK_ROW_LENGTH, 0);
        if (skip_rows) glPixelStorei(GL_PACK_SKIP_ROWS, 0);
        if (skip_pixels) glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
        if (alignment > 4) glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glGetTextureImage(*name, 0, GL_RGBA, GL_UNSIGNED_BYTE, size, nullptr);
        const auto status = glGetError();
        if (alignment > 4) glPixelStorei(GL_PACK_ALIGNMENT, alignment);
        if (skip_pixels) glPixelStorei(GL_PACK_SKIP_PIXELS, skip_pixels);
        if (skip_rows) glPixelStorei(GL_PACK_SKIP_ROWS, skip_rows);
        if (row_length) glPixelStorei(GL_PACK_ROW_LENGTH, row_length);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(previous));
        if (status != GL_NO_ERROR)
            throw std::runtime_error("Could not copy the OBS texture into an OpenGL capture buffer");

        EGLSyncKHR sync = EGL_NO_SYNC_KHR;
        if (native_fence) {
            sync = state->create_sync(state->display, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
            if (!sync) native_fence = false;
        }
        if (!sync && plain_fence && state->client_wait)
            sync = state->create_sync(state->display, EGL_SYNC_FENCE_KHR, nullptr);
        if (!sync)
            throw std::runtime_error("Could not fence the OpenGL capture buffer");
        glFlush();
        return Fence(state, sync, native_fence);
    }

    void verify(gs_texture_t *texture, const Pin &pin, const Fence &fence, uint32_t width, uint32_t height) const
    {
        if (pin.state != state || !pin.data() || !texture || !width || !height ||
            static_cast<uint64_t>(width) * height != static_cast<uint32_t>(size) / 4 ||
            size % 4 || gs_texture_get_width(texture) != width || gs_texture_get_height(texture) != height)
            throw std::runtime_error("Unexpected OpenGL capture dimensions");

        fence.wait();
        std::unique_ptr<gs_stagesurf_t, decltype(&gs_stagesurface_destroy)> staging(
            gs_stagesurface_create(width, height, GS_RGBA), gs_stagesurface_destroy);
        if (!staging)
            throw std::runtime_error("Could not create the reference OBS staging surface");
        gs_stage_texture(staging.get(), texture);
        uint8_t *reference = nullptr;
        uint32_t stride = 0;
        if (!gs_stagesurface_map(staging.get(), &reference, &stride))
            throw std::runtime_error("Could not read the reference OBS staging surface");
        const auto row_bytes = std::size_t(width) * 4;
        bool matches = reference && stride >= row_bytes;
        for (std::size_t row = 0; matches && row < height; ++row)
            matches = std::memcmp(pin.data() + row * row_bytes, reference + row * stride, row_bytes) == 0;
        gs_stagesurface_unmap(staging.get());
        if (!matches)
            throw std::runtime_error("OpenGL capture differs from the OBS staging surface");
    }

private:
    const GLsizei size;
    const std::shared_ptr<State> state = std::make_shared<State>();
    std::array<GLuint, slot_count> buffers{};
    bool plain_fence = false;
    bool native_fence = false;
};
