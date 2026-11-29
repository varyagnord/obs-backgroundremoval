#pragma once

#include "npu/native-head/shared_input_layout.hpp"

#include <amdgpu.h>
#include <amdgpu_drm.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES 1
#include <GL/gl.h>
#include <GL/glext.h>
#include <drm_fourcc.h>
#include <fcntl.h>
#include <gbm.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

class SharedFence {
public:
    explicit SharedFence(int fd = -1) : fd(fd) {}
    SharedFence(SharedFence &&other) noexcept : fd(std::exchange(other.fd, -1)) {}
    SharedFence &operator=(SharedFence &&other) noexcept
    {
        if (this != &other) {
            reset();
            fd = std::exchange(other.fd, -1);
        }
        return *this;
    }
    ~SharedFence() { reset(); }
    void reset() { if (fd >= 0) close(std::exchange(fd, -1)); }
    bool valid() const { return fd >= 0; }
    SharedFence duplicate() const
    {
        const auto copy = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        if (copy < 0) throw std::runtime_error("Could not retain the OBS input fence");
        return SharedFence(copy);
    }
    void wait() const
    {
        pollfd fence{fd, POLLIN, 0};
        int status;
        do { status = poll(&fence, 1, 1000); } while (status < 0 && errno == EINTR);
        if (status != 1 || !(fence.revents & POLLIN) || (fence.revents & (POLLERR | POLLNVAL)))
            throw std::runtime_error("The input texture fence did not signal");
    }
private:
    int fd;
};

class SharedInputTextures {
public:
    static constexpr int slot_count = shared_input_layout::PairSlots;
    SharedInputTextures() = default;
    SharedInputTextures(const SharedInputTextures &) = delete;
    SharedInputTextures &operator=(const SharedInputTextures &) = delete;

    void open(std::size_t count = shared_input_layout::Slots, bool create_snapshots = true)
    {
        if (count != shared_input_layout::Slots && count != shared_input_layout::PairSlots)
            throw std::runtime_error("Invalid shared input slot count");
        if (gs_get_device_type() != GS_DEVICE_OPENGL || (display = eglGetCurrentDisplay()) == EGL_NO_DISPLAY)
            throw std::runtime_error("Shared NPU input requires the OBS OpenGL EGL context");
        const auto query_display = procedure<PFNEGLQUERYDISPLAYATTRIBEXTPROC>("eglQueryDisplayAttribEXT");
        const auto query_device = procedure<PFNEGLQUERYDEVICESTRINGEXTPROC>("eglQueryDeviceStringEXT");
        EGLAttrib device = 0;
        if (!query_display(display, EGL_DEVICE_EXT, &device))
            throw std::runtime_error("Could not identify the EGL graphics device");
        const auto *path = query_device(reinterpret_cast<EGLDeviceEXT>(device), EGL_DRM_RENDER_NODE_FILE_EXT);
        render_node = RenderNode::open(path);
        import_texture = procedure<ImportTexture>("glEGLImageTargetTexture2DOES");
        create_sync = procedure<PFNEGLCREATESYNCKHRPROC>("eglCreateSyncKHR");
        destroy_sync = procedure<PFNEGLDESTROYSYNCKHRPROC>("eglDestroySyncKHR");
        duplicate_fence = procedure<PFNEGLDUPNATIVEFENCEFDANDROIDPROC>("eglDupNativeFenceFDANDROID");

        GlState preserve;
        for (std::size_t index = 0; index < count; ++index) open(slots[index]);
        glGenVertexArrays(1, &vertices);
        glGenSamplers(1, &sampler);
        glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glSamplerParameteri(sampler, GL_TEXTURE_SRGB_DECODE_EXT, GL_SKIP_DECODE_EXT);
        program = glCreateProgram();
        attach(GL_VERTEX_SHADER, vertex);
        const std::string shader = std::string("#version 430 core\n")
            + "#define INPUT_WIDTH " + std::to_string(model_layout::Width) + '\n'
            + "#define INPUT_HEIGHT " + std::to_string(input_rows) + '\n'
            + "#define INPUT_ROW_WORDS " + std::to_string(row_words) + '\n'
            + "#define INPUT_START " + std::to_string(start) + '\n'
            + "#define TEXTURE_WIDTH " + std::to_string(texture_width) + '\n'
            + "#define ROWS_PER_COMPARISON " + std::to_string(shared_input_layout::RowsPerComparison) + '\n'
            + "#define COMPACT_COMPARISON_TAG " + std::to_string(shared_input_layout::CompactComparisonTag) + '\n'
            + "#define MARKER_START " + std::to_string(marker_start) + '\n'
            + "#define MARKERS " + std::to_string(markers) + '\n' + fragment;
        attach(GL_FRAGMENT_SHADER, shader.c_str());
        glLinkProgram(program);
        GLint linked = GL_FALSE;
        glGetProgramiv(program, GL_LINK_STATUS, &linked);
        if (!linked) throw std::runtime_error("Could not link OBS input packing shaders");
        glUseProgram(program);
        compare = glGetUniformLocation(program, "compare_previous");
        if (compare < 0) throw std::runtime_error("Missing previous texture comparison uniform");
        const auto normalization = rgb_table();
        glUniform1uiv(glGetUniformLocation(program, "normalized"), normalization.size(), normalization.data());
        if (glGetError() != GL_NO_ERROR) throw std::runtime_error("Could not initialize OBS input packing");
        snapshots = create_snapshots;
        for (std::size_t index = 0; snapshots && index < count; ++index) {
            auto &slot = slots[index];
            glGenTextures(1, &slot.snapshot);
            glBindTexture(GL_TEXTURE_2D, slot.snapshot);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, model_layout::Width, input_rows);
            if (glGetError() != GL_NO_ERROR || !slot.snapshot) {
                clear_snapshots();
                break;
            }
        }
        auto ready = fence();
        ready.wait();
        input_count = count;
    }

    ~SharedInputTextures()
    {
        clear_snapshots();
        if (program) glDeleteProgram(program);
        if (vertices) glDeleteVertexArrays(1, &vertices);
        if (sampler) glDeleteSamplers(1, &sampler);
        for (auto &slot : slots) {
            if (slot.frame) glDeleteFramebuffers(1, &slot.frame);
            if (slot.texture) glDeleteTextures(1, &slot.texture);
            if (slot.fd >= 0) close(slot.fd);
            if (slot.buffer) gbm_bo_destroy(slot.buffer);
        }
    }

    std::array<int, slot_count> descriptors() const
    {
        std::array<int, slot_count> result{};
        for (std::size_t index = 0; index < slots.size(); ++index)
            result[index] = slots[index].fd;
        return result;
    }

    std::size_t count() const { return input_count; }
    bool has_snapshots() const { return snapshots; }

    SharedFence pack(gs_texture_t *source, unsigned slot, int previous)
    {
        const auto *texture = static_cast<const GLuint *>(gs_texture_get_obj(source));
        if (!texture || !*texture) throw std::runtime_error("OBS did not return an OpenGL capture texture");
        GlState preserve;
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, slots.at(slot).frame);
        glBindVertexArray(vertices);
        glUseProgram(program);
        glUniform1i(compare, previous < 0 ? 0 : snapshots ? 2 : 1);
        glBindTexture(GL_TEXTURE_2D, *texture);
        glBindSampler(0, sampler);
        const auto old_texture = previous >= 0
            ? (snapshots ? slots.at(previous).snapshot : slots.at(previous).texture)
            : 0;
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, old_texture ? old_texture : *texture);
        glBindSampler(1, sampler);
        glActiveTexture(GL_TEXTURE0);
        for (auto capability : GlState::capabilities) glDisable(capability);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glViewport(0, 0, texture_width, texture_height);
        glEnable(GL_SCISSOR_TEST);
        constexpr int first = start / texture_width;
        constexpr int end = (marker_start + markers + texture_width - 1) / texture_width;
        glScissor(0, first, texture_width, end - first);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        if (glGetError() != GL_NO_ERROR) throw std::runtime_error("OpenGL could not pack the OBS texture");
        auto ready = fence();
        if (snapshots) {
            glCopyImageSubData(*texture, GL_TEXTURE_2D, 0, 0, 0, 0,
                               slots.at(slot).snapshot, GL_TEXTURE_2D, 0, 0, 0, 0,
                               model_layout::Width, input_rows, 1);
            if (glGetError() != GL_NO_ERROR) clear_snapshots();
        }
        return ready;
    }

private:
    static constexpr int texture_width = 1024;
    static constexpr int pitch = texture_width * 4;
    static constexpr int input_rows = model_layout::Height;
    static constexpr int markers = shared_input_layout::ComparisonCount;
    static constexpr int marker_start = model_layout::Words[model_layout::Shared] / 2;
    // Keep enough space for bridges that read the original comparison region.
    static constexpr int legacy_markers = shared_input_layout::LegacyComparisonBytes / 4;
    static constexpr int texture_height = (marker_start + legacy_markers + texture_width - 1) / texture_width;
    static constexpr int row_words = model_layout::RgbRowStride / 2;
    static constexpr int start = (model_layout::RgbOffset + model_layout::RgbPadding *
        (model_layout::RgbRowStride + model_layout::RgbPixelStride)) / 2;
    static_assert(model_layout::RgbPixelStride == 4);

    struct Slot {
        GLuint snapshot = 0;
        gbm_bo *buffer = nullptr;
        int fd = -1;
        GLuint texture = 0, frame = 0;
    };

    struct GlState {
        static constexpr std::array<GLenum, 8> capabilities = {GL_BLEND, GL_CULL_FACE, GL_DEPTH_TEST,
            GL_DITHER, GL_FRAMEBUFFER_SRGB, GL_SCISSOR_TEST, GL_STENCIL_TEST, GL_RASTERIZER_DISCARD};
        GLint frame = 0, program = 0, vertices = 0, unit = 0;
        std::array<GLint, 2> textures{}, samplers{};
        std::array<GLint, 4> viewport{}, scissor{};
        std::array<GLboolean, 4> channels{};
        std::array<GLboolean, capabilities.size()> enabled{};

        GlState()
        {
            glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &frame);
            glGetIntegerv(GL_CURRENT_PROGRAM, &program);
            glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vertices);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &unit);
            for (unsigned i = 0; i < textures.size(); ++i) {
                glActiveTexture(GL_TEXTURE0 + i);
                glGetIntegerv(GL_TEXTURE_BINDING_2D, &textures[i]);
                glGetIntegerv(GL_SAMPLER_BINDING, &samplers[i]);
            }
            glActiveTexture(GL_TEXTURE0);
            glGetIntegerv(GL_VIEWPORT, viewport.data());
            glGetIntegerv(GL_SCISSOR_BOX, scissor.data());
            glGetBooleanv(GL_COLOR_WRITEMASK, channels.data());
            for (std::size_t i = 0; i < enabled.size(); ++i) enabled[i] = glIsEnabled(capabilities[i]);
        }

        ~GlState()
        {
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, frame);
            glUseProgram(program);
            glBindVertexArray(vertices);
            for (unsigned i = 0; i < textures.size(); ++i) {
                glActiveTexture(GL_TEXTURE0 + i);
                glBindTexture(GL_TEXTURE_2D, textures[i]);
                glBindSampler(i, samplers[i]);
            }
            glActiveTexture(unit);
            glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
            glScissor(scissor[0], scissor[1], scissor[2], scissor[3]);
            glColorMask(channels[0], channels[1], channels[2], channels[3]);
            for (std::size_t i = 0; i < enabled.size(); ++i)
                if (enabled[i]) glEnable(capabilities[i]);
                else glDisable(capabilities[i]);
        }
    };

    using ImportTexture = void (*)(GLenum, EGLImage);

    struct RenderNode {
        RenderNode() = default;
        RenderNode(const RenderNode &) = delete;
        RenderNode &operator=(const RenderNode &) = delete;

        ~RenderNode()
        {
            if (gbm) gbm_device_destroy(gbm);
            if (fd >= 0) close(fd);
        }

        static std::shared_ptr<const RenderNode> open(const char *path)
        {
            auto node = std::make_shared<RenderNode>();
            if (!path || (node->fd = ::open(path, O_RDWR | O_CLOEXEC)) < 0)
                throw std::runtime_error("Could not open the EGL render node");
            if (fstat(node->fd, &node->identity) != 0 || !S_ISCHR(node->identity.st_mode))
                throw std::runtime_error("Could not identify the EGL render node");
            if (auto existing = recent().lock(); existing &&
                existing->identity.st_dev == node->identity.st_dev &&
                existing->identity.st_ino == node->identity.st_ino &&
                existing->identity.st_rdev == node->identity.st_rdev)
                return existing;

            require_integrated_gpu(node->fd);
            node->gbm = gbm_create_device(node->fd);
            if (!node->gbm) throw std::runtime_error("Could not open the GBM device");
            recent() = node;
            return node;
        }

        void forget() const
        {
            if (recent().lock().get() == this)
                recent().reset();
        }

        struct stat identity{};
        gbm_device *gbm = nullptr;
        int fd = -1;

    private:
        static std::weak_ptr<const RenderNode> &recent()
        {
            // These calls run under the OBS graphics lock. Filters keep the device alive.
            static std::weak_ptr<const RenderNode> cached;
            return cached;
        }
    };

    EGLDisplay display = EGL_NO_DISPLAY;
    std::shared_ptr<const RenderNode> render_node;
    std::array<Slot, slot_count> slots;
    std::size_t input_count = 0;
    bool snapshots = false;
    GLuint vertices = 0, sampler = 0, program = 0;
    GLint compare = -1;
    ImportTexture import_texture = nullptr;
    PFNEGLCREATESYNCKHRPROC create_sync = nullptr;
    PFNEGLDESTROYSYNCKHRPROC destroy_sync = nullptr;
    PFNEGLDUPNATIVEFENCEFDANDROIDPROC duplicate_fence = nullptr;

    void clear_snapshots()
    {
        snapshots = false;
        for (auto &slot : slots) {
            if (slot.snapshot) glDeleteTextures(1, &slot.snapshot);
            slot.snapshot = 0;
        }
    }

    template<class Proc>
    static Proc procedure(const char *name)
    {
        const auto function = reinterpret_cast<Proc>(eglGetProcAddress(name));
        if (!function) throw std::runtime_error(std::string("EGL procedure is missing: ") + name);
        return function;
    }

    static void require_integrated_gpu(int node)
    {
        amdgpu_device_handle adapter = nullptr;
        uint32_t major = 0, minor = 0;
        if (amdgpu_device_initialize(node, &major, &minor, &adapter) != 0)
            throw std::runtime_error("Shared NPU input requires an AMDGPU render node");
        amdgpu_gpu_info info{};
        const int status = amdgpu_query_gpu_info(adapter, &info);
        amdgpu_device_deinitialize(adapter);
        if (status != 0 || (info.ids_flags & AMDGPU_IDS_FLAGS_FUSION) == 0)
            throw std::runtime_error("Shared NPU input requires an integrated AMD GPU");
    }

    void open(Slot &slot) const
    {
        slot.buffer = gbm_bo_create(render_node->gbm, texture_width, texture_height, GBM_FORMAT_ABGR8888,
                                    GBM_BO_USE_LINEAR | GBM_BO_USE_RENDERING);
        if (!slot.buffer) {
            render_node->forget();
            throw std::runtime_error("Could not allocate a GBM input surface");
        }
        if (gbm_bo_get_stride(slot.buffer) != pitch || gbm_bo_get_offset(slot.buffer, 0))
            throw std::runtime_error("The GBM buffer layout does not fit the XDNA input");
        slot.fd = gbm_bo_get_fd(slot.buffer);
        if (slot.fd < 0) throw std::runtime_error("Could not export GBM input storage");
        const EGLAttrib attributes[] = {
            EGL_WIDTH, texture_width, EGL_HEIGHT, texture_height,
            EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_ABGR8888,
            EGL_DMA_BUF_PLANE0_FD_EXT, slot.fd, EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
            EGL_DMA_BUF_PLANE0_PITCH_EXT, pitch,
            EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT, 0, EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT, 0,
            EGL_NONE,
        };
        const auto image = eglCreateImage(display, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attributes);
        if (image == EGL_NO_IMAGE) throw std::runtime_error("OBS EGL could not import the GBM image");
        glGenTextures(1, &slot.texture);
        glBindTexture(GL_TEXTURE_2D, slot.texture);
        import_texture(GL_TEXTURE_2D, image);
        eglDestroyImage(display, image);
        glGenFramebuffers(1, &slot.frame);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, slot.frame);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, slot.texture, 0);
        if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            throw std::runtime_error("OBS OpenGL could not use the shared image as a target");
    }

    SharedFence fence() const
    {
        const EGLint attributes[] = {EGL_NONE};
        const auto sync = create_sync(display, EGL_SYNC_NATIVE_FENCE_ANDROID, attributes);
        if (sync == EGL_NO_SYNC_KHR) throw std::runtime_error("Could not fence the OBS input writes");
        glFlush();
        const auto fd = duplicate_fence(display, sync);
        destroy_sync(display, sync);
        if (fd < 0) throw std::runtime_error("Could not export the OBS input fence");
        return SharedFence(fd);
    }

    void attach(GLenum kind, const char *source) const
    {
        const auto shader = glCreateShader(kind);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);
        GLint compiled = GL_FALSE;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
        if (compiled) glAttachShader(program, shader);
        else {
            char message[1024]{};
            glGetShaderInfoLog(shader, sizeof(message), nullptr, message);
            glDeleteShader(shader);
            throw std::runtime_error(std::string("OBS input shader: ") + message);
        }
        glDeleteShader(shader);
    }

    static constexpr std::array<GLuint, 256> rgb_table()
    {
        std::array<GLuint, 256> result{};
        for (std::size_t i = 0; i < result.size(); ++i) {
            const float normalized = static_cast<float>(i) * (2.0f / 255.0f) - 1.0f;
            const auto bits = std::bit_cast<uint32_t>(normalized);
            result[i] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
        }
        return result;
    }

    static constexpr const char *vertex = R"GLSL(#version 430 core
void main() {
    const vec2 triangle[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    gl_Position = vec4(triangle[gl_VertexID], 0, 1);
}
)GLSL";

    static constexpr const char *fragment = R"GLSL(
layout(binding = 0) uniform sampler2D rgba;
layout(binding = 1) uniform sampler2D previous_input;
uniform uint normalized[256];
uniform int compare_previous;
layout(location = 0) out vec4 packed_bytes;

uvec3 sample_input(sampler2D input_texture, ivec2 at) {
    vec2 uv = (vec2(at) + 0.5) / vec2(INPUT_WIDTH, INPUT_HEIGHT);
    return uvec3(textureLod(input_texture, uv, 0.0).rgb * 255.0 + 0.5);
}

uvec4 bytes_for(uint lo, uint hi) {
    return uvec4(lo & 255u, lo >> 8, hi & 255u, hi >> 8);
}

uvec4 previous_at(int address) {
    ivec2 at = ivec2(address % TEXTURE_WIDTH, address / TEXTURE_WIDTH);
    return uvec4(texelFetch(previous_input, at, 0) * 255.0 + 0.5);
}

bool strip_changed(int strip) {
    if (compare_previous == 0) return true;
    int x = strip % INPUT_WIDTH, first = (strip / INPUT_WIDTH) * ROWS_PER_COMPARISON;
    for (int y = first; y < first + ROWS_PER_COMPARISON; ++y) {
        ivec2 position = ivec2(x, y);
        uvec3 rgb = sample_input(rgba, position);
        if (compare_previous == 2) {
            if (any(notEqual(rgb, sample_input(previous_input, position)))) return true;
            continue;
        }
        int address = INPUT_START + y * INPUT_ROW_WORDS + x * 2;
        if (any(notEqual(bytes_for(normalized[rgb.r], normalized[rgb.g]), previous_at(address))) ||
            any(notEqual(bytes_for(normalized[rgb.b], 0x3f80u), previous_at(address + 1))))
            return true;
    }
    return false;
}

void main() {
    int address = int(gl_FragCoord.y) * TEXTURE_WIDTH + int(gl_FragCoord.x);
    int marker = address - MARKER_START;
    if (marker >= 0 && marker < MARKERS) {
        float tag = marker == 0 ? (float(COMPACT_COMPARISON_TAG) / 255.0) : 0.0;
        packed_bytes = vec4(strip_changed(marker) ? (1.0 / 255.0) : 0.0, 0, 0, tag);
        return;
    }
    int pixel = address - INPUT_START;
    if (pixel < 0 || pixel >= INPUT_HEIGHT * INPUT_ROW_WORDS ||
        pixel % INPUT_ROW_WORDS >= INPUT_WIDTH * 2) discard;
    uvec3 rgb = sample_input(rgba, ivec2((pixel % INPUT_ROW_WORDS) / 2, pixel / INPUT_ROW_WORDS));
    bool second = (pixel & 1) != 0;
    uint lo = normalized[second ? rgb.b : rgb.r];
    uint hi = second ? 0x3f80u : normalized[rgb.g];
    packed_bytes = vec4(bytes_for(lo, hi)) / 255.0;
}
)GLSL";
};
