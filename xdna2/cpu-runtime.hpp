#pragma once

#include <cstddef>
#include <cstdint>

// The bundled OpenVINO AVX2 backend emits FMA instructions in its JIT kernels.
inline bool ppmatting_openvino_cpu_supported()
{
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

extern "C" {
void *ppmatting_cpu_open(const char *model, int threads, std::size_t width, std::size_t height,
                         char *error, std::size_t error_size) noexcept;
void *ppmatting_cpu_open_v2(const char *model, int single_threads, int parallel_threads,
                            std::size_t width, std::size_t height, char *error, std::size_t error_size) noexcept;
void *ppmatting_cpu_open_v3(const char *model, int single_threads, int parallel_threads, bool start_paced,
                            std::size_t width, std::size_t height, char *error, std::size_t error_size) noexcept;
void *ppmatting_cpu_open_v4(const char *model, int single_threads, int parallel_threads, bool start_paced,
                            std::size_t width, std::size_t height, char *error, std::size_t error_size) noexcept;
// A handle is run by a single worker. Frame buffers remain valid until the call returns.
bool ppmatting_cpu_run(void *model, float *rgb, float *alpha, char *error, std::size_t error_size) noexcept;
bool ppmatting_cpu_run_v2(void *model, float *rgb, float *alpha, bool paced_camera, int *threads,
                          char *error, std::size_t error_size) noexcept;
// Only handles opened with v4 can produce R8. On success, written_r8 selects the output buffer.
bool ppmatting_cpu_run_v3(void *model, float *rgb, float *alpha, uint8_t *r8, bool paced_camera,
                          int *threads, bool *written_r8, char *error, std::size_t error_size) noexcept;
// Zero until the first completed inference, then the stream count used for the last completed frame.
int ppmatting_cpu_streams(void *model) noexcept;
void ppmatting_cpu_close(void *model) noexcept;
}
