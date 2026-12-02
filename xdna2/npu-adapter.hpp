#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" {
void *ppmatting_obs_open(const char *, const char *);
void *ppmatting_obs_open_shared(const char *, const char *, const int *);
void *ppmatting_obs_open_shared_pairs(const char *, const char *, const int *);
void ppmatting_obs_close(void *);
bool ppmatting_obs_run_rgba(void *, const uint8_t *, uint8_t *);
int ppmatting_obs_run_shared(void *, unsigned, int, uint8_t *);
int ppmatting_obs_shared_changed(void *, unsigned);
bool ppmatting_obs_attach_shared(void *, const int *);
bool ppmatting_obs_attach_shared_pairs(void *, const int *);
bool ppmatting_obs_detach_shared(void *, unsigned);
bool ppmatting_obs_supports_pair(const void *);
bool ppmatting_obs_enable_pair(void *);
bool ppmatting_obs_supports_triplet(const void *);
bool ppmatting_obs_enable_triplet(void *);
bool ppmatting_obs_run_shared_triplet(void *, const std::array<unsigned, 3> *,
                                     const std::array<uint8_t *, 3> *);
std::size_t ppmatting_obs_release_idle_pair(void *);
std::size_t ppmatting_obs_release_idle_triplet(void *);
bool ppmatting_obs_run_shared_pair(void *, unsigned, unsigned, uint8_t *, uint8_t *);
}

class NpuAdapter {
    struct CloseLibrary {
        void operator()(void *library) const { dlclose(library); }
    };
    const std::unique_ptr<void, CloseLibrary> library;

    template <class Function>
    Function resolve(const char *name) const
    {
        const auto address = dlsym(library.get(), name);
        if (!address)
            throw std::runtime_error(std::string("Missing XRT adapter function ") + name);
        return reinterpret_cast<Function>(address);
    }

public:
    static bool available()
    {
        std::error_code error;
        std::filesystem::directory_iterator entry("/sys/class/accel", error), end;
        while (!error && entry != end) {
            std::error_code driver_error;
            const auto driver = std::filesystem::read_symlink(entry->path() / "device/driver", driver_error);
            if (!driver_error && driver.filename() == "amdxdna")
                return true;
            entry.increment(error);
        }
        return false;
    }

    static const NpuAdapter &load(const std::string &path)
    {
        static const NpuAdapter adapter(path);
        return adapter;
    }

    using Model = std::unique_ptr<void, decltype(&ppmatting_obs_close)>;

#define PP_XRT_FUNCTION(name) \
    const decltype(&ppmatting_obs_##name) name = resolve<decltype(name)>("ppmatting_obs_" #name)
    PP_XRT_FUNCTION(open);
    PP_XRT_FUNCTION(open_shared);
    PP_XRT_FUNCTION(open_shared_pairs);
    PP_XRT_FUNCTION(close);
    PP_XRT_FUNCTION(run_rgba);
    PP_XRT_FUNCTION(run_shared);
    PP_XRT_FUNCTION(shared_changed);
    PP_XRT_FUNCTION(attach_shared);
    PP_XRT_FUNCTION(attach_shared_pairs);
    PP_XRT_FUNCTION(detach_shared);
    PP_XRT_FUNCTION(supports_pair);
    PP_XRT_FUNCTION(enable_pair);
    PP_XRT_FUNCTION(supports_triplet);
    PP_XRT_FUNCTION(enable_triplet);
    PP_XRT_FUNCTION(run_shared_triplet);
    PP_XRT_FUNCTION(release_idle_pair);
    PP_XRT_FUNCTION(release_idle_triplet);
    PP_XRT_FUNCTION(run_shared_pair);
#undef PP_XRT_FUNCTION

private:
    static void *open_library(const std::string &path)
    {
        if (auto *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL))
            return handle;
        throw std::runtime_error(dlerror());
    }

    explicit NpuAdapter(const std::string &path) : library(open_library(path)) {}
};
