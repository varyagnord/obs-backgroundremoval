#pragma once

#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <openvino/openvino.hpp>
#include <stdexcept>

namespace sparse_cache {

using Import = void (*)(ov::CompiledModel *, ov::Core *, const std::filesystem::path *,
                        const std::filesystem::path *, const ov::AnyMap *);

struct CloseHelper {
    void operator()(void *handle) const noexcept { ::dlclose(handle); }
};

inline ov::CompiledModel load(ov::Core &core, const std::filesystem::path &model,
                              const std::filesystem::path &weights, const ov::AnyMap &properties)
{
    const auto path = model.parent_path() / "ppmatting-sparse-cache.so";
    const std::unique_ptr<void, CloseHelper> helper(::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!helper)
        throw std::runtime_error("Optional sparse cache helper is unavailable");
    const auto import = reinterpret_cast<Import>(::dlsym(helper.get(), "ppmatting_import_sparse"));
    if (!import)
        throw std::runtime_error("Optional sparse cache helper has an incompatible ABI");
    ov::CompiledModel result;
    import(&result, &core, &model, &weights, &properties);
    return result;
}

} // namespace sparse_cache
