#pragma once

#include "cache-loader.hpp"
#include <mutex>

namespace sparse_cache {
class SharedBlob {
public:
    ov::CompiledModel import(ov::Core &core, const std::filesystem::path &model,
                             const std::filesystem::path &weights, const ov::AnyMap &properties)
    {
        auto snapshot = get(core, model, weights);
        if (!snapshot) return load(core, model, weights, properties);
        return core.import_model(snapshot, "CPU", properties);
    }

private:
    ov::Tensor get(ov::Core &core, const std::filesystem::path &model, const std::filesystem::path &weights)
    {
        std::lock_guard lock(mutex);
        if (blob) return blob;
        using Prepare = void (*)(ov::Tensor *, ov::Core *, const std::filesystem::path *, const std::filesystem::path *);
        const auto path = model.parent_path() / "ppmatting-sparse-cache.so";
        const std::unique_ptr<void, CloseHelper> helper(::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL));
        if (!helper) return {};
        const auto prepare = reinterpret_cast<Prepare>(::dlsym(helper.get(), "ppmatting_prepare_sparse"));
        if (!prepare) return {};
        prepare(&blob, &core, &model, &weights);
        return blob;
    }

    std::mutex mutex;
    ov::Tensor blob;
};
}
