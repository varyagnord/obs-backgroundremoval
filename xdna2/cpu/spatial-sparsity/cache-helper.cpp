#include "cache.hpp"

extern "C" [[gnu::visibility("default")]] void ppmatting_import_sparse(
    ov::CompiledModel *result, ov::Core *core, const std::filesystem::path *model,
    const std::filesystem::path *weights, const ov::AnyMap *properties)
{
    *result = sparse_cache::open(*core, *model, *weights, *properties);
}

#ifdef PP_SPARSE_SHARE_BLOB
extern "C" [[gnu::visibility("default")]] void ppmatting_prepare_sparse(
    ov::Tensor *result, ov::Core *core, const std::filesystem::path *model,
    const std::filesystem::path *weights)
{
    sparse_cache::StartupTrace trace;
    *result = sparse_cache::prepare(*core, *model, *weights, trace);
}
#endif
