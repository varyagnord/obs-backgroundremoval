#include "spatial-op.hpp"
#include "../activation-sparsity/pointwise-op.hpp"

int main(int argc, char **argv)
{
    if (argc != 4)
        return 2;
    ov::Core core;
    auto model = core.read_model(argv[1]);
    const std::string_view variant(argv[3]);
    if (variant.starts_with("combined") && !sparse_pointwise::fuse(model, true, false, false, true, true))
        return 1;
    if ((variant == "stem" || variant.ends_with("both")) && !sparse_spatial::fuse(model, true))
        return 1;
    if ((variant == "late" || variant.ends_with("late") || variant.ends_with("both")) &&
        !sparse_spatial::fuse(model, false))
        return 1;
    ov::serialize(model, std::string(argv[2]) + ".xml", std::string(argv[2]) + ".bin");
}
