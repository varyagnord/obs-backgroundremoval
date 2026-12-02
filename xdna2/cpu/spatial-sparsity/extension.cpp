#include "spatial-op.hpp"
#include "../activation-sparsity/pointwise-op.hpp"

OPENVINO_CREATE_EXTENSIONS(std::vector<ov::Extension::Ptr>({
    std::make_shared<ov::OpExtension<sparse_spatial::Spatial>>(),
    std::make_shared<ov::OpExtension<sparse_pointwise::Pointwise>>(),
    std::make_shared<ov::OpExtension<sparse_pointwise::Pool>>()
}))
