#include "operators/add_infinicore.h"
#include "utils/infinicore_utils.h"
#include "utils/operator_utils.h"

namespace infini {

AddInfinicoreObj::AddInfinicoreObj(GraphObj *graph, Tensor A, Tensor B, Tensor C)
    : OperatorObj(OpType::Add, TensorVec{A, B}, {C}) {
    IT_ASSERT(checkValid(graph));
}

string AddInfinicoreObj::toString() const {
    std::ostringstream os;
    os << "AddInfinicore[A=" << inputs[0]->getGuid() << ",B=" << inputs[1]->getGuid()
       << ",C=" << outputs[0]->getGuid() << "]";
    return os.str();
}

optional<vector<Shape>> AddInfinicoreObj::inferShape(const TensorVec &inputs) {
    const auto A = inputs[0], B = inputs[1];
    auto res = infer_broadcast(A->getDims(), B->getDims());
    return {{res}};
}

vector<int> AddInfinicoreObj::getWorkloadVector() const {
    vector<size_t> dims = outputs[0]->getDims();
    vector<int> ret(dims.begin(), dims.end());
    ret.emplace(ret.begin(), type.underlying());
    return ret;
}

vector<int> AddInfinicoreObj::getOpAttrVector() const {
    return {type.underlying()};
}

void AddInfinicoreObj::createOpDesc() {
    auto aShape = inputs[0]->getDims();
    auto bShape = inputs[1]->getDims();
    auto cShape = outputs[0]->getDims();
    auto cStride = outputs[0]->getStride();
    
    // For broadcast support, we need to expand input shapes to output shape
    // and adjust strides (set stride to 0 for broadcast dimensions)
    size_t ndim = cShape.size();
    Shape expandedAShape(ndim, 1);
    Shape expandedBShape(ndim, 1);
    Stride expandedAStride(ndim, 0);
    Stride expandedBStride(ndim, 0);
    
    // Expand aShape and aStride
    auto aRank = aShape.size();
    auto aStride = inputs[0]->getStride();
    for (size_t i = 0; i < ndim; ++i) {
        size_t aIdx = i + aRank - ndim;
        if (i < ndim - aRank) {
            // Leading dimensions: broadcast (shape=1, stride=0)
            expandedAShape[i] = 1;
            expandedAStride[i] = 0;
        } else {
            expandedAShape[i] = aShape[aIdx];
            if (cShape[i] == aShape[aIdx]) {
                // Same shape: use original stride
                expandedAStride[i] = aStride[aIdx];
            } else {
                // Broadcast dimension: stride = 0
                expandedAStride[i] = 0;
            }
        }
    }
    
    // Expand bShape and bStride
    auto bRank = bShape.size();
    auto bStride = inputs[1]->getStride();
    for (size_t i = 0; i < ndim; ++i) {
        size_t bIdx = i + bRank - ndim;
        if (i < ndim - bRank) {
            // Leading dimensions: broadcast (shape=1, stride=0)
            expandedBShape[i] = 1;
            expandedBStride[i] = 0;
        } else {
            expandedBShape[i] = bShape[bIdx];
            if (cShape[i] == bShape[bIdx]) {
                // Same shape: use original stride
                expandedBStride[i] = bStride[bIdx];
            } else {
                // Broadcast dimension: stride = 0
                expandedBStride[i] = 0;
            }
        }
    }
    
    infiniopTensorDescriptor_t cTensor, aTensor, bTensor;
    CHECK_INFINI_ERROR(infiniopCreateTensorDescriptor(
        &cTensor, cShape.size(), cShape.data(), cStride.data(),
        toInfiniDtype(outputs[0]->getDType())));
    CHECK_INFINI_ERROR(infiniopCreateTensorDescriptor(
        &aTensor, expandedAShape.size(), expandedAShape.data(), expandedAStride.data(),
        toInfiniDtype(inputs[0]->getDType())));
    CHECK_INFINI_ERROR(infiniopCreateTensorDescriptor(
        &bTensor, expandedBShape.size(), expandedBShape.data(), expandedBStride.data(),
        toInfiniDtype(inputs[1]->getDType())));
    infiniopHandle_t handle = nullptr;
    CHECK_INFINI_ERROR(infiniopCreateHandle(&handle));
    // create add op descriptor
    CHECK_INFINI_ERROR(infiniopCreateAddDescriptor(
        handle, (infiniopAddDescriptor_t *)&infiniOpDesc, cTensor, aTensor,
        bTensor));

    CHECK_INFINI_ERROR(infiniopDestroyTensorDescriptor(cTensor));
    CHECK_INFINI_ERROR(infiniopDestroyTensorDescriptor(aTensor));
    CHECK_INFINI_ERROR(infiniopDestroyTensorDescriptor(bTensor));
}

} // namespace infini
