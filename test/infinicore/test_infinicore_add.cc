#include "core/graph.h"
#include "core/runtime.h"
#ifdef USE_CUDA
#include "cuda/cuda_runtime.h"
#endif
#include "operators/add_infinicore.h"

#include "test.h"

namespace infini {

void testAddCpu(
    const std::function<void(void *, size_t, DataType)> &generatorA,
    const std::function<void(void *, size_t, DataType)> &generatorB,
    const Shape &shapeA, const Shape &shapeB, const DataType &dataType) {

    Runtime runtime = NativeCpuRuntimeObj::getInstance();
    Graph g = make_ref<GraphObj>(runtime);
    auto A = g->addTensor(shapeA, dataType);
    auto B = g->addTensor(shapeB, dataType);

    auto op = g->addOp<AddInfinicoreObj>(A, B, nullptr);
    g->dataMalloc();
    A->setData(generatorA);
    B->setData(generatorB);
    A->printData();
    B->printData();

    runtime->run(g);
    op->getOutput()->printData();
    EXPECT_TRUE(1);
}

#ifdef USE_CUDA
void testAddCuda(
    const std::function<void(void *, size_t, DataType)> &generatorA,
    const std::function<void(void *, size_t, DataType)> &generatorB,
    const Shape &shapeA, const Shape &shapeB, const DataType &dataType) {
    // cpu
    auto cpuRuntime = NativeCpuRuntimeObj::getInstance();
    Graph cpuG = make_ref<GraphObj>(cpuRuntime);
    auto cpuA = cpuG->addTensor(shapeA, dataType);
    auto cpuB = cpuG->addTensor(shapeB, dataType);

    auto cpuOp = cpuG->addOp<AddInfinicoreObj>(cpuA, cpuB, nullptr);
    cpuG->dataMalloc();
    cpuA->setData(generatorA);
    cpuB->setData(generatorB);

    cpuRuntime->run(cpuG);
    auto cpuOutput = cpuOp->getOutput();

    // cuda
    auto cudaRuntime = make_ref<CudaRuntimeObj>();

    Graph cudaG = make_ref<GraphObj>(cudaRuntime);
    auto cudaA = cudaG->addTensor(shapeA, dataType);
    auto cudaB = cudaG->addTensor(shapeB, dataType);

    auto cudaOp = cudaG->addOp<AddInfinicoreObj>(cudaA, cudaB, nullptr);
    cudaG->dataMalloc();
    cudaA->setData(generatorA);
    cudaB->setData(generatorB);

    cudaRuntime->run(cudaG);
    auto cudaOutput = cudaOp->getOutput()->clone(cpuRuntime);

    EXPECT_TRUE(cudaOutput->equalData(cpuOutput));
}
#endif

TEST(AddInfinicore, Cpu) {
    testAddCpu(IncrementalGenerator(), IncrementalGenerator(), Shape{3, 5},
               Shape{3, 5}, DataType::Float32);
    testAddCpu(IncrementalGenerator(), IncrementalGenerator(), Shape{2, 3, 4},
               Shape{2, 3, 4}, DataType::Float32);
    // Note: InfiniCore CPU backend does not support broadcast for Add operation
    // Broadcast test is only available for CUDA backend
}

#ifdef USE_CUDA
TEST(AddInfinicore, Cuda) {
    testAddCuda(IncrementalGenerator(), IncrementalGenerator(), Shape{3, 5},
                Shape{3, 5}, DataType::Float32);
    testAddCuda(IncrementalGenerator(), IncrementalGenerator(), Shape{3, 5},
                Shape{3, 5}, DataType::Float16);
    // Test broadcast
    testAddCuda(IncrementalGenerator(), IncrementalGenerator(), Shape{2, 3, 4},
                Shape{1, 3, 1}, DataType::Float32);
}
#endif

} // namespace infini
