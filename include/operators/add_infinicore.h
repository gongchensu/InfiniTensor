#pragma once
#include "core/operator.h"
#include <infiniop/ops/add.h>

namespace infini {
/**
 * @brief Add operator using InfiniCore backend.
 * This is a binary element-wise addition operator.
 *
 */
class AddInfinicoreObj : public OperatorObj {
  public:
    /**
     * @brief Construct a new AddInfinicore object.
     * @param graph The computation graph that this operator belongs to.
     * @param A The first input tensor.
     * @param B The second input tensor.
     * @param C The output tensor.
     */
    AddInfinicoreObj(GraphObj *graph, Tensor A, Tensor B, Tensor C);
    OP_CLONE(AddInfinicoreObj);

    std::string toString() const override;
    ~AddInfinicoreObj() override {
        if (infiniOpDesc) {
            try {
                CHECK_INFINI_ERROR(infiniopDestroyAddDescriptor(
                    (infiniopAddDescriptor_t)infiniOpDesc));
            } catch (const std::exception &e) {
                std::cerr << "Error in ~AddInfinicoreObj: " << e.what() << std::endl;
            }
        }
    }

    void createOpDesc() override;
    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;

    int numInputs() const override { return 2; }
    int numOutputs() const override { return 1; }

  private:
    vector<int> getWorkloadVector() const override;
    vector<int> getOpAttrVector() const override;
};

} // namespace infini
