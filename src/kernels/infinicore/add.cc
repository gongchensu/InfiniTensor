#include "operators/add_infinicore.h"
#include "core/kernel.h"
#include <typeinfo>

namespace infini {

class AddInfinicoreOp : public Kernel {
    void compute(const Operator &_op,
                 const RuntimeObj *context) const override {
        // Check if this is AddInfinicoreObj
        auto addInfinicoreOp = dynamic_cast<const AddInfinicoreObj *>(_op.get());
        if (!addInfinicoreOp) {
            IT_TODO_HALT_MSG("AddInfinicoreOp kernel can only handle AddInfinicoreObj. "
                            "Use AddInfinicoreObj instead of AddObj for InfiniCore backend.");
        }
        auto op = as<AddInfinicoreObj>(_op);
        op->createOpDesc();
        void *cData = (op->getOutput()->getRawDataPtr<void *>());
        void *const aData = (op->getInputs(0)->getRawDataPtr<void *>());
        void *const bData = (op->getInputs(1)->getRawDataPtr<void *>());
        size_t workspace_size = 0;
        CHECK_INFINI_ERROR(infiniopGetAddWorkspaceSize(
            (infiniopAddDescriptor_t)op->getInfiniOpDesc(), &workspace_size));
        void *workspace = context->getWorkspace(workspace_size);
        CHECK_INFINI_ERROR(infiniopAdd(
            (infiniopAddDescriptor_t)op->getInfiniOpDesc(), workspace,
            workspace_size, cData, aData, bData, context->getCurrentStream()));
    }

    PerfRecord tune(const Operator &op,
                    const RuntimeObj *context) const override {
        // only for virtual function call
        return PerfRecord();
    }

    void compute(const Operator &op, const PerfRecord &record,
                 const RuntimeObj *context) const override {
        compute(op, context);
    }
};

REGISTER_KERNEL(Device::CUDA, OpType::Add, AddInfinicoreOp, "Add_infiniop_CUDA");
REGISTER_KERNEL(Device::CPU, OpType::Add, AddInfinicoreOp, "Add_infiniop_CPU");
REGISTER_KERNEL(Device::BANG, OpType::Add, AddInfinicoreOp, "Add_infiniop_BANG");
REGISTER_KERNEL(Device::ASCEND, OpType::Add, AddInfinicoreOp, "Add_infiniop_ASCEND");
REGISTER_KERNEL(Device::KUNLUN, OpType::Add, AddInfinicoreOp, "Add_infiniop_KUNLUN");
} // namespace infini
