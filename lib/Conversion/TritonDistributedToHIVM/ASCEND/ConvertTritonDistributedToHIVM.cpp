/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
#include "TritonDistributed/Conversion/TritonDistributedToHIVM/Passes.h"
#include "TritonDistributed/Dialect/Distributed/IR/Dialect.h"
#include "ascend/include/TritonControlFlowOpt/BlockPtrDecompose.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/STLExtras.h"
#include <utility>

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_CONVERTTRITONDISTRIBUTEDTOHIVM
#include "TritonDistributed/Conversion/TritonDistributedToHIVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;

namespace {

bool isSupportedCoreRatio(int32_t cube, int32_t vector) {
  // Keep in sync with _normalize_core_ratio in python/triton_dist/jit.py.
  static constexpr std::pair<int32_t, int32_t> supportedCoreRatios[] = {
      {0, 1}, {1, 0}, {1, 1}, {1, 2}};
  return llvm::is_contained(supportedCoreRatios, std::make_pair(cube, vector));
}

struct ConvertTritonDistributedToHIVM
    : public triton::impl::ConvertTritonDistributedToHIVMBase<
          ConvertTritonDistributedToHIVM> {
  using ConvertTritonDistributedToHIVMBase::ConvertTritonDistributedToHIVMBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    // Detect Cube work so shared control operations run on both core types.
    bool existDot = false;
    mod.walk([&](triton::DotOp dotOp) {
      existDot = true;
      return WalkResult::interrupt();
    });
    mod.walk([&](triton::DotScaledOp dotScaledOp) {
      existDot = true;
      return WalkResult::interrupt();
    });

    // External bitcode hides Cube work from the dot scans above. If missed,
    // MK's handshake and task polling become Vector-only and Cube hangs.
    // Count Cube/mixed AscendC and TA compute calls so shared control runs on
    // both core types. SHMEM's cube_and_vector placement alone does not imply
    // Cube compute.
    mod.walk([&](distributed::ExternCallOp callOp) {
      if (!callOp.getSymbol().starts_with("dtile_ascendc_") &&
          !callOp.getSymbol().starts_with("td_mk_fused_") &&
          !callOp->hasAttr("distributed.prebuilt_compute"))
        return WalkResult::advance();
      auto coreType =
          callOp->getAttrOfType<StringAttr>("distributed.core_type");
      if (coreType && (coreType.getValue() == "cube" ||
                       coreType.getValue() == "cube_and_vector")) {
        existDot = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    // TA custom calls can hide Cube compute just like distributed extern calls.
    mod.walk([&](hivm::CustomOp op) {
      // Native AscendC bindings emit hivm.custom directly.
      // But we still need is_distributed for the name mangling behavior in NPU
      if (op->hasAttr("device_object") &&
          StringRef(op.getSymbol()).starts_with("dtile_ascendc_"))
        op->setAttr("hivm.is_distributed", UnitAttr::get(context));
      auto core = op.getCoreType();
      if (core == hivm::TCoreType::CUBE ||
          core == hivm::TCoreType::CUBE_AND_VECTOR)
        existDot = true;
    });
    // Assign placement only after all forms of Cube compute have been scanned.
    // Keep DTile handshakes separate from distributed CUBE_OR_VECTOR dispatch.
    mod.walk([&](Operation *op) {
      if (op->getName().getDialectNamespace() == "dtile")
        op->setAttr(hivm::TCoreTypeAttr::name,
                    hivm::TCoreTypeAttr::get(
                        context, existDot ? hivm::TCoreType::CUBE_AND_VECTOR
                                          : hivm::TCoreType::VECTOR));
    });
    RewritePatternSet patterns(context);
    int benefit = patternBenefitPrioritizeOverLLVMConversions;

    // Transfer TD's distributed.core_ratio into hivm.core_ratio.
    if (auto attr = mod->getAttr("distributed.core_ratio")) {
      auto ratio = dyn_cast<StringAttr>(attr);
      if (!ratio) {
        mod.emitError("distributed.core_ratio must be a \"<cube>:<vector>\" "
                      "string");
        return signalPassFailure();
      }
      auto [cubeStr, vectorStr] = ratio.getValue().split(':');
      int32_t cube, vector;
      if (cubeStr.getAsInteger(10, cube) ||
          vectorStr.getAsInteger(10, vector)) {
        mod.emitError("invalid distributed.core_ratio '")
            << ratio.getValue() << "', expected \"<cube>:<vector>\"";
        return signalPassFailure();
      }

      if (!isSupportedCoreRatio(cube, vector)) {
        mod.emitError("unsupported distributed.core_ratio '")
            << cube << ":" << vector << "'";
        return signalPassFailure();
      }
      bool hasCubeOps = false;
      if (cube == 0) {
        mod.walk([&](Operation *op) {
          if (isa<triton::DotOp, triton::DotScaledOp>(op)) {
            hasCubeOps = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
      }
      if (hasCubeOps) {
        mod.emitError("invalid core-ratio '")
            << cube << ":" << vector << "' with a MIX kernel";
        return signalPassFailure();
      }

      auto ratioAttr = DenseI32ArrayAttr::get(context, {cube, vector});
      mod.walk([&](triton::FuncOp func) {
        func->setAttr("hivm.core_ratio", ratioAttr);
      });
      mod->removeAttr("distributed.core_ratio");
    }

    // Attach the token to the scalar base at the consume site, preserving
    // the current block shape, strides, offsets and order.
    auto hasBlockConsume = mod.walk([](distributed::ConsumeTokenOp op) {
      return isTensorPointerType(op.getInput().getType())
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (hasBlockConsume.wasInterrupted() &&
        failed(controlflow::rewriteBlockPtrBaseOps(
            mod, distributed::ConsumeTokenOp::getOperationName())))
      return signalPassFailure();

    // Populate patterns to convert distributed ops to hivm.custom
    mlir::triton::ASCEND::populateDistributedOpToHIVMPatterns(patterns,
                                                              benefit);

    ConversionTarget target(*context);
    target.addIllegalDialect<distributed::DistributedDialect>();
    target.addLegalDialect<arith::ArithDialect, tensor::TensorDialect,
                           annotation::AnnotationDialect, hivm::HIVMDialect>();
    if (failed(applyPartialConversion(mod, target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // anonymous namespace
