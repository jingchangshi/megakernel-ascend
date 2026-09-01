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
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_CONVERTTRITONDISTRIBUTEDTOHIVM
#include "TritonDistributed/Conversion/TritonDistributedToHIVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;

namespace {

struct ConvertTritonDistributedToHIVM
    : public triton::impl::ConvertTritonDistributedToHIVMBase<
          ConvertTritonDistributedToHIVM> {
  using ConvertTritonDistributedToHIVMBase::ConvertTritonDistributedToHIVMBase;

  struct CVRatio {
    unsigned cube;
    unsigned vec;
  };

  FailureOr<CVRatio> parseCVRatio(ModuleOp mod) {
    auto [cubeStr, vecStr] = StringRef(coreRatio).split(':');
    CVRatio ratio;
    if (cubeStr.getAsInteger(10, ratio.cube) ||
        vecStr.getAsInteger(10, ratio.vec)) {
      mod.emitError("invalid core-ratio '")
          << coreRatio << "', expected \"<cube>:<vector>\"";
      return failure();
    }
    return ratio;
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    // Check if the kernel contains tl.dot. Without tl.dot,
    // the kernel would be pure AIV kernel.
    bool existDot = false;
    mod.walk([&](triton::DotOp dotOp) {
      existDot = true;
      return WalkResult::interrupt();
    });
    mod.walk([&](triton::DotScaledOp dotScaledOp) {
      existDot = true;
      return WalkResult::interrupt();
    });
    RewritePatternSet patterns(context);
    int benefit = patternBenefitPrioritizeOverLLVMConversions;

    // Get the CVRatio setting if any
    bool hasCoreRatio = !coreRatio.empty();
    if (hasCoreRatio) {
      auto ratio = parseCVRatio(mod);
      if (failed(ratio)) {
        return signalPassFailure();
      }
      if (ratio->cube == 0 && existDot) {
        mod.emitError("invalid core-ratio '") << coreRatio << "' with a MIX kernel";
        return signalPassFailure();
      }

      auto ratioAttr = DenseI32ArrayAttr::get(
          context, {static_cast<int32_t>(ratio->cube),
          static_cast<int32_t>(ratio->vec)}
          );
      mod.walk([&](triton::FuncOp func) {
          func->setAttr("hivm.core_ratio", ratioAttr);
      });
    }

    // Populate patterns to convert distributed ops to hivm.custom
    mlir::triton::ASCEND::populateDistributedOpToHIVMPatterns(patterns, benefit,
                                                              existDot);

    if (failed(applyPatternsGreedily(mod, std::move(patterns))))
      return signalPassFailure();
  }
};

} // anonymous namespace
