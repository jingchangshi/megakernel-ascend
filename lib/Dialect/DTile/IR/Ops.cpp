// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "TritonDistributed/Dialect/DTile/IR/Dialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "TritonDistributed/Dialect/DTile/IR/Ops.cpp.inc"

using namespace mlir;
using namespace mlir::triton::dtile;

// -- WaitDepsOp --
// Blocking poll on the tile scoreboard until the producer signals
// TILE_READY_SIGNAL.  The effect set is deliberately both Read and Write:
//   * Read  -- the op observes the scoreboard slot value, so any analysis that
//              buckets ops by memory access (load hoisting, load forwarding,
//              Read-only regions) must treat it as a consumer of the signal;
//   * Write -- kept as a conservative sync marker: a bare Read could in
//              principle be hoisted/sunk as a pure load, while a bare Write
//              could look like an eliminable dead store.  Together they pin
//              the poll between its producers and consumers, and
//              isMemoryEffectFree() == false guarantees the conversion to
//              hivm.custom never sets `no_side_effect` (so the backend
//              scheduler cannot DCE the wait away).
void WaitDepsOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
}

// -- NotifyTileDoneOp --
void NotifyTileDoneOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
}

// -- QueryTsConditionOp --
void QueryTsConditionOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(),
                       SideEffects::DefaultResource::get());
}

// -- GlobalBlockIdxMixOp --
void GlobalBlockIdxMixOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(),
                       SideEffects::DefaultResource::get());
}

// -- DcciOp --
void DcciOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
}

// -- SetStatusOp --
void SetStatusOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
}

// -- StDevOp --
void StDevOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(),
                       SideEffects::DefaultResource::get());
}

// -- LdDevOp --
void LdDevOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(),
                       SideEffects::DefaultResource::get());
}
