// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#ifndef DTILE_OPS
#define DTILE_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "triton/Dialect/Triton/IR/TritonDialect.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "DTileDialect.td"

class DTile_Op<string mnemonic, list<Trait> traits = []> :
    Op<DTile_Dialect, mnemonic, !listconcat(traits, [])> {
}

// DCCI enums mirror hivm::DCCIOp (HIVMAttrs.td) and CANN's CacheLine/DcciDst:
// ccec's dcci intrinsic encodes these as instruction immediates, so they must
// be compile-time constants.
def DTILE_DCCIModeAttr : I32EnumAttr<
    "DCCIMode", "dtile dcci mode",
    [
        I32EnumAttrCase<"SINGLE_CACHE_LINE", 0, "single_cache_line">,
        I32EnumAttrCase<"ALL_CACHE_LINES", 1, "all_cache_lines">,
    ]> {
    let cppNamespace = "::mlir::triton::dtile";
}

def DTILE_DataCacheKindAttr : I32EnumAttr<
    "DataCacheKind", "dtile data cache kind",
    [
        I32EnumAttrCase<"ALL", 0, "all">,
        I32EnumAttrCase<"UB", 1, "ub">,
        I32EnumAttrCase<"OUT", 2, "out">,
        I32EnumAttrCase<"ATOMIC", 3, "atomic">,
    ]> {
    let cppNamespace = "::mlir::triton::dtile";
}

def DTile_WaitDepsOp : DTile_Op<"wait_deps", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Wait on dependency scoreboard.";
  let arguments = (ins TT_Ptr:$dependInfo);
  let results = (outs);
  let assemblyFormat = "$dependInfo attr-dict `:` type($dependInfo)";
}

def DTile_NotifyTileDoneOp : DTile_Op<"notify_tile_done", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Notify tile completion via scoreboard.";
  let arguments = (ins TT_Ptr:$scoreboard, I32:$tileId);
  let results = (outs);
  let assemblyFormat = "$scoreboard `,` $tileId attr-dict `:` type($scoreboard) `,` type($tileId)";
}

def DTile_QueryTsConditionOp : DTile_Op<"query_ts_condition", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Read DATA_MAIN_BASE register.";
  let arguments = (ins);
  let results = (outs I64:$value);
  let assemblyFormat = "attr-dict `->` type($value)";
}

// TODO: set_cond, dcci, st_io, ld_io will be added to AscendNPU IR.
def DTile_SetCondOp : DTile_Op<"set_cond", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Set condition register.";
  let arguments = (ins I64:$cond);
  let results = (outs);
  let assemblyFormat = "$cond attr-dict `:` type($cond)";
}

def DTile_GlobalBlockIdxMixOp : DTile_Op<"global_block_idx_mix", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Get global block index in mix mode.";
  let arguments = (ins);
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def DTile_DcciOp : DTile_Op<"dcci", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Data cache clean/invalidate.";
  let arguments = (ins TT_Ptr:$ptr, DTILE_DCCIModeAttr:$mode,
      DTILE_DataCacheKindAttr:$data_cache_kind);
  let results = (outs);
  let assemblyFormat = "$ptr `,` $mode `,` $data_cache_kind attr-dict `:` type($ptr)";
}

def DTile_StIOOp : DTile_Op<"st_io", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Store scalar to GM via ST_IO.";
  let arguments = (ins I64:$addr, AnyType:$val);
  let results = (outs);
  let assemblyFormat = "$addr `,` $val attr-dict `:` type($addr) `,` type($val)";
}

def DTile_LdIOOp : DTile_Op<"ld_io", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Load scalar from GM via LD_IO.";
  let arguments = (ins TT_Ptr:$ptr);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$ptr attr-dict `:` type($ptr) `->` type($result)";
}

def DTile_SetStatusOp : DTile_Op<"set_status", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Set dfxSts with core type flag.";
  let arguments = (ins I64:$addr, I32:$val);
  let results = (outs);
  let assemblyFormat = "$addr `,` $val attr-dict `:` type($addr) `,` type($val)";
}

def DTile_PhysicalCoreIdOp : DTile_Op<"physical_core_id", [
  Pure,
]> {
  let summary = "Get physical core ID via get_coreid().";
  let arguments = (ins);
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def DTile_StDevOp : DTile_Op<"st_dev", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Store scalar to device GM with no cache mode.";
  let arguments = (ins TT_Ptr:$ptr, AnyType:$val);
  let results = (outs);
  let assemblyFormat = "$ptr `,` $val attr-dict `:` type($ptr) `,` type($val)";
}

def DTile_LdDevOp : DTile_Op<"ld_dev", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
]> {
  let summary = "Load scalar from device GM with no cache mode.";
  let arguments = (ins TT_Ptr:$ptr);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$ptr attr-dict `:` type($ptr) `->` type($result)";
}

#endif
