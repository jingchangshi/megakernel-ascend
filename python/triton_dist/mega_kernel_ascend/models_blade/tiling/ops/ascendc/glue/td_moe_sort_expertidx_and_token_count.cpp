// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

// No rename macros: c2b53233 guards the shared MoeV3Arch35GatherOutComputeTilingData
// with MK_MOE_V3_ARCH35_GATHER_OUT_COMPUTE_TILING_DATA_DEFINED, so this header
// defines it and moe_init_routing_v3's include is skipped by the guard.
#include "moe_sort_expertidx_and_token_count/register/register_moe_sort_expertidx_and_token_count.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeSortExpertIdxAndTokenCountTilingFunc(
    const OpTilingContext &ctx,
    MoeSortExpertIdxAndTokenCountOpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_sort_expertidx_and_token_count(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeSortExpertIdxAndTokenCountOpArgs, "MoeSortExpertIdxAndTokenCountOpArgs")
    td_field(tiling_data_cls, "coreNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::coreNum);
    td_field(tiling_data_cls, "n", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::n);
    td_field(tiling_data_cls, "cols", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::cols);
    td_field(tiling_data_cls, "k", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::k);
    td_field(tiling_data_cls, "expertEnd", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertEnd);
    td_field(tiling_data_cls, "expertStart", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertStart);
    td_field(tiling_data_cls, "actualExpertNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::actualExpertNum);
    td_field(tiling_data_cls, "expertNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertNum);
    td_field(tiling_data_cls, "expertTokensNumType", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertTokensNumType);
    td_field(tiling_data_cls, "expertTokensNumFlag", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertTokensNumFlag);
    td_field(tiling_data_cls, "dropPadMode", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::dropPadMode);
    td_field(tiling_data_cls, "rowIdxType", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::rowIdxType);
    td_field(tiling_data_cls, "quantMode", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::quantMode);
    td_field(tiling_data_cls, "isInputScale", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::isInputScale);
    td_field(tiling_data_cls, "isInputOffset", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::isInputOffset);
    td_field(tiling_data_cls, "gatherFirstFullload", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::gatherFirstFullload);
    td_field(tiling_data_cls, "activeNum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::activeNum);
    td_field(tiling_data_cls, "expertCapacity", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::expertCapacity);
    tiling_data_cls.def_property_readonly(
        "vbs_needCoreNum", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCoreElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_perCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.perCoreLastLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCoreElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_lastCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.lastCoreLastLoopElements; });
    tiling_data_cls.def_property_readonly(
        "vbs_oneLoopMaxElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vbsComputeParamsOp.oneLoopMaxElements; });
    tiling_data_cls.def_property_readonly(
        "vms_needCoreNum", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.vmsMiddleComputeParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "sortOut_oneLoopMaxElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.sortOutComputeParamsOp.oneLoopMaxElements; });
    tiling_data_cls.def_property_readonly(
        "etc_needCoreNum", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "etc_perCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCoreElements; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCoreElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCoreElements; });
    tiling_data_cls.def_property_readonly(
        "etc_perCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "etc_perCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "etc_perCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.perCoreLastLoopElements; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCoreLoops", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCoreLoops; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCorePerLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCorePerLoopElements; });
    tiling_data_cls.def_property_readonly(
        "etc_lastCoreLastLoopElements", [](const mk::operators::MoeSortExpertIdxAndTokenCountOpArgs &td) { return (int64_t)td.expertTokensCountParamsOp.lastCoreLastLoopElements; });
    td_field(tiling_data_cls, "tilingkey", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::tilingkey);
    td_field(tiling_data_cls, "enableMoeSortHistogram", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::enableMoeSortHistogram);
    td_field(tiling_data_cls, "enableMoeSortVecCumsum", &mk::operators::MoeSortExpertIdxAndTokenCountOpArgs::enableMoeSortVecCumsum);
    m.def("moe_sort_expertidx_and_token_count_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeSortExpertIdxAndTokenCountTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
