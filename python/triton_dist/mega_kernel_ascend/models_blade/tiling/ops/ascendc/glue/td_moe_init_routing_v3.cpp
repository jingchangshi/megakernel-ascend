// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "moe_init_routing_v3/register/register_moe_init_routing_v3.h"

// Tiling entry redeclared directly: the register header is
// MK_DECLARE_OP-only per the blade convention.
namespace mk::operators {

std::vector<mk::TileSize> MoeInitRoutingV3TilingFunc(
    const OpTilingContext &ctx,
    MoeInitRoutingV3OpArgs &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_moe_init_routing_v3(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(m, mk::operators::MoeInitRoutingV3OpArgs, "MoeInitRoutingV3OpArgs")
    td_field(tiling_data_cls, "coreNum", &mk::operators::MoeInitRoutingV3OpArgs::coreNum);
    td_field(tiling_data_cls, "n", &mk::operators::MoeInitRoutingV3OpArgs::n);
    td_field(tiling_data_cls, "cols", &mk::operators::MoeInitRoutingV3OpArgs::cols);
    td_field(tiling_data_cls, "k", &mk::operators::MoeInitRoutingV3OpArgs::k);
    td_field(tiling_data_cls, "expertEnd", &mk::operators::MoeInitRoutingV3OpArgs::expertEnd);
    td_field(tiling_data_cls, "expertStart", &mk::operators::MoeInitRoutingV3OpArgs::expertStart);
    td_field(tiling_data_cls, "actualExpertNum", &mk::operators::MoeInitRoutingV3OpArgs::actualExpertNum);
    td_field(tiling_data_cls, "expertNum", &mk::operators::MoeInitRoutingV3OpArgs::expertNum);
    td_field(tiling_data_cls, "expertTokensNumType", &mk::operators::MoeInitRoutingV3OpArgs::expertTokensNumType);
    td_field(tiling_data_cls, "expertTokensNumFlag", &mk::operators::MoeInitRoutingV3OpArgs::expertTokensNumFlag);
    td_field(tiling_data_cls, "dropPadMode", &mk::operators::MoeInitRoutingV3OpArgs::dropPadMode);
    td_field(tiling_data_cls, "rowIdxType", &mk::operators::MoeInitRoutingV3OpArgs::rowIdxType);
    td_field(tiling_data_cls, "quantMode", &mk::operators::MoeInitRoutingV3OpArgs::quantMode);
    td_field(tiling_data_cls, "isInputScale", &mk::operators::MoeInitRoutingV3OpArgs::isInputScale);
    td_field(tiling_data_cls, "isInputOffset", &mk::operators::MoeInitRoutingV3OpArgs::isInputOffset);
    td_field(tiling_data_cls, "gatherFirstFullload", &mk::operators::MoeInitRoutingV3OpArgs::gatherFirstFullload);
    td_field(tiling_data_cls, "activeNum", &mk::operators::MoeInitRoutingV3OpArgs::activeNum);
    td_field(tiling_data_cls, "expertCapacity", &mk::operators::MoeInitRoutingV3OpArgs::expertCapacity);
    tiling_data_cls.def_property_readonly(
        "gor_needCoreNum", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.needCoreNum; });
    tiling_data_cls.def_property_readonly(
        "gor_perCoreIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCoreIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCoreIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCoreIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_perCoreIndicesLoops", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCoreIndicesLoops; });
    tiling_data_cls.def_property_readonly(
        "gor_perCorePerLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCorePerLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_perCoreLastLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perCoreLastLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCoreIndicesLoops", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCoreIndicesLoops; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCorePerLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCorePerLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_lastCoreLastLoopIndicesElements", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastCoreLastLoopIndicesElements; });
    tiling_data_cls.def_property_readonly(
        "gor_colsLoops", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.colsLoops; });
    tiling_data_cls.def_property_readonly(
        "gor_perLoopCols", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.perLoopCols; });
    tiling_data_cls.def_property_readonly(
        "gor_lastLoopCols", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.lastLoopCols; });
    tiling_data_cls.def_property_readonly(
        "gor_activeNum", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.activeNum; });
    tiling_data_cls.def_property_readonly(
        "gor_xCopyInQueueBufferNum", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.xCopyInQueueBufferNum; });
    tiling_data_cls.def_property_readonly(
        "gor_useCompactGatherOutDropPad", [](const mk::operators::MoeInitRoutingV3OpArgs &td) { return (int64_t)td.gatherOutComputeParamsOp.useCompactGatherOutDropPad; });
    td_field(tiling_data_cls, "tilingkey", &mk::operators::MoeInitRoutingV3OpArgs::tilingkey);
    m.def("moe_init_routing_v3_tiling",
          triton_dist::wrap_tiling_func(&::mk::operators::MoeInitRoutingV3TilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
