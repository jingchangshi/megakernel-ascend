// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "kv_quant_sparse_flash_attention/register/register_kv_quant_sparse_flash_attention.h"
#include "kv_quant_sparse_flash_attention/register/op_host/kv_quant_sparse_flash_attention_tiling_data.h"
// Tiling entry redeclared directly (non-static in the register TU).
namespace mk::operators {

std::vector<mk::TileSize> KvQuantSparseFlashAttentionTilingFunc(
    const OpTilingContext &ctx,
    Mega::KvQuantSparseFlashAttentionTilingDataMla &tiling);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_kv_quant_sparse_flash_attention(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(
        m, ::Mega::KvQuantSparseFlashAttentionTilingDataMla,
        "KvQuantSparseFlashAttentionTilingDataMla")
    tiling_data_cls.def_property_readonly(
        "batchSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.batchSize; });
    tiling_data_cls.def_property_readonly(
        "seqSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.seqSize; });
    tiling_data_cls.def_property_readonly(
        "qSeqSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.qSeqSize; });
    tiling_data_cls.def_property_readonly(
        "blockSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.blockSize; });
    tiling_data_cls.def_property_readonly(
        "maxBlockNumPerBatch", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.maxBlockNumPerBatch; });
    tiling_data_cls.def_property_readonly(
        "actualLenDimsQ", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.actualLenDimsQ; });
    tiling_data_cls.def_property_readonly(
        "actualLenDimsKV", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.actualLenDimsKV; });
    tiling_data_cls.def_property_readonly(
        "scaleValue", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return static_cast<double>(td.baseParams.scaleValue); });
    tiling_data_cls.def_property_readonly(
        "nNumOfQInOneGroup", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.nNumOfQInOneGroup; });
    tiling_data_cls.def_property_readonly(
        "outputLayout", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.outputLayout; });
    tiling_data_cls.def_property_readonly(
        "sparseMode", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.sparseMode; });
    tiling_data_cls.def_property_readonly(
        "sparseBlockSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.sparseBlockSize; });
    tiling_data_cls.def_property_readonly(
        "sparseBlockCount", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.sparseBlockCount; });
    tiling_data_cls.def_property_readonly(
        "dSizeVInput", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.dSizeVInput; });
    tiling_data_cls.def_property_readonly(
        "isActualLenDimsNull", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.isActualLenDimsNull; });
    tiling_data_cls.def_property_readonly(
        "isActualLenDimsKVNull", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.baseParams.isActualLenDimsKVNull; });
    tiling_data_cls.def_property_readonly(
        "s2", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.splitKVParams.s2; });
    tiling_data_cls.def_property_readonly(
        "accumOutSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.splitKVParams.accumOutSize; });
    tiling_data_cls.def_property_readonly(
        "logSumExpSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.splitKVParams.logSumExpSize; });
    tiling_data_cls.def_property_readonly(
        "usedCoreNum", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.singleCoreParams.usedCoreNum; });
    tiling_data_cls.def_property_readonly(
        "mmResUbSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.singleCoreTensorSize.mmResUbSize; });
    tiling_data_cls.def_property_readonly(
        "bmm2ResUbSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.singleCoreTensorSize.bmm2ResUbSize; });
    tiling_data_cls.def_property_readonly(
        "mBaseSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.innerSplitParams.mBaseSize; });
    tiling_data_cls.def_property_readonly(
        "s2BaseSize", [](const ::Mega::KvQuantSparseFlashAttentionTilingDataMla &td) { return (int64_t)td.innerSplitParams.s2BaseSize; });
    td_field(tiling_data_cls, "queryDtype", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::queryDtype);
    td_field(tiling_data_cls, "keyDtype", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::keyDtype);
    td_field(tiling_data_cls, "outputDtype", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::outputDtype);
    td_field(tiling_data_cls, "queryLayout", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::queryLayout);
    td_field(tiling_data_cls, "keyLayout", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::keyLayout);
    td_field(tiling_data_cls, "originalHeadNum", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::originalHeadNum);
    td_field(tiling_data_cls, "headsPerTile", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::headsPerTile);
    td_field(tiling_data_cls, "headTilesPerBatch", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::headTilesPerBatch);
    td_field(tiling_data_cls, "totalTileNum", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::totalTileNum);
    td_field(tiling_data_cls, "mkBatchSize", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::mkBatchSize);
    td_field(tiling_data_cls, "mkDecodeOnly", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::mkDecodeOnly);
    td_field(tiling_data_cls, "originalQSeqSize", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::originalQSeqSize);
    td_field(tiling_data_cls, "reserved1", &::Mega::KvQuantSparseFlashAttentionTilingDataMla::reserved1);
    m.def("kv_quant_sparse_flash_attention_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::KvQuantSparseFlashAttentionTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
