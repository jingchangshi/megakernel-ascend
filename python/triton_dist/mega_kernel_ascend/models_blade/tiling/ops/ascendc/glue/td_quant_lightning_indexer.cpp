// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "td_glue.h"

#include "quant_lightning_indexer/register/register_quant_lightning_indexer.h"
#include "quant_lightning_indexer/register/op_host/quant_lightning_indexer_tiling_data.h"
// Tiling entry redeclared directly (non-static in the register TU).
// The two embedded uint32[4096] seq-length arrays are NOT bound: the
// device prefers the ios seq-length tensors and the arrays stay zero.
namespace mk::operators {

std::vector<mk::TileSize> QuantLightningIndexerTilingFunc(
    const OpTilingContext &ctx,
    Mega::QuantLightningIndexerTilingData &tilingData);

}  // namespace mk::operators

using triton_dist::td_field;

void td_register_quant_lightning_indexer(pybind11::module_& m) {
    TRITON_DIST_BIND_TILING_DATA(
        m, ::Mega::QuantLightningIndexerTilingData,
        "QuantLightningIndexerTilingData")
    td_field(tiling_data_cls, "bSize", &::Mega::QuantLightningIndexerTilingData::bSize);
    td_field(tiling_data_cls, "tSize", &::Mega::QuantLightningIndexerTilingData::tSize);
    td_field(tiling_data_cls, "n2Size", &::Mega::QuantLightningIndexerTilingData::n2Size);
    td_field(tiling_data_cls, "gSize", &::Mega::QuantLightningIndexerTilingData::gSize);
    td_field(tiling_data_cls, "s1Size", &::Mega::QuantLightningIndexerTilingData::s1Size);
    td_field(tiling_data_cls, "s2Size", &::Mega::QuantLightningIndexerTilingData::s2Size);
    td_field(tiling_data_cls, "sparseCount", &::Mega::QuantLightningIndexerTilingData::sparseCount);
    td_field(tiling_data_cls, "keyStride0", &::Mega::QuantLightningIndexerTilingData::keyStride0);
    td_field(tiling_data_cls, "keyDequantScaleStride0", &::Mega::QuantLightningIndexerTilingData::keyDequantScaleStride0);
    td_field(tiling_data_cls, "usedCoreNum", &::Mega::QuantLightningIndexerTilingData::usedCoreNum);
    td_field(tiling_data_cls, "blockSize", &::Mega::QuantLightningIndexerTilingData::blockSize);
    td_field(tiling_data_cls, "maxBlockNumPerBatch", &::Mega::QuantLightningIndexerTilingData::maxBlockNumPerBatch);
    td_field(tiling_data_cls, "sparseMode", &::Mega::QuantLightningIndexerTilingData::sparseMode);
    td_field(tiling_data_cls, "queryLayout", &::Mega::QuantLightningIndexerTilingData::queryLayout);
    td_field(tiling_data_cls, "keyLayout", &::Mega::QuantLightningIndexerTilingData::keyLayout);
    td_field(tiling_data_cls, "mkTileMode", &::Mega::QuantLightningIndexerTilingData::mkTileMode);
    td_field(tiling_data_cls, "s1BaseSize", &::Mega::QuantLightningIndexerTilingData::s1BaseSize);
    td_field(tiling_data_cls, "s2BaseSize", &::Mega::QuantLightningIndexerTilingData::s2BaseSize);
    td_field(tiling_data_cls, "mBaseSize", &::Mega::QuantLightningIndexerTilingData::mBaseSize);
    td_field(tiling_data_cls, "totalTileNum", &::Mega::QuantLightningIndexerTilingData::totalTileNum);
    td_field(tiling_data_cls, "actualSeqQNum", &::Mega::QuantLightningIndexerTilingData::actualSeqQNum);
    td_field(tiling_data_cls, "actualSeqKNum", &::Mega::QuantLightningIndexerTilingData::actualSeqKNum);
    td_field(tiling_data_cls, "actualSeqQIsPrefix", &::Mega::QuantLightningIndexerTilingData::actualSeqQIsPrefix);
    td_field(tiling_data_cls, "actualSeqKIsPrefix", &::Mega::QuantLightningIndexerTilingData::actualSeqKIsPrefix);
    td_field(tiling_data_cls, "queryDtype", &::Mega::QuantLightningIndexerTilingData::queryDtype);
    td_field(tiling_data_cls, "keyDtype", &::Mega::QuantLightningIndexerTilingData::keyDtype);
    td_field(tiling_data_cls, "weightsDtype", &::Mega::QuantLightningIndexerTilingData::weightsDtype);
    td_field(tiling_data_cls, "queryScaleDtype", &::Mega::QuantLightningIndexerTilingData::queryScaleDtype);
    td_field(tiling_data_cls, "keyScaleDtype", &::Mega::QuantLightningIndexerTilingData::keyScaleDtype);
    td_field(tiling_data_cls, "outputDtype", &::Mega::QuantLightningIndexerTilingData::outputDtype);
    m.def("quant_lightning_indexer_tiling",
          triton_dist::wrap_tiling_func(
              &::mk::operators::QuantLightningIndexerTilingFunc),
          py::arg("ctx"), py::arg("tiling_data") = py::none());
}
