"""GLM5.2 graph inspection and checkpoint execution through Ascend megakernel.

Legacy re-exports are loaded lazily via PEP 562 ``__getattr__`` so importing
direct-GraphIR modules (``target_program``, ``mtp_program``) never triggers
legacy ModelBuilder, providers, tiling, or core.* imports.
"""
from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Glm52Config": (".target_program", "Glm52Config"),
    "Glm52WeightBinder": (".target_program", "Glm52WeightBinder"),
    "build_glm52_target_program": (".target_program", "build_glm52_target_program"),
    "build_glm52_mtp_hidden_only_program": (".mtp_program", "build_glm52_mtp_hidden_only_program"),
    "build_glm52_mtp_recurrent_program": (".mtp_program", "build_glm52_mtp_recurrent_program"),
    "build_glm52_mtp_fused_extend_program": (".mtp_program", "build_glm52_mtp_fused_extend_program"),
    "Glm52BucketSpec": (".target_runtime", "Glm52BucketSpec"),
    "Glm52TargetRuntime": (".target_runtime", "Glm52TargetRuntime"),
    "ShapeTensor": (".graph_builder", "ShapeTensor"),
    "ReferenceModelBuilder": (".graph_builder", "ReferenceModelBuilder"),
    "tensor": (".graph_builder", "tensor"),
    "ForwardBatchInfo": (".model_args", "ForwardBatchInfo"),
    "ModelArgsGLM5": (".model_args", "ModelArgsGLM5"),
    "Glm52GraphModel": (".glm5_2_model", "Glm52GraphModel"),
    "Glm52MegaModel": (".glm5_2_model", "Glm52MegaModel"),
    "build_glm5_2_graph": (".glm5_2_model", "build_glm5_2_graph"),
    "Glm52MegaKernel": (".glm5_2", "Glm52MegaKernel"),
    "Glm52MTPMegaKernel": (".glm5_2", "Glm52MTPMegaKernel"),
    "dump_model_visualizations": (".visualize", "dump_model_visualizations"),
    "tiling_report_json": (".visualize", "tiling_report_json"),
    "WeightLoader": (".weight_loader", "WeightLoader"),
    "load_glm5_2_weights": (".weight_loader", "load_glm5_2_weights"),
    "Abs": (".elementwise", "Abs"),
    "Add": (".elementwise", "Add"),
    "ShapeOnlyContext": (".context", "ShapeOnlyContext"),
    "RuntimeContext": (".context", "RuntimeContext"),
    "Glm52Runtime": (".runtime", "Glm52Runtime"),
    "PagedKVState": (".runtime", "PagedKVState"),
    "RuntimePlan": (".runtime", "RuntimePlan"),
    "DEFAULT_MODEL_PATH": (".runtime", "DEFAULT_MODEL_PATH"),
    "Glm52MTPDraftOutput": (".modules.glm5_2_mtp", "Glm52MTPDraftOutput"),
    "Glm52MTPPhaseOutput": (".modules.glm5_2_mtp", "Glm52MTPPhaseOutput"),
    "Glm52MTPSharedHead": (".modules.glm5_2_mtp", "Glm52MTPSharedHead"),
    "Glm52MTPDecoderLayer": (".modules.glm5_2_mtp", "Glm52MTPDecoderLayer"),
    "Glm52MTPModel": (".modules.glm5_2_mtp", "Glm52MTPModel"),
    "Glm52MTPProposer": (".modules.glm5_2_mtp", "Glm52MTPProposer"),
    "Glm52SGLangMTPProposer": (".modules.glm5_2_mtp", "Glm52SGLangMTPProposer"),
    "Glm52MTPGraphCacheKey": (".modules.glm5_2_mtp_graph", "Glm52MTPGraphCacheKey"),
    "Glm52MTPGraphRunner": (".modules.glm5_2_mtp_graph", "Glm52MTPGraphRunner"),
    "Glm52MTPPhaseGraphRunner": (".modules.glm5_2_mtp_graph", "Glm52MTPPhaseGraphRunner"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        rel_mod, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(rel_mod, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
