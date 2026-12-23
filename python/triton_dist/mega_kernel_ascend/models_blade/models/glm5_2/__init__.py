"""GLM5.2 graph inspection and checkpoint execution through Ascend megakernel."""
from .graph_builder import ShapeTensor, ReferenceModelBuilder, tensor
from .model_args import ForwardBatchInfo, ModelArgsGLM5
from .glm5_2_model import Glm52GraphModel, Glm52MegaModel, build_glm5_2_graph
from .glm5_2 import Glm52MegaKernel, Glm52MTPMegaKernel
from .visualize import dump_model_visualizations, tiling_report_json
from .weight_loader import WeightLoader, load_glm5_2_weights
from .elementwise import Abs, Add
from .context import ShapeOnlyContext, RuntimeContext
from .runtime import Glm52Runtime, PagedKVState, RuntimePlan, DEFAULT_MODEL_PATH
from .hf_adapter import (
    GlmMoeDsaHFAdapter,
    Glm52HFGraphRuntime,
    bind_glm5_2_batch_inputs,
    build_glm5_2_hf_ir_graph,
)
from .modules.glm5_2_mtp import (
    Glm52MTPDraftOutput, Glm52MTPPhaseOutput, Glm52MTPSharedHead,
    Glm52MTPDecoderLayer, Glm52MTPModel, Glm52MTPProposer, Glm52SGLangMTPProposer,
)
from .modules.glm5_2_mtp_graph import (
    Glm52MTPGraphCacheKey, Glm52MTPGraphRunner, Glm52MTPPhaseGraphRunner,
)

__all__ = [
    "ShapeTensor", "ReferenceModelBuilder", "tensor", "ForwardBatchInfo",
    "ModelArgsGLM5", "Glm52GraphModel", "Glm52MegaKernel", "Glm52MTPMegaKernel", "Glm52MegaModel", "build_glm5_2_graph",
    "dump_model_visualizations", "tiling_report_json",
    "WeightLoader", "load_glm5_2_weights",
    "Add", "Abs",
    "ShapeOnlyContext", "RuntimeContext", "Glm52Runtime", "PagedKVState", "RuntimePlan", "DEFAULT_MODEL_PATH",
    "GlmMoeDsaHFAdapter", "Glm52HFGraphRuntime", "bind_glm5_2_batch_inputs", "build_glm5_2_hf_ir_graph",
    "Glm52MTPDraftOutput", "Glm52MTPPhaseOutput", "Glm52MTPSharedHead",
    "Glm52MTPDecoderLayer", "Glm52MTPModel", "Glm52MTPProposer",
    "Glm52SGLangMTPProposer", "Glm52MTPGraphCacheKey", "Glm52MTPGraphRunner",
    "Glm52MTPPhaseGraphRunner",
]
