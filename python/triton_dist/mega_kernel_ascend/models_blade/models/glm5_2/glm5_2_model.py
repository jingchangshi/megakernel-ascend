# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shared GLM5.2 model topology and shape-only graph construction entry point."""
from __future__ import annotations

import argparse
import torch

from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions

from .graph_builder import ShapeTensor, ReferenceModelBuilder, tensor
from .layernorm import RMSNorm
from .linear import LmHead
from .glm5_2_layer import Glm52DecoderLayer
from .model_args import ForwardBatchInfo, ModelArgsGLM5
from .context import ShapeOnlyContext, parameter, record, retain_output


class Embedding:
    """Token embedding wrapper using the builder's gather API."""

    def __init__(self, builder: ReferenceModelBuilder, vocab_size: int, hidden_size: int):
        self.builder = builder
        self.weight = parameter("model.embed_tokens.weight", (vocab_size, hidden_size))

    def __call__(self, indices: ShapeTensor) -> ShapeTensor:
        """Register embedding lookup and return flattened token embeddings."""
        output = tensor((indices.numel(), self.weight.shape[-1]), self.weight.dtype,
                        name="model.embed_tokens.out")
        self.builder.make_gather_v2(self.weight, indices, output)
        return output


class Glm52ModelCore:
    """Embedding, decoder layers, and final normalization."""

    def __init__(self, builder: ReferenceModelBuilder, args: ModelArgsGLM5):
        self.builder, self.args = builder, args
        self.embed_tokens = Embedding(builder, args.vocab_size, args.hidden_size)
        self.norm = RMSNorm(builder, args.hidden_size, args.rms_norm_eps, prefix="model.norm")
        self.layers = [Glm52DecoderLayer(builder, args, i)
                       for i in range(args.num_hidden_layers)]

    def __call__(self, info: ForwardBatchInfo, input_ids=None, *,
                 inputs_embeds=None, intermediate_tensors=None,
                 run_attention: bool = True) -> ShapeTensor:
        """Build the transformer body and return final normalized states."""
        if intermediate_tensors is not None:
            hidden, residual = (intermediate_tensors["hidden_states"],
                                intermediate_tensors["residual"])
        else:
            hidden = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
            residual = None
        topk = None
        record("embedding", hidden)
        for layer in self.layers:
            hidden, residual, topk = layer(info, hidden, residual, run_attention=run_attention,
                                           prev_topk_indices=topk)
        hidden, _ = self.norm(hidden, residual)
        return record("final_hidden", hidden)


class Glm52MegaModel:
    """Transformer core followed by the vocabulary projection."""

    def __init__(self, builder: ReferenceModelBuilder, args: ModelArgsGLM5,
                 *, run_attention: bool = True):
        self.builder, self.args = builder, args
        self.run_attention = run_attention
        self.model = Glm52ModelCore(builder, args)
        self.lm_head = LmHead(builder, args.hidden_size, args.vocab_size // args.tp_size)

    def __call__(self, info: ForwardBatchInfo, input_ids=None, *,
                 inputs_embeds=None, intermediate_tensors=None) -> ShapeTensor:
        """Build the complete transformer and LM-head graph."""
        hidden = self.model(info, input_ids, inputs_embeds=inputs_embeds,
                            intermediate_tensors=intermediate_tensors,
                            run_attention=self.run_attention)
        # The normalized hidden state crosses the target/MTP boundary and is
        # consumed by lm_head. Match Golden's explicit retain_output call
        # before that consumer is registered.
        retain_output(hidden)
        logits = self.lm_head(hidden)
        if self.args.tp_size > 1:
            logits = self.builder.make_all_gather(logits)
        return record("logits", logits)


class Glm52GraphModel:
    """TD graph-construction wrapper (not the executable BlockRT model).

    The executable entry point is :class:`Glm52Runtime`; this class only
    declares the symbolic graph.
    """

    def __init__(self, builder: ReferenceModelBuilder, args: ModelArgsGLM5 | None = None,
                 *, run_attention: bool = True):
        self.builder = builder
        self.model = Glm52MegaModel(builder, args or ModelArgsGLM5(),
                                    run_attention=run_attention)

    def forward(self, info: ForwardBatchInfo, input_ids: ShapeTensor,
                positions=None, intermediate_tensors=None, inputs_embeds=None):
        """Build and return logits; positions is retained for API parity."""
        if positions is not None:
            info.index_rope_positions = positions
        return self.model(info, input_ids, inputs_embeds=inputs_embeds,
                          intermediate_tensors=intermediate_tensors)


def _make_batch(args: ModelArgsGLM5, tokens: int) -> ForwardBatchInfo:
    """Create shape-only cache metadata for a graph build."""
    block_size = 128
    blocks = (max(tokens, args.index_topk) + block_size - 1) // block_size
    if args.kv_lora_rank % 128:
        raise ValueError("packed MLA KV quantization requires 128-wide scale groups")
    record_bytes = (args.kv_lora_rank + 2 * args.qk_rope_head_dim
                    + 4 * (args.kv_lora_rank // 128))
    cache_layers = args.num_hidden_layers + args.num_nextn_predict_layers
    caches = [tensor((blocks, block_size, 1, record_bytes), torch.float8_e4m3fn,
                     name=f"layer.{layer}.kv_cache") for layer in range(cache_layers)]
    return ForwardBatchInfo(
        num_tokens=tokens, num_blocks=blocks,
        q_seq_len=tensor((1,), torch.int32, value=tokens),
        kv_seq_len=tensor((1,), torch.int32, value=tokens),
        block_tables=tensor((1, blocks), torch.int32),
        slot_mapping=tensor((tokens, 1), torch.int64),
        k_cache=caches, v_cache=caches,
        mla_sin_cache=tensor((tokens, args.qk_rope_head_dim), torch.bfloat16),
        mla_cos_cache=tensor((tokens, args.qk_rope_head_dim), torch.bfloat16),
        index_k_buffer=[tensor((blocks * block_size, args.index_head_dim), torch.float8_e4m3fn)
                        for _ in range(cache_layers)],
        index_k_scale_buffer=[tensor((blocks * block_size, 1), torch.float32)
                              for _ in range(cache_layers)],
        index_rope_positions=tensor((tokens,), torch.int64),
        index_cos_sin_cache=tensor((tokens, 64), torch.bfloat16))


def build_glm5_2_graph(args: ModelArgsGLM5 | None = None, *, tokens: int = 1,
                       hardware: str | HardwareProfile | None = "950",
                       prune: bool = True, run_attention: bool = True,
                       tiling_options: TilingOptions | None = None,
                       ):
    """Build a shape-only GLM5.2 graph with analytical autotiling enabled.

    ``hardware`` is pinned for host-side graph construction.  Passing ``None``
    with ``prune=False`` uses each operator's built-in tiling selection.  The
    function intentionally does not compile or launch a device kernel.
    """
    args = args or ModelArgsGLM5()
    if isinstance(hardware, str):
        hardware = HardwareProfile.pinned(hardware)
    if tiling_options is None:
        tiling_options = TilingOptions(prune=prune) if prune else None
    builder = ReferenceModelBuilder(auto_declare=False, hardware=hardware,
                               tiling_options=tiling_options)
    input_ids = tensor((tokens,), torch.int32, name="input_ids")
    context = ShapeOnlyContext()
    with context.activate():
        model = Glm52GraphModel(builder, args, run_attention=run_attention)
        logits = model.forward(_make_batch(args, tokens), input_ids)
    builder.model_context = context
    return builder, logits


def main() -> None:
    """Build the graph and optionally write its OpGraph representation."""
    parser = argparse.ArgumentParser(description="Build the GLM5.2 shape-only graph")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=6144)
    parser.add_argument("--vocab-size", type=int, default=154880)
    parser.add_argument("--hardware", default="950")
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--skip-attention", action="store_true")
    parser.add_argument("--dump-opgraph", default=None)
    parser.add_argument("--dump-dir", default=None,
                        help="write OpGraph/TileGraph SVGs and tiling JSON")
    cli = parser.parse_args()
    config = ModelArgsGLM5(hidden_size=cli.hidden_size, vocab_size=cli.vocab_size,
                           num_hidden_layers=cli.layers)
    builder, logits = build_glm5_2_graph(
        config, tokens=cli.tokens, hardware=cli.hardware,
        prune=not cli.no_prune, run_attention=not cli.skip_attention)
    print(f"[INFO] GLM5.2 graph: layers={cli.layers}, tokens={cli.tokens}, "
          f"logits_shape={logits.shape}, ops={len(builder._op_table)}")
    print(f"[INFO] tiling decisions={len(builder.tiling_report())}")
    if cli.dump_opgraph:
        builder.save_opgraph(cli.dump_opgraph)
        print(f"[OK] opgraph written to {cli.dump_opgraph}")
    if cli.dump_dir:
        from .visualize import dump_model_visualizations
        for kind, path in dump_model_visualizations(builder, cli.dump_dir).items():
            print(f"[OK] {kind}: {path}")


if __name__ == "__main__":
    main()
