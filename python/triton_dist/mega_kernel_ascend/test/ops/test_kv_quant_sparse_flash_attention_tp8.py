"""Benchmark one GLM5.2 TP8 rank's causal prefill QSFA on a single A5 NPU."""

import argparse
import os
import statistics


OP = "kv_quant_sparse_flash_attention"
HEADS = 8
PAGE_TOKENS = 128
TOPK = 2048
SCALE = 1 / 16


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=120, help="fresh prefill tokens (1–128, default 120)")
    parser.add_argument("--backend", choices=("both", "ascendc", "td"), default="both")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--profile", action="store_true", help="capture one launch of the selected backend")
    args = parser.parse_args()
    if not 1 <= args.tokens <= PAGE_TOKENS:
        parser.error("--tokens must be within one KV page (1–128)")
    if args.device < 0 or args.warmup < 1 or args.iters < 1:
        parser.error("--device must be nonnegative and --warmup and --iters must be positive")
    if args.profile and args.backend == "both":
        parser.error("--profile requires --backend ascendc or --backend td")
    return args


def build_case(tokens):
    import torch
    from triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade import (
        golden_post_normalized_pv,
    )
    from triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_cube_blade import (
        PACKED_K_DIM, QUERY_DIM, build_inputs,
    )

    query, packed, latent, rope, scales, _, block_table, seq_q, _ = build_inputs(
        q_seq=tokens, heads=HEADS, kv_capacity=TOPK, sparse_count=1,
        query_dtype=torch.bfloat16, key_dtype="float8_e4m3fn",
    )
    query = (query.reshape(tokens, HEADS, QUERY_DIM) * 8).contiguous()
    packed = packed.reshape(TOPK // PAGE_TOKENS, PAGE_TOKENS, 1, PACKED_K_DIM)
    positions = torch.arange(TOPK, dtype=torch.int32)
    causal = positions <= positions[:tokens, None]
    indices = torch.where(causal, positions, -1).unsqueeze(1)

    values = (latent[0, :tokens, 0] * scales[0, :tokens, 0].repeat_interleave(128, dim=-1))
    values = values.to(query.dtype)
    keys = torch.cat((values, rope[0, :tokens, 0]), dim=-1)
    scores = query.float() @ keys.float().T
    reference = golden_post_normalized_pv(
        scores, values, causal[:, None, :tokens], SCALE, query.dtype,
    )
    return (query, packed, indices, block_table, seq_q, seq_q.clone()), reference


def benchmark(args, backend, inputs, reference):
    import torch
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported

    device = f"npu:{args.device}"
    q, packed, indices, block_table, seq_q, seq_k = inputs
    kv = packed.view(torch.float8_e4m3fn)
    builder = RuntimeProviderBuilder(
        hardware=HardwareProfile.pinned("950"), intended_block_dim=28,
        mix_mode="mix", op_backends={OP: backend},
    )
    stream = torch.npu.current_stream(args.device)
    try:
        with RuntimeContext({}, device=device).activate():
            output = builder.make_kv_quant_sparse_flash_attention(
                q, kv, kv, indices, block_table, seq_q, seq_k, SCALE, 3, 64,
            )
        tiles, = builder.tiling_table().values()
        print(f"[BUILD] backend={backend} logical_tiles={tiles.tilecnt}", flush=True)
        compile_exported(builder)
        output.fill_(float("nan"))
        for _ in range(1 if args.profile else args.warmup):
            builder.run(device_id=args.device, stream=stream)
            stream.synchronize()

        if not args.profile:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            samples = []
            for _ in range(args.iters):
                start.record(stream)
                builder.run(device_id=args.device, stream=stream)
                end.record(stream)
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000)
        actual = output.cpu().float()
        expected = reference.float()
        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.001)
        print(f"[PASS] backend={backend} max_abs_error={(actual - expected).abs().max().item():.6g}", flush=True)
        if not args.profile:
            print(
                f"[TIME] backend={backend} replay_us median={statistics.median(samples):.2f} "
                f"min={min(samples):.2f} max={max(samples):.2f} trials={len(samples)}",
                flush=True,
            )
    finally:
        builder.finalize()


def main():
    args = parse_args()
    os.environ["ENABLE_PROFILE_AICORE"] = "ON" if args.profile else "OFF"
    os.environ["PROFILE_FILTER_LEVEL"] = "3" if args.profile else "0"

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    inputs, reference = build_case(args.tokens)
    inputs = tuple(tensor.to(device) for tensor in inputs)
    print(
        f"[CASE] A5 device={args.device} tokens={args.tokens} heads={HEADS} "
        f"bf16_query fp8_paged_kv page_tokens={PAGE_TOKENS} topk={TOPK} profile={args.profile}",
        flush=True,
    )
    for backend in ("ascendc", "td") if args.backend == "both" else (args.backend,):
        benchmark(args, backend, inputs, reference)


if __name__ == "__main__":
    main()
