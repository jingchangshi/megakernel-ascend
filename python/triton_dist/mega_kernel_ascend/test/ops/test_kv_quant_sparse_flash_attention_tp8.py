"""Benchmark one GLM5.2 TP8 rank's causal prefill QSFA on a single A5 NPU."""

import argparse
import os
import statistics
import unittest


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


def _run_backend(device_id, backend, inputs, *, warmup=1, iters=0):
    import torch
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.context import RuntimeContext
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import RuntimeProviderBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported

    device = f"npu:{device_id}"
    q, packed, indices, block_table, seq_q, seq_k = inputs
    kv = packed.view(torch.float8_e4m3fn)
    builder = RuntimeProviderBuilder(
        hardware=HardwareProfile.pinned("950"), intended_block_dim=28,
        mix_mode="mix", op_backends={OP: backend},
    )
    stream = torch.npu.current_stream(device_id)
    try:
        with RuntimeContext({}, device=device).activate():
            output = builder.make_kv_quant_sparse_flash_attention(
                q, kv, kv, indices, block_table, seq_q, seq_k, SCALE, 3, 64,
            )
        tiles, = builder.tiling_table().values()
        print(f"[BUILD] backend={backend} logical_tiles={tiles.tilecnt}", flush=True)
        compile_exported(builder)
        output.fill_(float("nan"))
        for _ in range(warmup):
            builder.run(device_id=device_id, stream=stream)
            stream.synchronize()

        samples = []
        if iters:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            for _ in range(iters):
                start.record(stream)
                builder.run(device_id=device_id, stream=stream)
                end.record(stream)
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000)
        return output.cpu(), samples
    finally:
        builder.finalize()


def benchmark(args, backend, inputs, reference):
    import torch

    output, samples = _run_backend(
        args.device, backend, inputs,
        warmup=1 if args.profile else args.warmup, iters=0 if args.profile else args.iters,
    )
    actual, expected = output.float(), reference.float()
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.001)
    print(f"[PASS] backend={backend} max_abs_error={(actual - expected).abs().max().item():.6g}", flush=True)
    if samples:
        print(
            f"[TIME] backend={backend} replay_us median={statistics.median(samples):.2f} "
            f"min={min(samples):.2f} max={max(samples):.2f} trials={len(samples)}",
            flush=True,
        )


def _compact_case(heads, page_tokens):
    """Encode each key ID in its own column so missing or misaddressed keys are visible."""
    import torch

    rows = {
        "before_compact": torch.arange(64),
        "first_compact": torch.arange(65),
        "full_tile": torch.arange(128),
        "shuffled": torch.arange(65) * 7 % 113,
        "nonzero_start": torch.arange(9, 105),
        "cross_page": torch.arange(96, 223),
    }
    # Keep the logical cache fixed and reverse the physical page order.
    capacity = 256
    pages = capacity // page_tokens
    packed = torch.zeros(capacity, 656, dtype=torch.uint8)
    packed[:, :capacity] = torch.eye(capacity).to(torch.float8_e4m3fn).view(torch.uint8)
    packed[:, 640:] = torch.ones(capacity, 4).view(torch.uint8)
    packed = packed.view(pages, page_tokens, 1, 656).flip(0).view(torch.int8)
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    indices = torch.full((len(rows), 1, TOPK), -1, dtype=torch.int32)
    query = torch.zeros(len(rows), heads, 576, dtype=torch.bfloat16)
    expected = torch.zeros(len(rows), heads, 512, dtype=torch.bfloat16)
    for i, ids in enumerate(rows.values()):
        count = len(ids)
        indices[i, 0, :count] = ids
        # Head zero averages all live values. Every other head selects one
        # key, including the first and last. exp(-128) is zero in FP32.
        expected[i, 0, ids] = 1 / count
        selected = ids[torch.linspace(0, count - 1, heads - 1).long()]
        lanes = torch.arange(1, heads)
        query[i, lanes, selected] = 128 / SCALE
        expected[i, lanes, selected] = 1
    seq_q = torch.tensor([len(rows)], dtype=torch.int32)
    seq_k = torch.tensor([capacity], dtype=torch.int32)
    return (query, packed, indices, table, seq_q, seq_k), expected, tuple(rows)


class TestCompactPrefill(unittest.TestCase):

    def _check(self, heads, page_tokens=PAGE_TOKENS):
        import torch

        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("Requires an Ascend A5 NPU")
        device = int(os.getenv("DEVICE_ID", "0"))
        torch.npu.set_device(device)
        inputs, expected, names = _compact_case(heads, page_tokens)
        inputs = tuple(t.to(f"npu:{device}") for t in inputs)
        actual, _ = _run_backend(device, "td", inputs)
        for i, name in enumerate(names):
            with self.subTest(heads=heads, page_tokens=page_tokens, layout=name):
                torch.testing.assert_close(actual[i], expected[i], atol=0, rtol=0)

    def test_eight_heads(self):
        self._check(8)

    def test_sixteen_heads(self):
        self._check(16)

    def test_sequential_keys_span_pages(self):
        # Even the 0..64 prefix must use per-key page translation here.
        self._check(8, page_tokens=64)

    def test_online_max_update(self):
        """A new maximum in page two rescales FP32 PV, not BF16 P."""
        import torch
        from triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade import golden_cast_round

        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("Requires an Ascend A5 NPU")
        device = int(os.getenv("DEVICE_ID", "0"))
        torch.npu.set_device(device)
        packed = torch.zeros(256, 656, dtype=torch.uint8)
        packed[:, :256] = torch.eye(256).to(torch.float8_e4m3fn).view(torch.uint8)
        packed[:, 640:] = torch.ones(256, 4).view(torch.uint8)
        packed[128, 512:514] = torch.ones(1, dtype=torch.bfloat16).view(torch.uint8)
        packed = packed.view(2, 128, 1, 656).flip(0).view(torch.int8)
        query = torch.zeros(1, 8, 576, dtype=torch.bfloat16)
        query[..., 512] = 1 / SCALE
        indices = torch.full((1, 1, TOPK), -1, dtype=torch.int32)
        indices[..., :129] = torch.arange(129, dtype=torch.int32)
        inputs = (query, packed, indices, torch.tensor([[1, 0]], dtype=torch.int32),
                  torch.tensor([1], dtype=torch.int32), torch.tensor([129], dtype=torch.int32))
        expected = torch.zeros(1, 8, 512)
        correction = torch.exp(torch.tensor(-1.0))
        denominator = 128 * correction + 1
        expected[..., :128] = correction / denominator
        expected[..., 128] = 1 / denominator
        expected = golden_cast_round(expected, torch.bfloat16)
        actual, _ = _run_backend(device, "td", tuple(t.to(f"npu:{device}") for t in inputs))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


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
