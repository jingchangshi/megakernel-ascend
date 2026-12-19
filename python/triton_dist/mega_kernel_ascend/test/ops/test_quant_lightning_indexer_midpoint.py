"""Exact native/TD TopK comparison at an FP32-to-BF16 midpoint.

Run as a module on Ascend 950. Covers single-row and paired-row scoring,
with both indices-only selection and exported scores.
"""
import argparse


def main(device_id=0, rows_cases=(1, 8)):
    import torch
    import torch_npu
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported

    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    capacity, keep = 4096, 2048
    builder = ModelBuilder(platform="950")
    checks = []
    try:
        for rows in rows_cases:
            q = torch.ones((1, rows, 32, 128)).to(torch.float8_e4m3fn).to(device)
            key = torch.ones((32, 128, 1, 128)).to(torch.float8_e4m3fn).to(device)
            weights = torch.zeros((1, rows, 32), dtype=torch.bfloat16, device=device)
            weights[..., 0] = 1
            qs = torch.ones((1, rows, 32), device=device)
            # QK=128 and only head zero contributes. 2047 keys are above
            # the cutoff; ties-to-even incorrectly keeps earlier key 1819.
            score = torch.full((capacity,), 1000., dtype=torch.float32)
            score[:2048] = 3000.
            score[1819], score[3751] = 2429.68212890625, 2440.
            ks = (score / 128).reshape(32, 128, 1).to(device)
            sq = torch.tensor([rows], dtype=torch.int32, device=device)
            sk = torch.tensor([4000], dtype=torch.int32, device=device)
            table = torch.arange(32, dtype=torch.int32, device=device)[None, :]
            native = torch.empty((1, rows, 1, keep), dtype=torch.int32, device=device)
            scratch = torch.empty(capacity * 24 * 16, dtype=torch.uint8, device=device)
            builder.make_ascendc_quant_lightning_indexer(
                q, key, weights, qs, ks, sq, sk, table, native, scratch,
                layout_query="BSND", layout_key="PA_BSND", sparse_count=keep,
                sparse_mode=3, query_quant_mode=0, key_quant_mode=0,
                is_ascend_950=1, qk_dtype=6, weights_dtype=4, scale_dtype=5)
            for export_scores in (False, True):
                actual = torch.empty_like(native)
                scores = torch.empty((1, rows, capacity), device=device) if export_scores else None
                builder.make_quant_lightning_indexer(
                    q, key, weights, qs, ks, sq, sk, table, actual, scores,
                    sparse_count=keep, sparse_mode=3, key_layout="PA_BSND")
                checks.append((rows, actual, native, scores))
        compile_exported(builder)
        torch.npu.synchronize()
        for replay in range(3):
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            for rows, actual, native, scores in checks:
                a, n = actual.cpu(), native.cpu()
                if not torch.equal(a.sort().values, n.sort().values):
                    print(f"[MIDPOINT_MISMATCH] rows={rows} scores={scores is not None} "
                          f"td_tail={a[0, 0, 0, -8:].tolist()} native_tail={n[0, 0, 0, -8:].tolist()}", flush=True)
                    if scores is not None:
                        print(f"[MIDPOINT_SCORES] {scores[0, 0, [1819, 3751]].cpu().tolist()}", flush=True)
                # Equal-score keys may be emitted in a different order;
                # selected identities and the midpoint winner must match.
                torch.testing.assert_close(a.sort().values, n.sort().values, atol=0, rtol=0,
                                           msg=lambda error: f"rows={rows}, scores={scores is not None}: {error}")
                assert bool((n == 3751).any(-1).all())
                assert not bool((n == 1819).any())
                if scores is not None:
                    assert bool((scores[..., 3751].cpu() == 2448.).all())
            print(f"[PASS] QLI midpoint rows={rows_cases} indices-only/scores replay={replay}", flush=True)
    finally:
        builder.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8],
                        help="query rows; default covers the serving decode/verify window")
    args = parser.parse_args()
    main(args.device_id, tuple(args.rows))
