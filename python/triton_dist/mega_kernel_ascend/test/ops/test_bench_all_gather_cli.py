# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run directly with Python; no torch, SHMEM, compiler, or NPU required."""

import contextlib
import importlib.util
import io
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "bench_all_gather_blade", Path(__file__).with_name("bench_all_gather_blade.py")
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkCliTests(unittest.TestCase):
    def assert_invalid(self, argv):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                bench.parse_args(argv)
        self.assertEqual(error.exception.code, 2)

    def test_default_sweep_includes_one_tile_baseline(self):
        args = bench.parse_args([])
        self.assertEqual(bench.row_windows(args), [128, 64, 32, 16])

    def test_small_and_tail_rows_stay_within_budget(self):
        for m in (1, 3, 33, 127, 128, 129):
            for budget in (1, 2, 3, 8):
                with self.subTest(m=m, budget=budget):
                    args = bench.parse_args(
                        ["--backend", "td", "--m", str(m), "--block-dim", str(budget)]
                    )
                    rows = bench.row_windows(args)
                    self.assertEqual(rows[0], m)
                    self.assertEqual(len(rows), len(set(rows)))
                    self.assertTrue(all((m + r - 1) // r <= budget for r in rows))

    def test_explicit_sweep_preserves_order_and_deduplicates(self):
        args = bench.parse_args(["--tile-rows", "64", "32", "64"])
        self.assertEqual(bench.row_windows(args), [64, 32])

    def test_rejects_oversubscription(self):
        self.assert_invalid(["--tile-rows", "1"])
        self.assert_invalid(["--world-size", "8", "--block-dim", "4"])

    def test_rejects_invalid_dimensions_and_iteration_counts(self):
        for option in ("--m", "--n", "--warmup", "--iters", "--block-dim"):
            self.assert_invalid([option, "0"])
        self.assert_invalid(["--world-size", "1"])

    def test_vendor_bound_applies_to_local_shard(self):
        # 64 MiB per rank is legal even though the gathered output is larger.
        bench.parse_args(["--m", "4096", "--n", "8192"])
        self.assert_invalid(["--m", "8192", "--n", "8192"])


if __name__ == "__main__":
    unittest.main()
