# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU reference tests; these do not execute the Ascend kernel.

Run this file directly with TORCH_DEVICE_BACKEND_AUTOLOAD=0 on CPU hosts.
"""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch

_PATH = Path(__file__).with_name("test_moe_sort_expertidx_and_token_count_blade.py")
_SPEC = importlib.util.spec_from_file_location("moe_sort_reference", _PATH)
reference = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reference)


def metadata(value):
    row_map, counts, ids, count, workspace = reference.golden_moe_sort(value)
    active = torch.full((257,), -1, dtype=torch.int32)
    active[0] = count
    active[1 : count + 1] = ids
    return workspace, row_map, counts, active


class RoutingMetadataTests(unittest.TestCase):
    def test_all_fixtures_against_independent_python_order(self):
        for case in reference.CASES:
            with self.subTest(case=case):
                value = reference.validate_expert_idx(reference.make_expert_idx(case))
                workspace, inverse, counts, active = metadata(value)
                reference.check_metadata(value, workspace, inverse, counts, active)
                flat = value.flatten().tolist()
                n = len(flat)
                tokens, top_k = value.shape
                aligned = (n + 7) // 8 * 8
                order = sorted(range(n), key=lambda row: (flat[row], row))
                self.assertEqual(workspace[:n].tolist(), [flat[row] for row in order])
                self.assertEqual(workspace[aligned : aligned + n].tolist(), order)
                self.assertEqual(
                    counts.tolist(),
                    [sum(expert <= e for expert in flat) for e in range(256)],
                )
                self.assertEqual(int(counts[-1]), n)
                self.assertEqual(sorted(inverse.tolist()), list(range(n)))
                for slot, row in enumerate(order):
                    self.assertEqual(
                        int(inverse[(row % top_k) * tokens + row // top_k]), slot
                    )
                active_ids = sorted(set(flat))
                self.assertEqual(int(active[0]), len(active_ids))
                self.assertEqual(active[1 : len(active_ids) + 1].tolist(), active_ids)
                self.assertEqual(int(workspace[2 * aligned + 256]), n)
                self.assertEqual(
                    int(workspace[2 * aligned + ((len(active_ids) + 3) // 4 * 4)]), n
                )
                self.assertFalse(bool(workspace[n:aligned].any()))
                self.assertFalse(bool(workspace[aligned + n : 2 * aligned].any()))

    def test_single_expert10_route_loss_is_reported(self):
        value = reference.make_expert_idx("n64_expert10_k8")
        self.assertEqual(int((value == 10).sum()), 1)
        workspace, inverse, counts, active = metadata(value)
        broken = counts.clone()
        broken[10:] -= 1
        self.assertEqual(int((broken != counts).sum()), 246)
        with self.assertRaisesRegex(AssertionError, "cumulative_counts"):
            reference.check_metadata(value, workspace, inverse, broken, active)

    def test_individual_corruptions_are_reported(self):
        value = reference.make_expert_idx("n64_ties_k8")
        for name, output, index in (
            ("sorted_expert_ids", 0, 0),
            ("forward_rows", 0, 64),
            ("raw_k_major_inverse", 1, 0),
            ("active_count", 3, 0),
            ("active_ids", 3, 1),
            ("workspace_padding_and_totals", 0, 2 * 64 + 256),
        ):
            with self.subTest(component=name):
                outputs = metadata(value)
                outputs[output][index] = -1
                with self.assertRaisesRegex(AssertionError, name):
                    reference.check_metadata(value, *outputs)

    def test_invalid_replay_inputs_are_rejected(self):
        for value in (
            {"ids": torch.zeros((8, 8), dtype=torch.int32)},
            torch.zeros(64, dtype=torch.int32),
            torch.zeros((0, 8), dtype=torch.int32),
            torch.zeros((8, 8)),
            torch.full((8, 8), -1, dtype=torch.int32),
            torch.full((8, 8), 256, dtype=torch.int64),
        ):
            with self.subTest(value_type=type(value)):
                with self.assertRaises(ValueError):
                    reference.validate_expert_idx(value)

    def test_saved_tensor_replay_preserves_values(self):
        original = reference.make_expert_idx("n64_ties_k8").long().t()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expert_idx.pt"
            torch.save(original, path)
            loaded = reference.validate_expert_idx(
                torch.load(path, map_location="cpu", weights_only=True)
            )
        self.assertTrue(loaded.is_contiguous())
        self.assertEqual(loaded.dtype, torch.int32)
        self.assertEqual(loaded.tolist(), original.tolist())
        reference.check_metadata(loaded, *metadata(loaded))


if __name__ == "__main__":
    unittest.main()
