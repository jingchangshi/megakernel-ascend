# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for GLM 5.2 KV batch bounds, workspace recycling, and weight loader cleanup."""

from __future__ import annotations

from types import SimpleNamespace as NS
import unittest

import torch

from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ForwardBatchInfo,
    ModelArgsGLM5,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import Glm52Runtime
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.weight_loader import WeightLoader
import triton_dist.mega_kernel_ascend.models_blade.tasks.ascendc  # noqa: F401


class Glm52KvBoundsAndMemoryTests(unittest.TestCase):
    def _dummy_runtime(self):
        return object.__new__(Glm52Runtime)

    def _valid_info(self, num_blocks_alloc: int = 2, block_size: int = 128, kv_len: int = 128):
        slots = num_blocks_alloc * block_size
        kv = [torch.zeros((num_blocks_alloc, block_size, 1, 16), dtype=torch.uint8)]
        idx_k = [torch.zeros((slots, 16), dtype=torch.uint8)]
        idx_s = [torch.ones((slots, 1), dtype=torch.float32)]
        return ForwardBatchInfo(
            num_tokens=1,
            num_blocks=(kv_len + block_size - 1) // block_size,
            kv_seq_len=torch.tensor([kv_len], dtype=torch.int32),
            block_tables=torch.arange(num_blocks_alloc, dtype=torch.int32).reshape(1, num_blocks_alloc),
            slot_mapping=torch.tensor([[kv_len - 1]], dtype=torch.int64),
            k_cache=kv,
            v_cache=kv,
            index_k_buffer=idx_k,
            index_k_scale_buffer=idx_s,
        )

    def test_valid_and_oob_kv_batch_bounds(self):
        rt = self._dummy_runtime()
        # 1) Exact max boundary passes (2 * 128 = 256)
        info_ok = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=256)
        rt._validate_kv_batch_bounds(torch.tensor([255], dtype=torch.int64), info_ok)

        # 2) kv_seq_len exceeding allocated capacity raises ValueError
        info_kv_oob = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=256)
        info_kv_oob.kv_seq_len.fill_(257)
        with self.assertRaisesRegex(ValueError, "kv_seq_len out of valid range"):
            rt._validate_kv_batch_bounds(torch.tensor([255], dtype=torch.int64), info_kv_oob)

        # 3) Negative or OOB slot_mapping raises ValueError
        info_slot_oob = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=10)
        info_slot_oob.slot_mapping.fill_(256)
        with self.assertRaisesRegex(ValueError, "slot_mapping out of range"):
            rt._validate_kv_batch_bounds(torch.tensor([9], dtype=torch.int64), info_slot_oob)
        info_slot_neg = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=10)
        info_slot_neg.slot_mapping.fill_(-1)
        with self.assertRaisesRegex(ValueError, "slot_mapping out of range"):
            rt._validate_kv_batch_bounds(torch.tensor([9], dtype=torch.int64), info_slot_neg)

        # 4) OOB block_tables raises ValueError
        info_bt_oob = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=10)
        info_bt_oob.block_tables[0, 1] = 2
        with self.assertRaisesRegex(ValueError, "block_tables index out of range"):
            rt._validate_kv_batch_bounds(torch.tensor([9], dtype=torch.int64), info_bt_oob)

        # 5) OOB positions raises ValueError
        with self.assertRaisesRegex(ValueError, "positions out of range"):
            rt._validate_kv_batch_bounds(torch.tensor([256], dtype=torch.int64), info_ok)

        # 6) index_k_buffer smaller than total_slots raises ValueError
        info_idx_small = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=10)
        info_idx_small.index_k_buffer = [torch.zeros((128, 16), dtype=torch.uint8)]
        with self.assertRaisesRegex(ValueError, "index_k_buffer"):
            rt._validate_kv_batch_bounds(torch.tensor([9], dtype=torch.int64), info_idx_small)

    def test_moe_finalize_routing_workspace_recyclable_policy(self):
        mapping = registry.get_op_mapping("ascendc_moe_finalize_routing_v2")
        self.assertEqual(mapping.io_policy.workspace_input_indices, frozenset({7}))

    def test_weight_loader_fuse_moe_frees_raw_and_preserves_tensors(self):
        args = ModelArgsGLM5(
            num_hidden_layers=1,
            first_k_dense_replace=0,
            n_routed_experts=2,
            moe_intermediate_size=64,
            hidden_size=64,
            tp_size=1,
            tp_rank=0,
        )
        loader = WeightLoader(args, "/nonexistent", include_mtp=False)
        raw = {}
        for eid in range(2):
            prefix = f"model.layers.0.mlp.experts.{eid}."
            raw[prefix + "gate_proj.weight"] = torch.full((64, 32), eid + 1, dtype=torch.uint8)
            raw[prefix + "up_proj.weight"] = torch.full((64, 32), eid + 10, dtype=torch.uint8)
            raw[prefix + "gate_proj.weight_scale"] = torch.full((64, 2), eid + 20, dtype=torch.uint8)
            raw[prefix + "up_proj.weight_scale"] = torch.full((64, 2), eid + 30, dtype=torch.uint8)
            raw[prefix + "down_proj.weight"] = torch.full((64, 32), eid + 40, dtype=torch.uint8)
            raw[prefix + "down_proj.weight_scale"] = torch.full((64, 2), eid + 50, dtype=torch.uint8)
        result = dict(raw)
        loader._fuse_moe(result, raw, device="cpu")
        self.assertEqual(raw, {})
        self.assertIn("model.layers.0.mlp.experts.up_proj.weight", result)
        self.assertEqual(result["model.layers.0.mlp.experts.up_proj.weight"].shape, (2, 128, 32))
        self.assertEqual(result["model.layers.0.mlp.experts.down_proj.weight"].shape, (2, 64, 32))
        for k in list(result):
            self.assertNotIn(".experts.0.", k)
            self.assertNotIn(".experts.1.", k)

    def test_weight_loader_load_preserves_dense_and_moe_weights_without_mtp(self):
        import json
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file

        args = ModelArgsGLM5(
            num_hidden_layers=1,
            first_k_dense_replace=1,
            intermediate_size=64,
            hidden_size=64,
            tp_size=1,
            tp_rank=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            tensors = {
                "model.layers.0.mlp.gate_proj.weight": torch.ones((64, 64), dtype=torch.bfloat16),
                "model.layers.0.mlp.up_proj.weight": torch.full((64, 64), 2.0, dtype=torch.bfloat16),
                "model.layers.0.mlp.down_proj.weight": torch.full((64, 64), 3.0, dtype=torch.bfloat16),
                "model.layers.1.mlp.gate_proj.weight": torch.ones((64, 64), dtype=torch.bfloat16),
            }
            save_file(tensors, str(model_dir / "model.safetensors"))
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: "model.safetensors" for k in tensors}}),
                encoding="utf-8",
            )
            loaded = WeightLoader(args, model_dir, include_mtp=False).load(
                device="cpu", fuse_moe=True, tp_size=1, tp_rank=0
            )
            self.assertIn("model.layers.0.mlp.gate_up_proj.weight", loaded)
            self.assertIn("model.layers.0.mlp.down_proj.weight", loaded)
            self.assertEqual(loaded["model.layers.0.mlp.gate_up_proj.weight"].shape, (128, 64))
            self.assertNotIn("model.layers.1.mlp.gate_proj.weight", loaded)


if __name__ == "__main__":
    unittest.main()
