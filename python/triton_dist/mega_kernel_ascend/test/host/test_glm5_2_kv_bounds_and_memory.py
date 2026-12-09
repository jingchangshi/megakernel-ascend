# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host unit tests for GLM 5.2 KV batch bounds, workspace recycling, and weight loader cleanup."""

from __future__ import annotations

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import (
    MOE_FINALIZE_WORKSPACE_PLACEHOLDER_BYTES,
    ReferenceModelBuilder,
    ShapeTensor,
    moe_finalize_routing_v2_workspace_bytes,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ForwardBatchInfo,
    ModelArgsGLM5,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    Glm52Runtime,
    RuntimeModelBuilder,
    RuntimePlan,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.symmetric_memory import SymmetricMemory
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.weight_loader import WeightLoader
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions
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

        # 7) Valid -1 suffix padding on unused block_tables columns is accepted
        info_pad = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=1)
        info_pad.num_blocks = 1
        info_pad.block_tables = torch.tensor([[0, -1, -1]], dtype=torch.int32)
        rt._validate_kv_batch_bounds(torch.tensor([0], dtype=torch.int64), info_pad)

        # -1 inside active prefix still raises
        info_active_neg = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=130)
        info_active_neg.num_blocks = 2
        info_active_neg.block_tables = torch.tensor([[0, -1]], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "block_tables index out of range"):
            rt._validate_kv_batch_bounds(torch.tensor([129], dtype=torch.int64), info_active_neg)

        # 8) OOB info.index_rope_positions against RoPE cache raises ValueError
        info_rope_oob = self._valid_info(num_blocks_alloc=2, block_size=128, kv_len=10)
        info_rope_oob.index_cos_sin_cache = torch.zeros((64, 64), dtype=torch.bfloat16)
        info_rope_oob.index_rope_positions = torch.tensor([64], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "index_rope_positions out of range"):
            rt._validate_kv_batch_bounds(torch.tensor([9], dtype=torch.int64), info_rope_oob)

    def test_moe_finalize_routing_workspace_recyclable_policy(self):
        mapping = registry.get_op_mapping("ascendc_moe_finalize_routing_v2")
        self.assertEqual(mapping.io_policy.workspace_input_indices, frozenset({7}))
        self.assertEqual(moe_finalize_routing_v2_workspace_bytes(), 0)
        self.assertEqual(MOE_FINALIZE_WORKSPACE_PLACEHOLDER_BYTES, 64)

        builder = ReferenceModelBuilder(
            hardware=HardwareProfile.pinned("950"),
            tiling_options=TilingOptions(prune=False),
            execution_backend="decentralized",
        )
        self.addCleanup(builder.finalize)
        x = ShapeTensor((8, 6144), torch.bfloat16)
        rows = ShapeTensor((8,), torch.int32)
        ids = ShapeTensor((1, 8), torch.int32)
        scales = ShapeTensor((1, 8), torch.float32)
        builder.make_moe_finalize_routing_v2(x, rows, ids, scales)
        node = builder._graph._nodes[0]
        ws_arg = node.io_tensors[0][7]
        self.assertEqual(tuple(ws_arg.shape), (32,))
        self.assertEqual(ws_arg.dtype, torch.bfloat16)
        self.assertEqual(int(ws_arg.numel()) * int(ws_arg.dtype.itemsize), 64)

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

    def test_dynamic_quant_v2_runtime_adapter_uses_asymmetric_default(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime_adapters import (
            RuntimeProviderBuilder,
        )

        builder = RuntimeProviderBuilder(
            tensor_allocator=None,
            op_backends={"dynamic_quant_v2": "td"},
        )
        self.addCleanup(builder.finalize)
        with patch(
            "triton_dist.mega_kernel_ascend.models_blade.model_builder.ModelBuilder.make_dynamic_quant_v2",
            return_value=0,
        ) as td_dq:
            x = torch.empty((2, 16), dtype=torch.bfloat16)
            builder.make_dynamic_quant_v2(x)
        td_dq.assert_called_once()
        self.assertIs(td_dq.call_args.kwargs["is_symmetrical"], False)

    def test_sync_recapture_propagates_peer_error_without_deadlock(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.symmetric_memory import SymmetricMemory

        sym_ok = object.__new__(SymmetricMemory)
        sym_ok.world_size = 2
        sym_ok._exchange = lambda _k, payload: [payload, {"recapture": False, "error": "peer bad replay"}]
        with self.assertRaisesRegex(RuntimeError, "peer bad replay"):
            sym_ok.sync_recapture(False)

        sym_err = object.__new__(SymmetricMemory)
        sym_err.world_size = 2
        sym_err._exchange = lambda _k, payload: [{"recapture": False, "error": None}, payload]
        self.assertFalse(sym_err.sync_recapture(False, error="local bad replay"))

    def test_cross_rank_preparation_runs_before_rendezvous_and_verifies_descriptors(self):
        events: list[str] = []

        class _FakeComm:
            def __init__(self, fail_mismatch: bool = False):
                self.fail_mismatch = fail_mismatch
                self.barrier_calls = 0
                self.quarantine_calls = 0

            def verify_ready_descriptors(self, descriptors=()):
                self.barrier_calls += 1
                events.append(f"verify_ready:{len(descriptors)}")
                if self.fail_mismatch:
                    raise RuntimeError("TP collective[0] field 'stage_offset' differs across ranks")

            def quarantine(self):
                self.quarantine_calls += 1

        class _FakeBuilder(RuntimeModelBuilder):
            def __init__(self, fail_prepare: bool = False, fail_mismatch: bool = False):
                self._session_closed = False
                self._memory_closed = False
                self._session_quarantined = False
                self._compiled = True
                self._runtime_frozen = False
                self._prepared_launch = None
                self._prepared_run = None
                self._dump_dir = None
                self._prepared_memory = NS(close=lambda: events.append("memory_close"))
                self._runtime_session = None
                self._world_size = 2
                self._rank = 0
                self._callback_metadata = {}
                self.runtime_plan = RuntimePlan(execution_backend="decentralized")
                self.communication = _FakeComm(fail_mismatch=fail_mismatch)
                self.fail_prepare = fail_prepare
                self.run_calls = 0
                self.run_prepared_calls = 0

            def prepare_runtime(self, **_kwargs):
                events.append("prepare_runtime")
                if self.fail_prepare:
                    raise ValueError("simulated graph preparation failure")
                self._prepared_run = object()
                self._runtime_session = NS(
                    close=lambda: events.append("session_close"),
                    runtime_report=lambda: {
                        "collective_descriptors": (
                            {
                                "model_op_id": 0,
                                "op_type": "ascendc_all_reduce",
                                "spec_name": "ar",
                                "tile_count": 2,
                                "world_size": 2,
                                "planned_collective": True,
                                "workers": [[0, 0, "aiv0"], [1, 0, "aiv1"]],
                                "stage_pool": 3,
                                "stage_offset": 0,
                                "stage_bytes": 4096,
                                "flags_pool": 4,
                                "flags_offset": 0,
                                "flags_bytes": 1024,
                            },
                        )
                    },
                )

            def run(self, **_kwargs):
                events.append("run")
                self.run_calls += 1

            def run_prepared(self, **_kwargs):
                events.append("run_prepared")
                self.run_prepared_calls += 1

            def _freeze_runtime(self):
                self._runtime_frozen = True

        b = _FakeBuilder()
        b.run_pipeline(device_id=0)
        self.assertEqual(events, ["prepare_runtime", "verify_ready:1", "run"])
        b.run_pipeline(device_id=0)
        self.assertEqual(events, ["prepare_runtime", "verify_ready:1", "run", "run_prepared"])
        self.assertEqual(b.communication.barrier_calls, 1)

        events.clear()
        b_fail = _FakeBuilder(fail_prepare=True)
        with self.assertRaisesRegex(ValueError, "simulated graph preparation failure"):
            b_fail.run_pipeline(device_id=0)
        self.assertEqual(events, ["prepare_runtime", "memory_close"])
        self.assertEqual(b_fail.communication.barrier_calls, 0)
        self.assertEqual(b_fail.run_calls, 0)
        self.assertTrue(b_fail._session_closed)

        events.clear()
        b_mis = _FakeBuilder(fail_mismatch=True)
        with self.assertRaisesRegex(RuntimeError, "stage_offset"):
            b_mis.run_pipeline(device_id=0)
        self.assertEqual(events, ["prepare_runtime", "verify_ready:1", "session_close", "memory_close"])
        self.assertEqual(b_mis.run_calls, 0)
        self.assertTrue(b_mis._session_closed)
        self.assertIsNone(b_mis._runtime_session)
        self.assertIsNone(b_mis._prepared_run)
        with self.assertRaisesRegex(RuntimeError, "builder is closed"):
            b_mis.run_pipeline(device_id=0)
        with self.assertRaisesRegex(RuntimeError, "builder is closed"):
            RuntimeModelBuilder.run_prepared(b_mis, device_id=0)
        with self.assertRaisesRegex(RuntimeError, "builder is closed"):
            RuntimeModelBuilder.run(b_mis, device_id=0)
        self.assertEqual(b_mis.run_calls, 0)
        self.assertEqual(b_mis.run_prepared_calls, 0)

        class _MemStore:
            def __init__(self):
                self.data = {}
            def set(self, k, v):
                self.data[k] = v
            def wait(self, keys):
                assert all(k in self.data for k in keys)
            def get(self, k):
                return self.data[k]
            def add(self, k, inc):
                self.data[k] = self.data.get(k, 0) + inc
                return self.data[k]
            def delete_key(self, k):
                self.data.pop(k, None)

        import json

        shared_store = _MemStore()
        s0 = SymmetricMemory.__new__(SymmetricMemory)
        s0.rank, s0.world_size, s0._store, s0._host_sequence = 0, 2, shared_store, 0
        s1 = SymmetricMemory.__new__(SymmetricMemory)
        s1.rank, s1.world_size, s1._store, s1._host_sequence = 1, 2, shared_store, 0
        d0 = [{
            "model_op_id": 0, "op_type": "ascendc_all_reduce", "spec_name": "ar",
            "tile_count": 2, "world_size": 2, "planned_collective": True,
            "workers": [[0, 0, "aiv0"], [1, 0, "aiv1"]],
            "stage_pool": 3, "stage_offset": 0, "stage_bytes": 4096,
            "flags_pool": 4, "flags_offset": 0, "flags_bytes": 1024,
        }]
        shared_store.set("host/0/0", json.dumps(("ready", d0)).encode("utf-8"))
        s0._host_sequence = 1
        d1_bad = [{**d0[0], "stage_offset": 8192}]
        with self.assertRaisesRegex(RuntimeError, "stage_offset"):
            s1.verify_ready_descriptors(d1_bad)


if __name__ == "__main__":
    unittest.main()
