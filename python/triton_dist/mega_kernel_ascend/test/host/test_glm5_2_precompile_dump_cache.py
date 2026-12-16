# CONDITION: ASCEND
"""Host unit test verifying GLM5.2 target & MTP graph cache keys separate dump vs non-dump."""

from dataclasses import dataclass
import inspect
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import (
    Glm52Runtime, ModelCache, RuntimeModelBuilder,
)
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.modules.glm5_2_mtp_graph import (
    Glm52MTPGraphCacheKey, Glm52MTPGraphRunner,
)
from triton_dist.mega_kernel_ascend.test.models import test_glm5_2_golden_pipeline as golden_pipe


class _FakeBuilder:
    def __init__(self, dump_flag: bool):
        self.dump_flag = dump_flag
        self.dumped_dirs: list[str] = []
        self.ran = 0

    def compile_pipeline(self, dump_dir=None, *, outputs=()):
        self.write_dump_artifacts(dump_dir)

    def write_dump_artifacts(self, dump_dir):
        if dump_dir:
            self.dumped_dirs.append(str(dump_dir))

    def resolve(self, value):
        return value

    def compilation_report(self):
        return {"prepared": True, "dump": self.dump_flag}

    def run_pipeline(self, **_kwargs):
        self.ran += 1

    def update_external_addrs(self, *_args, **_kwargs):
        pass

    def close(self):
        pass


class _FakeRuntime(Glm52Runtime):
    def __init__(self):
        self.args = NS(tp_size=1, tp_rank=0, hidden_size=8, ep_size=1)
        self.ep_size = 1
        self.communication = NS(world_size=1)
        self.mtp_args = NS(num_nextn_predict_layers=1)
        self.context = NS(device=torch.device("cpu"), outputs={"logits": torch.zeros(1, 8)})
        self.cache = ModelCache(8)
        self.mtp_cache = ModelCache(8)
        self._replay_inputs = {}
        self._replay_binding_signatures = {}
        self._collective_keys = {}
        self._mtp_indices = {}
        self._mtp_only = False
        self.captured_dump_flags: list[bool] = []
        self.model = None
        self.mtp_model = None
        self.last_outputs = {}
        self.last_builder = None

    def _builder(self):
        b = _FakeBuilder(False)
        self._pending_builder = b
        return b

    def _capture_forward(self, builder, input_ids, info, *, intermediate_tensors=None,
                         inputs_embeds=None, dump=False):
        builder.dump_flag = bool(dump)
        self.captured_dump_flags.append(bool(dump))
        return NS(), self.context.outputs["logits"]

    def _graph_cache_key(self, ids, info):
        return (("layout", int(ids.numel())), ("binding", id(info)))


class TestPrecompileDumpCache(unittest.TestCase):
    def test_target_cache_separates_dump_mode_and_writes_on_hit(self):
        rt = _FakeRuntime()
        ids = torch.tensor([1, 2], dtype=torch.int32)
        pos = torch.tensor([0, 1], dtype=torch.int64)
        @dataclass
        class _Info:
            pass
        info = _Info()

        # Non-dump precompile populates dump=False entry
        r_no_dump = rt.prepare_forward_graph(ids, pos, info=info, dump=False)
        self.assertEqual(r_no_dump["dump"], False)
        self.assertEqual(len(rt.cache.entries), 1)
        self.assertEqual(rt.captured_dump_flags, [False])

        # Calling forward(dump_dir=...) MUST NOT hit the non-dump entry!
        with tempfile.TemporaryDirectory() as d1:
            rt.forward(ids, pos, info=info, dump_dir=d1)
        self.assertEqual(len(rt.cache.entries), 2)
        self.assertEqual(rt.captured_dump_flags, [False, True])

        # Precompiling with dump=True hits cleanly when forward(dump_dir=...) runs, and writes artifacts
        rt2 = _FakeRuntime()
        r_dump = rt2.prepare_forward_graph(ids, pos, info=info, dump=True)
        self.assertEqual(r_dump["dump"], True)
        with tempfile.TemporaryDirectory() as d2:
            rt2.forward(ids, pos, info=info, dump_dir=d2)
            self.assertEqual(len(rt2.cache.entries), 1)
            self.assertEqual(rt2.captured_dump_flags, [True])
            entry = next(iter(rt2.cache.entries.values()))
            self.assertEqual(entry.builder.dumped_dirs, [d2])

    def test_mtp_cache_key_includes_dump_enabled(self):
        k0 = Glm52MTPGraphCacheKey(1, 2, 1, 1, 0, 0, False, False)
        k1 = Glm52MTPGraphCacheKey(1, 2, 1, 1, 0, 0, False, True)
        self.assertNotEqual(k0, k1)
        self.assertNotEqual(k0.hash(), k1.hash())

        rt = _FakeRuntime()
        runner = Glm52MTPGraphRunner(None, runtime=rt)
        self.assertTrue(hasattr(RuntimeModelBuilder, "write_dump_artifacts"))
        src = inspect.getsource(golden_pipe._precompile_td_dispatches)
        self.assertIn("dump_dir=dump_dir", src)
        del runner

    def test_sync_recapture_discards_cache_on_all_ranks(self):
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.symmetric_memory import SymmetricMemory
        calls = []

        class _FakeStore:
            def __init__(self, peers):
                self.peers = peers
            def _exchange(self, kind, payload):
                calls.append((kind, payload))
                return list(self.peers)

        sym0 = object.__new__(SymmetricMemory)
        sym0.world_size = 2
        sym0._exchange = _FakeStore([{"recapture": True, "error": None}, {"recapture": False, "error": None}])._exchange
        self.assertTrue(sym0.sync_recapture(False))
        self.assertEqual(calls, [("recapture", {"recapture": False, "error": None})])


if __name__ == "__main__":
    unittest.main()
