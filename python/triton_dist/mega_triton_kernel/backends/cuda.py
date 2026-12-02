# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CUDA (GPU) backend implementation for decentralized ``mega_triton_kernel``.

Keeps all CUDA / ``nvshmem`` / ``torch.cuda`` / profiler dependencies lazy so
importing ``mega_triton_kernel`` on non-CUDA platforms (e.g. Ascend NPU) never
requires ``nvshmem`` or CUDA runtime libraries.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import tempfile
from typing import List, Optional

import torch

from ..core.scheduler import enque_tasks
from ..core.task_base import DeviceProp, TaskBase
from .base import DeviceBackend

_LOGGER = logging.getLogger(__name__)


class CudaBackend(DeviceBackend):
    """GPU decentralized megakernel backend (preserves upstream CUDA semantics)."""

    name = "cuda"

    def get_device_prop(self) -> DeviceProp:
        num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
        return DeviceProp(NUM_SMS=num_sms, backend=self.name)

    def init_distributed(self, builder) -> None:
        if builder.world_size > 1:
            builder.barrier_all_intra_node_buf = self.create_symm_tensor(
                builder, [builder.world_size], torch.int32
            )
            builder.barrier_all_intra_node_buf.zero_()
            torch.distributed.barrier()
        else:
            builder.barrier_all_intra_node_buf = None

    def create_symm_tensor(self, builder, shape, dtype) -> torch.Tensor:
        from triton_dist.utils import nvshmem_create_tensor

        tensor = nvshmem_create_tensor(shape, dtype)
        builder.all_symm_tensors.append(tensor)
        return tensor

    def is_multicast_ptr(self, tensor: torch.Tensor) -> bool:
        import nvshmem
        import nvshmem.core

        return nvshmem.bindings.mc_ptr(nvshmem.core.Teams.TEAM_NODE, tensor.data_ptr()) != 0

    def compile(self, builder, megakernel_tasks: List[TaskBase]) -> Optional[str]:
        num_sms = 1 if builder._enable_runtime_scheduler else builder.device_prop.NUM_SMS
        builder.wq_tensor, builder.num_tasks_tensor, builder.scoreboard, builder.task_deps_tensor = enque_tasks(
            num_sms,
            megakernel_tasks,
            "round_robin",
            enable_dependency_opt=not builder._enable_runtime_scheduler,
        )
        builder.scoreboard = torch.zeros(
            (builder.max_layer_id + 1, builder.max_task_id + 1, builder.MAX_NUM_TILES_PER_OP),
            dtype=torch.int32,
            device=torch.cuda.current_device(),
        )

        src, task_types_to_str = builder._code_generator.generate_code(
            builder.megakernel_tasks, builder._codegen_options, backend=self.name
        )
        builder._dsl_src = src
        _LOGGER.debug("%s", src)
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tmp:
            tmp.write(src.encode("utf-8"))
            tmp_path = tmp.name

        module_name = os.path.basename(tmp_path)[:-3]
        spec = importlib.util.spec_from_file_location(module_name, tmp_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        builder._gen_kernel = module.MEGA_TRITON_KERNEL
        builder.task_types_to_str = task_types_to_str

        max_num_profile_slots = (builder.wq_tensor.shape[0] + 4) * builder.device_prop.NUM_SMS * 4
        _LOGGER.debug("max_num_profile_slots = %d", max_num_profile_slots)
        if builder._enable_profiling:
            from triton_dist.tools.profiler import alloc_profiler_buffer

            builder.profile_buf = alloc_profiler_buffer(max_num_profile_slots)
        else:
            builder.profile_buf = None
        return src

    def dump_trace(self, builder, trace_file_prefix: str = "MEGA_KERNEL_TRACE") -> None:
        if builder._enable_profiling:
            from triton_dist.tools.profiler import export_to_perfetto_trace

            profiler_dir = os.environ.get("MEGA_KERNEL_PRODILER_DIR", "./prof")
            os.makedirs(profiler_dir, exist_ok=True)
            trace_file = os.path.join(profiler_dir, f"{trace_file_prefix}_RANK_{builder.rank}")
            export_to_perfetto_trace(builder.profile_buf, builder.task_types_to_str, trace_file)
        else:
            _LOGGER.warning("profiler not enabled, please set enable_profiling=True")

    def run(self, builder) -> None:
        grid = lambda META: (builder.device_prop.NUM_SMS, )
        work_queue_start = torch.empty((1, ), dtype=torch.int32, device=torch.cuda.current_device())
        if builder._enable_runtime_scheduler:
            work_queue_start.fill_(0)
        if builder._enable_profiling:
            from triton_dist.tools.profiler import reset_profiler_buffer

            assert builder.profile_buf is not None
            reset_profiler_buffer(builder.profile_buf)
            builder._gen_kernel[grid](
                builder.profile_buf,
                work_queue_start,
                builder.wq_tensor,
                builder.num_tasks_tensor,
                builder.scoreboard,
                builder.task_deps_tensor,
                INT_PER_DEPS=builder.task_deps_tensor.shape[1],
                INT_PER_TASK=builder.wq_tensor.shape[2],
                MAX_TASK_ID=builder.scoreboard.shape[1],
                MAX_NUM_TILES_PER_OP=builder.scoreboard.shape[2],
                MAX_NUM_TENSOR_DIMS=builder._max_tensor_dim,
                NUM_SMS=builder.device_prop.NUM_SMS,
                num_warps=builder.num_warps,
            )
        else:
            builder._gen_kernel[grid](
                work_queue_start,
                builder.wq_tensor,
                builder.num_tasks_tensor,
                builder.scoreboard,
                builder.task_deps_tensor,
                INT_PER_DEPS=builder.task_deps_tensor.shape[1],
                INT_PER_TASK=builder.wq_tensor.shape[2],
                MAX_TASK_ID=builder.scoreboard.shape[1],
                MAX_NUM_TILES_PER_OP=builder.scoreboard.shape[2],
                MAX_NUM_TENSOR_DIMS=builder._max_tensor_dim,
                NUM_SMS=builder.device_prop.NUM_SMS,
                num_warps=builder.num_warps,
            )
        builder.scoreboard.zero_()

    def finalize(self, builder) -> None:
        if builder.all_symm_tensors:
            from triton_dist.utils import nvshmem_free_tensor_sync

            for ten in builder.all_symm_tensors:
                nvshmem_free_tensor_sync(ten)


__all__ = ["CudaBackend"]
