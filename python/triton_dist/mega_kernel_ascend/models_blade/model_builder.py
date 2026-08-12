# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# ModelBuilder for Blade megakernel route (independent of GPU scoreboard path).
#
# Relationship to ``mega_kernel_ascend.models.ModelBuilder``:
# - ``models``: subclasses CUDA ``mega_triton_kernel`` builder (TaskBase +
#   scoreboard + enque_tasks), with NPU device stubs.
# - ``models_blade`` (this file): no TaskBase/scoreboard; make_* appends a Graph
#   node (op_id = node index) and maps it to a named compute; compile() emits
#   if/elif megakernel source for blade/customOp. Shares only Graph / OpGraph
#   helpers with the upstream stack.
#
# make_* appends a Graph node; op_id is that node's enumeration index.
# compile() emits if/elif on op_id -> named compute; OpGraph export for Add/Matmul.
from __future__ import annotations

from typing import Callable, Dict, Optional

import torch

from triton_dist.mega_kernel_ascend.core.code_generator import CodeGenerator
from triton_dist.mega_kernel_ascend.kernels.elementwise import add_compute
from triton_dist.mega_kernel_ascend.kernels.matmul import matmul_compute
from triton_dist.mega_triton_kernel.core.graph import Graph


class ModelBuilder:
    """Registers ops via make_*; compile() builds op_id -> compute dispatch.

    ``op_id`` is the Graph node index (0-based enumeration), same as OpGraph
    ``OpNode.id``. Each ``make_*`` call adds one node and one dispatch entry.
    """

    def __init__(self, num_warps: int = 4):
        self.num_warps = num_warps
        self._code_generator = CodeGenerator()
        self._op_table: Dict[int, Callable] = {}
        self._dsl_src: Optional[str] = None
        self._graph = Graph()

    def _register_op(self, fn: Callable, op_type: str, io_tensors, extra_params) -> int:
        """Append a Graph node and map its index to ``fn`` for megakernel dispatch."""
        self._graph.new_node(
            tasks=[],
            op_type=op_type,
            io_tensors=io_tensors,
            extra_params=extra_params,
        )
        op_id = len(self._graph._nodes) - 1
        self._op_table[op_id] = fn
        return op_id

    def declare_tensor(self, tensor: torch.Tensor, name: str, pool_hint: int = 0,
                       external_addr: int = 0) -> None:
        """Pre-declare a tensor for :meth:`build_opgraph` export metadata."""
        self._graph.declare_tensor(tensor, name, pool_hint=pool_hint,
                                   external_addr=external_addr)

    def make_add(self, lhs: torch.Tensor, rhs: torch.Tensor, out: torch.Tensor,
                 block: int = 256, op_name: str = "Add") -> int:
        """Register an add Graph node + blade dispatch entry.

        Returns ``op_id`` (= Graph node index).
        """
        del block  # tiling schema TODO: wire into blade task/tiling buffers
        assert lhs.shape == rhs.shape == out.shape
        return self._register_op(
            add_compute,
            op_name,
            [[lhs, rhs], [out]],
            {
                "opgraph_op_name": op_name,
                "opgraph_omit_attrs": True,
                "opgraph_omit_deps": True,
            },
        )

    def make_matmul(self, a: torch.Tensor, b: torch.Tensor, output: torch.Tensor,
                    layer_id: int = 0, op_name: str = "Matmul") -> int:
        """Register ``output = a @ b`` as a Graph node + blade dispatch entry.

        Returns ``op_id`` (= Graph node index).
        ``op_name`` is the wire op type/name (``Matmul`` / ``matmulA5``).
        """
        del layer_id
        assert a.ndim == 2 and b.ndim == 2 and output.ndim == 2
        assert a.shape[1] == b.shape[0]
        assert output.shape[0] == a.shape[0] and output.shape[1] == b.shape[1]
        return self._register_op(
            matmul_compute,
            op_name,
            [[a, b], [output]],
            {
                "opgraph_op_name": op_name,
                "opgraph_omit_attrs": True,
                "opgraph_omit_deps": True,
            },
        )

    def build_opgraph(self) -> bytes:
        from triton_dist.mega_triton_kernel.core.op_graph import (
            build_opgraph_from_graph, serialize_opgraph)
        return serialize_opgraph(build_opgraph_from_graph(self._graph))

    def save_opgraph(self, path: str) -> None:
        from triton_dist.mega_triton_kernel.core.op_graph import (
            build_opgraph_from_graph, save_opgraph_to_file)
        save_opgraph_to_file(build_opgraph_from_graph(self._graph), path)

    def compile(self) -> str:
        """Generate megakernel source from registered make_* compute fns."""
        self._dsl_src = self._code_generator.generate_code(self._op_table)
        return self._dsl_src

    def run(self, callback_path=None, block_dim=24, aicpu_block_dim=1, device_id=0):
        # Launch / customOp wiring still TODO (blade runtime).
        del callback_path, block_dim, aicpu_block_dim, device_id
        if self._dsl_src is None:
            raise RuntimeError("call compile() before run()")

    def finalize(self) -> None:
        pass
