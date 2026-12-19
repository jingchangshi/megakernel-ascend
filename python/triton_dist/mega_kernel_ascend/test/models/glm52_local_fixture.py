"""Checkpoint and Golden adapter for the local logical TP diagnostic."""

import copy
from pathlib import Path


def _disable_blockrt_communication():
    """Install Golden's local-TP lower-bound communication shims.

    This is a diagnostic mode only. It bypasses BlockRT SHMEM all-reduce and
    keeps parallel-linear results local, so outputs are intentionally not
    TP-equivalent and the normal comparison is expected to fail.
    """
    import torch
    import shmem
    import blockrt.dist.utils as blockrt_dist
    from blockrt.models.glm_5_2 import communicator, linear

    blockrt_dist.init_shemm = lambda *args, **kwargs: None
    shmem.aclshmem_finalize = lambda: None
    communicator.AllReduce.forward = lambda self, value: value

    def local_parallel_linear(self, hidden):
        if self.major == "row":
            if self.dtype == torch.bfloat16:
                return torch.ops.mk_ascendc.matmul(hidden, self.weight)
            return torch.ops.mk_ascendc.matmul_mxfp8(hidden, self.weight)
        return torch.ops.mk_ascendc.matmul_colmajor(
            hidden, self.weight, self.world_size)

    linear.ParallelLinear.forward = local_parallel_linear


def _expand_layer_weights(weights, base_layers, logical_layers):
    """Repeat the available checkpoint layers for a local logical-layer run."""
    if logical_layers <= base_layers:
        return weights

    def clone(value):
        if getattr(value, "device", None) is not None and value.device.type == "npu":
            import ctypes
            import torch_npu

            fmt = torch_npu.get_npu_format(value)
            if fmt not in (0, 2):
                copied = torch_npu.empty_with_format(
                    tuple(value.shape), dtype=value.dtype, device=value.device,
                    acl_format=fmt)
                size = value.untyped_storage().nbytes()
                if copied.untyped_storage().nbytes() < size:
                    raise RuntimeError("internal-format weight clone storage is too small")
                acl = ctypes.CDLL("libascendcl.so")
                acl.aclrtMemcpy.argtypes = [
                    ctypes.c_void_p, ctypes.c_size_t,
                    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                ]
                status = acl.aclrtMemcpy(
                    copied.data_ptr(), size, value.data_ptr(), size, 3)
                if status:
                    raise RuntimeError(f"internal-format weight clone failed: {status}")
                return copied
        return value.clone() if hasattr(value, "clone") else value

    result = {key: value for key, value in weights.items()
              if not key.startswith("model.layers.")}
    for layer in range(logical_layers):
        source = layer if layer < 3 else 3 + (layer - 3) % max(1, base_layers - 3)
        source_prefix = f"model.layers.{source}."
        target_prefix = f"model.layers.{layer}."
        for key, value in weights.items():
            if key.startswith(source_prefix):
                target = target_prefix + key[len(source_prefix):]
                result[target] = clone(value) if layer >= base_layers else value
    return result


def _install_logical_local_loader(kind, checkpoint, target_path, logical_layers):
    """Patch worker-local loaders to expand a smaller checkpoint in memory."""
    base_layers = int(checkpoint["num_hidden_layers"])
    target_path = Path(target_path).resolve()

    if kind == "blockrt":
        from blockrt.models.glm_5_2 import weight_loader

        original = weight_loader.load_glm5_2_weights

        def load(path, model_args=None, **kwargs):
            # The logical-layer expansion applies only to the target
            # checkpoint. MTP uses a standalone NextN-only checkpoint whose
            # layer numbers have already been renumbered to zero.
            if Path(path).resolve() != target_path:
                return original(path, model_args, **kwargs)
            reduced = copy.copy(model_args)
            reduced.num_hidden_layers = base_layers
            weights = original(path, reduced, **kwargs)
            return _expand_layer_weights(weights, base_layers, logical_layers)

        weight_loader.load_glm5_2_weights = load
        return

    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime

    original_args = runtime.load_model_args
    original_weights = runtime.load_glm5_2_weights

    def load_args(path, *, layers=None, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0):
        if Path(path).resolve() != target_path:
            return original_args(path, layers=layers, tp_size=tp_size, tp_rank=tp_rank,
                                 ep_size=ep_size, ep_rank=ep_rank)
        result = original_args(path, layers=base_layers, tp_size=tp_size, tp_rank=tp_rank,
                               ep_size=ep_size, ep_rank=ep_rank)
        result.num_hidden_layers = logical_layers
        return result

    def load_weights(path, model_args=None, **kwargs):
        if Path(path).resolve() != target_path:
            return original_weights(path, model_args, **kwargs)
        reduced = copy.copy(model_args)
        reduced.num_hidden_layers = base_layers
        weights = original_weights(path, reduced, **kwargs)
        return _expand_layer_weights(weights, base_layers, logical_layers)

    runtime.load_model_args = load_args
    runtime.load_glm5_2_weights = load_weights
