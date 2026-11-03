"""Checkpoint preprocessing into the reference AscendC parameter layouts."""
import torch


def pack_mxfp8_nz(weight):
    """Pack logical FP8 ``[N,K]`` weights for the native MXFP8 matmul.

    The A5 cube entry consumes ``[N/32,K/16,16,32]``.  Checkpoints keep the
    same values in ordinary output-major ``[N,K]`` storage, so this conversion
    is deliberately performed once while binding the parameter.
    """
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        raise ValueError("logical MXFP8 weight must be FP8 [N,K]")
    n, k = map(int, weight.shape)
    if n % 32 or k % 16:
        raise ValueError("MXFP8 NZ layout requires N%32=0 and K%16=0")
    return weight.reshape(n // 32, 32, k // 16, 16).permute(
        0, 2, 3, 1).contiguous()


def _source(weights, name):
    """Resolve exact canonical keys and the documented scale-inverse spelling."""
    if name in weights:
        return weights[name], name
    if name.endswith(".weight_scale") and name + "_inv" in weights:
        return weights[name + "_inv"], name + "_inv"
    raise KeyError(f"required GLM5.2 checkpoint parameter is missing: {name}")


def _pack_reference_w4(value, shape, device):
    """Use the reference's dtype-aware FP4 ND-to-NZ device conversion."""
    if value.dtype not in (torch.uint8, torch.int8):
        raise ValueError("reference W4 requires packed nibble bytes")
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.ndim != 3:
        raise ValueError("reference W4 source must be packed ND [E,N,K/2]")
    groups, n, half_k = map(int, value.shape)
    if n % 16 or half_k % 32 or shape != (groups, half_k // 32, n // 16, 16, 32):
        raise ValueError(f"W4 checkpoint shape {tuple(value.shape)} disagrees with reference layout {shape}")
    if device is None or torch.device(device).type != "npu":
        raise NotImplementedError("reference W4 packing requires the dtype-aware NPU format cast")
    import torch_npu
    value = value.contiguous().view(torch.uint8).to(device)
    value = torch_npu.npu_format_cast(
        value, 29, customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2)
    # Preserve the opaque FP4 NZ storage descriptor, just as the reference
    # loader does. A generic contiguous/copy after this can repack its bytes.
    return value.reshape(shape)


def convert_parameter(weights, spec, *, device=None):
    """Convert a parameter using its declared layout; ambiguous representations fail."""
    name, shape, layout = spec.name, spec.shape, spec.layout
    if layout in ("mla_kc", "mla_vc"):
        base = name.rsplit(".", 1)[0] + ".kv_b_proj.weight"
        value, source = _source(weights, base)
        heads = shape[0]
        latent = shape[-1] if layout == "mla_kc" else shape[1]
        if value.ndim != 2 or value.shape[1] != latent or value.shape[0] % heads:
            raise ValueError(f"invalid KV-B shape for {name}: {tuple(value.shape)}")
        combined = value.reshape(heads, -1, latent)
        if layout == "mla_kc":
            value = combined[:, :shape[1], :]
        else:
            value = combined[:, -shape[2]:, :].transpose(1, 2)
    else:
        value, source = _source(weights, name)
        if layout == "kn":
            if tuple(value.shape) != (shape[1], shape[0]):
                raise ValueError(f"{name}: expected checkpoint [N,K], got {tuple(value.shape)}")
            value = value.transpose(0, 1)
        elif layout == "mxfp8":
            if value.ndim == 2:
                value = pack_mxfp8_nz(value)
        elif layout == "reference_w4":
            value = _pack_reference_w4(value, shape, device)
            if tuple(value.shape) != shape or value.dtype != spec.dtype:
                raise ValueError(f"{name}: dtype-aware W4 conversion changed the packed byte contract")
            return value, source
        elif layout == "mxscale":
            # E8M0 is an encoding, never a numerically converted exponent byte.
            if value.dtype not in (torch.uint8, torch.int8, getattr(torch, "float8_e8m0fnu", None)):
                raise ValueError(f"{name}: expected encoded E8M0 bytes, got {value.dtype}")
            value = value.contiguous().view(torch.uint8)
            row_shape, width = shape[:-2], shape[-2] * shape[-1]
            logical_shapes = {row_shape + (width,), row_shape + (width - 1,), shape}
            if len(row_shape) > 1 and row_shape[0] == 1:
                logical_shapes.update((row_shape[1:] + (width,), row_shape[1:] + (width - 1,)))
            if tuple(value.shape) not in logical_shapes:
                raise ValueError(f"{name}: expected output-major scale rows, got {tuple(value.shape)}")
            if value.numel() != _numel(shape):
                rows, width = _numel(shape[:-2]), shape[-2] * shape[-1]
                if value.numel() != rows * (width - 1):
                    raise ValueError(f"{name}: scale byte count disagrees with kernel layout")
                value = torch.cat((value.reshape(rows, width - 1),
                                   torch.full((rows, 1), 127, dtype=torch.uint8, device=value.device)), dim=-1)
            value = value.reshape(shape)
    if tuple(value.shape) != shape:
        raise ValueError(f"{name}: expected reference shape {shape}, got {tuple(value.shape)}")
    if layout in ("reference_w4", "mxscale") and value.dtype != spec.dtype:
        raise ValueError(f"{name}: encoded bytes must not be numerically cast")
    if spec.dtype == torch.float8_e4m3fn and value.dtype != spec.dtype:
        raise ValueError(f"{name}: FP8 data needs its original quantization and scale")
    value = value.to(spec.dtype).contiguous()
    if device is not None:
        value = value.to(device).contiguous()
    return value, source


def _numel(shape):
    """Count expected physical scalar elements without allocating a tensor."""
    result = 1
    for extent in shape:
        result *= extent
    return result
