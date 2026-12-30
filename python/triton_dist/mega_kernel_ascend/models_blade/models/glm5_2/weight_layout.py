"""GLM5.2 checkpoint weight derivers and layout re-exports."""
from ...weights.layouts import (
    _numel,
    _pack_reference_w4,
    _source,
    convert_parameter,
    pack_mxfp8_nz,
    register_weight_deriver,
)


def _derive_mla_kv_b(weights, spec):
    """Slice MLA ``w_kc`` / ``w_vc`` from packed ``kv_b_proj.weight``."""
    name, shape, layout = spec.name, spec.shape, spec.layout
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
    return value, source


register_weight_deriver(
    "mla_kc", _derive_mla_kv_b, source_consumers=("mla_kc", "mla_vc"),
)
register_weight_deriver(
    "mla_vc", _derive_mla_kv_b, source_consumers=("mla_kc", "mla_vc"),
)

__all__ = [
    "pack_mxfp8_nz",
    "convert_parameter",
    "register_weight_deriver",
    "_source",
    "_pack_reference_w4",
    "_numel",
]
