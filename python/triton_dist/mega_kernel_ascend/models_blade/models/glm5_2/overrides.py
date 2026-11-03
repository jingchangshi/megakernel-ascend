"""Explicit validation-only boundary injection shared by target and NextN."""


def layer_override(info, name, layer_id):
    values = getattr(info, name, None) if info is not None else None
    return values.get(layer_id) if values else None


def use_override(name, computed, override):
    if override is None:
        return computed
    if computed is None or (tuple(override.shape), override.dtype, override.device) != (
            tuple(computed.shape), computed.dtype, computed.device):
        raise ValueError(f"{name} override shape/dtype/device mismatch")
    return override
