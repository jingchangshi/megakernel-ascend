# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compiled graph cache, replay input plans, and persistent binding helpers."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields, replace
import weakref

import torch


def _tensor_signature(value):
    if isinstance(value, dict):
        return tuple(sorted((str(key), _tensor_signature(item))
                            for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_tensor_signature(v) for v in value)
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), str(value.dtype), str(value.device),
                tuple(value.stride()), value.data_ptr())
    return value


_CACHE_BINDING_FIELDS = (
    "k_cache", "v_cache", "index_k_buffer", "index_k_scale_buffer",
)


def _cache_binding_signature(info):
    """Read current addresses and layouts, including in-place pool changes.

    Neither info identity nor Tensor identity protects against list mutation,
    set_(), resize_() or as_strided_(). Do not memoize mutable tensor metadata.
    """
    def signature(value):
        if value is None:
            return None
        if not isinstance(value, torch.Tensor):
            raise ValueError("persistent cache bindings must contain tensors")
        return (int(value.data_ptr()), int(value.nbytes), tuple(value.shape),
                str(value.dtype), str(value.device), tuple(value.stride()))

    identity = []
    for name in _CACHE_BINDING_FIELDS:
        values = getattr(info, name, None)
        if isinstance(values, (list, tuple)):
            identity.append((name, tuple(
                signature(value)
                for value in values)))
        elif values is None:
            identity.append((name, None))
        else:
            identity.append((name, signature(values)))
    return tuple(identity)


def _cache_binding_pairs(previous, current):
    """Return captured/current KV and index tensors for Session rebinding."""
    pairs, seen = [], set()
    for name in _CACHE_BINDING_FIELDS:
        old_values = getattr(previous, name, None)
        new_values = getattr(current, name, None)
        if isinstance(old_values, (list, tuple)) or isinstance(new_values, (list, tuple)):
            if (not isinstance(old_values, (list, tuple)) or
                    not isinstance(new_values, (list, tuple)) or
                    len(old_values) != len(new_values)):
                raise ValueError(f"persistent cache binding structure changed for {name!r}")
            values = zip(old_values, new_values)
        else:
            values = ((old_values, new_values),)
        for old, new in values:
            if old is None or new is None:
                if old is not new:
                    raise ValueError(f"persistent cache binding presence changed for {name!r}")
                continue
            if not isinstance(old, torch.Tensor) or not isinstance(new, torch.Tensor):
                raise ValueError(f"persistent cache binding {name!r} must contain tensors")
            key = (id(old), id(new))
            if key not in seen:
                pairs.append((old, new))
                seen.add(key)
    return pairs


def _path_value(value, path):
    """Resolve one precomputed replay path without walking unrelated fields."""
    for kind, key in path:
        if kind == "field":
            if not hasattr(value, key):
                raise ValueError("replay input metadata field changed")
            value = getattr(value, key)
        elif kind == "index":
            if not isinstance(value, (list, tuple)) or key >= len(value):
                raise ValueError("replay input sequence changed")
            value = value[key]
        else:
            if not isinstance(value, dict) or key not in value:
                raise ValueError("replay input mapping changed")
            value = value[key]
    return value


def _snapshot_replay_tree(value):
    """Own container structure while sharing the captured Tensor storage."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, list):
        return [_snapshot_replay_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_replay_tree(item) for item in value)
    if isinstance(value, dict):
        return {key: _snapshot_replay_tree(item) for key, item in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return replace(value, **{field.name: _snapshot_replay_tree(getattr(value, field.name))
                                 for field in fields(value) if field.init})
    return value


class _ReplayPlan:
    """Flatten a captured input tree for cheap, checked cache-hit updates.

    The old replay path recursively rebuilt every list, mapping and dataclass
    on every decode.  A plan records tensor leaves and container contracts once
    during capture.  A hit then resolves only those paths, copies dynamic
    tensors into their captured storage, and leaves persistent KV fields to the
    binding-signature/update path.
    """

    def __init__(self, template):
        self.template = _snapshot_replay_tree(template)
        self._containers = []
        self._tensors = []
        self._constants = []
        self._pools = []
        self._compile(self.template, ())

    def _compile(self, value, path):
        if isinstance(value, torch.Tensor):
            self._tensors.append((path, value, tuple(value.shape), value.dtype,
                                  value.device, tuple(value.stride()), int(value.data_ptr())))
            return
        if isinstance(value, (list, tuple)):
            self._containers.append((path, "sequence", type(value), len(value)))
            for index, item in enumerate(value):
                self._compile(item, path + (("index", index),))
            return
        if isinstance(value, dict):
            keys = tuple(value.keys())
            self._containers.append((path, "mapping", type(value), keys))
            for key, item in value.items():
                self._compile(item, path + (("key", key),))
            return
        if hasattr(value, "__dataclass_fields__"):
            self._containers.append((path, "dataclass", type(value),
                                     tuple(field.name for field in fields(value))))
            for field in fields(value):
                # KV/index pools are rebound separately and must never be
                # copied as ordinary request metadata.
                if field.name in _CACHE_BINDING_FIELDS:
                    pool = getattr(value, field.name)
                    self._pools.append((path + (("field", field.name),),
                                        _tensor_signature(pool)))
                    continue
                self._compile(getattr(value, field.name),
                              path + (("field", field.name),))
            return
        self._constants.append((path, type(value), value))

    def apply(self, source):
        for path, kind, expected_type, expected_shape in self._containers:
            value = _path_value(source, path)
            if kind == "sequence":
                valid = (type(value) is expected_type and
                         len(value) == expected_shape)
            elif kind == "mapping":
                valid = (type(value) is expected_type and
                         value.keys() == dict.fromkeys(expected_shape).keys())
            else:
                valid = (type(value) is expected_type and
                         tuple(field.name for field in fields(value)) == expected_shape)
            if not valid:
                raise ValueError("replay input structure changed for the same graph cache key")
        for path, expected_type, expected in self._constants:
            value = _path_value(source, path)
            if type(value) is not expected_type or value != expected:
                raise ValueError("replay input constant or optional input changed; recapture the graph")
        for path, signature in self._pools:
            if _tensor_signature(_path_value(self.template, path)) != signature:
                raise ValueError("captured persistent cache storage or layout changed; recapture the graph")
        copies = []
        for path, target, shape, dtype, device, stride, address in self._tensors:
            source_tensor = _path_value(source, path)
            if (not isinstance(source_tensor, torch.Tensor) or
                    tuple(source_tensor.shape) != shape or
                    source_tensor.dtype != dtype or
                    source_tensor.device != device or
                    tuple(source_tensor.stride()) != stride):
                raise ValueError("replay input layout changed for the same graph cache key")
            if (tuple(target.shape) != shape or target.dtype != dtype or
                    target.device != device or tuple(target.stride()) != stride or
                    int(target.data_ptr()) != address):
                raise ValueError("captured replay input storage or layout changed; recapture the graph")
            if target.data_ptr() != source_tensor.data_ptr():
                copies.append((target, source_tensor))
        # Validate the whole tree before enqueuing any request copies.
        for target, source_tensor in copies:
            target.copy_(source_tensor)
        return self.template


def graph_cache_key(ids, info):
    """Match Golden's graph key. External buffers are caller-owned.

    The caller stages dynamic request metadata before invoking ``forward`` and
    explicitly clears the corresponding graph cache before replacing a
    persistent KV/index pool. Addresses and request contents are therefore not
    part of the graph key.
    """
    batch = getattr(info, "batch_size", None)
    if batch is None:
        lengths = getattr(info, "q_seq_len", None)
        if isinstance(lengths, torch.Tensor):
            batch = lengths.numel()
    batch = 1 if batch is None else int(batch)
    count = int(ids.shape[0])
    return (batch, count // batch if batch else 0, int(info.num_blocks or 0),
            int(info.mask_type or 0), count)


class GraphEntry:
    def __init__(self, builder, outputs, *, model=None, owners=()):
        self.builder, self.outputs = builder, outputs
        self.model, self.owners = model, owners
        self.replay = self.replay_binding = None

    def close(self):
        # Eviction drains the native session before dropping its public tensors.
        builder, self.builder = self.builder, None
        try:
            if builder is not None:
                builder.close()
        finally:
            self.outputs.clear()
            self.model, self.owners = None, ()
            self.replay = self.replay_binding = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass  # Native quarantine retains resources if completion is unknown.


class ModelCache:
    """FIFO of captured model entries; allocation is owned by TD sessions."""

    def __init__(self, capacity=16):
        if capacity < 1:
            raise ValueError("cache capacity must be positive")
        self.capacity, self.entries = int(capacity), OrderedDict()
        self._live_entries = weakref.WeakSet()

    def get(self, key):
        return self.entries.get(key)

    def put(self, key, entry):
        self.entries.pop(key, None)
        evicted_key = None
        while len(self.entries) >= self.capacity:
            evicted_key, _ = self.entries.popitem(last=False)
        self.entries[key] = entry
        self._live_entries.add(entry)
        return evicted_key

    def discard(self, key):
        self.entries.pop(key, None)

    def __len__(self):
        return len(self.entries)

    def clear(self):
        """Drop cache references; the final graph owner retires its Session."""
        self.entries.clear()

    def close(self):
        """Retire even externally retained/evicted entries before heap shutdown."""
        for entry in list(self._live_entries):
            entry.close()
        self.entries.clear()
        self._live_entries.clear()


def _replay_input(target, source):
    """Stage input for the runtime-owned automatic KV state."""
    if isinstance(source, torch.Tensor):
        if (not isinstance(target, torch.Tensor) or target.shape != source.shape
                or target.dtype != source.dtype or target.device != source.device
                or target.stride() != source.stride()):
            raise ValueError("replay input layout changed for the same graph cache key")
        if target.data_ptr() != source.data_ptr():
            target.copy_(source)
    elif isinstance(source, dict):
        if not isinstance(target, dict) or target.keys() != source.keys():
            raise ValueError("replay input mapping changed for the same graph cache key")
        for key, value in source.items():
            _replay_input(target[key], value)
    elif target is not None or source is not None:
        raise ValueError("replay input type changed for the same graph cache key")


__all__ = [
    "_tensor_signature",
    "_CACHE_BINDING_FIELDS",
    "_cache_binding_signature",
    "_cache_binding_pairs",
    "_path_value",
    "_snapshot_replay_tree",
    "_ReplayPlan",
    "graph_cache_key",
    "GraphEntry",
    "ModelCache",
    "_replay_input",
]
