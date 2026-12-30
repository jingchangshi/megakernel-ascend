# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L1-B deterministic control-table binary encoder/decoder for decentralized and AICPU LaunchSpecs."""
from __future__ import annotations

import struct
from typing import Any, Mapping

from ..target.spec import MemoryPool
from .contracts import ScheduleDraft

_MAGIC_DEC = b"MKDC"
_MAGIC_AICPU = b"MKAC"
_VERSION = 3
_ROLE_CODE = {"aic": 0, "aiv0": 1, "aiv1": 2, "mix": 3, "pure_aiv": 4}
_CODE_ROLE = {v: k for k, v in _ROLE_CODE.items()}
_CORE_MODE_CODE = {"aic": 0, "aiv": 1, "mix": 2}
_CODE_CORE_MODE = {v: k for k, v in _CORE_MODE_CODE.items()}


def encode_control_blob(
    schedule: ScheduleDraft,
    slot_offsets: Mapping[int, tuple[MemoryPool, int, int]],
) -> bytes:
    """Encode ScheduleDraft + slot offsets + per-task IO slots and packed args into binary."""
    buf = bytearray()
    magic = _MAGIC_DEC if schedule.backend == "decentralized" else _MAGIC_AICPU
    buf.extend(magic)
    buf.extend(struct.pack("<III", _VERSION, len(schedule.ordered_task_ids), len(slot_offsets)))

    # 1. Slot offset table (sorted by slot_id for determinism).
    for slot_id in sorted(slot_offsets):
        pool, offset, nbytes = slot_offsets[slot_id]
        buf.extend(struct.pack("<IBQQ", int(slot_id), int(pool), int(offset), int(nbytes)))

    # 2. Backend-specific executable task payload.
    if schedule.backend == "decentralized":
        buf.extend(struct.pack("<I", len(schedule.worker_queues)))
        for (cg, role), entries in sorted(schedule.worker_queues.items()):
            buf.extend(struct.pack("<HBI", int(cg), _ROLE_CODE[role], len(entries)))
            for entry in entries:
                buf.extend(
                    struct.pack(
                        "<IIIIIHHI",
                        int(entry.task_id),
                        int(entry.op_id),
                        int(entry.variant_idx),
                        int(entry.tile_id),
                        int(entry.tile_count),
                        len(entry.wait_tasks),
                        len(entry.publish_workers),
                        len(entry.io_slots),
                    )
                )
                buf.extend(struct.pack("<I", len(entry.args_bytes)))
                for wt in entry.wait_tasks:
                    buf.extend(struct.pack("<I", int(wt)))
                for pw in entry.publish_workers:
                    buf.extend(struct.pack("<H", int(pw)))
                for slot in entry.io_slots:
                    buf.extend(struct.pack("<I", int(slot)))
                buf.extend(entry.args_bytes)
    else:
        buf.extend(struct.pack("<I", len(schedule.aicpu_tasks)))
        for entry in schedule.aicpu_tasks:
            buf.extend(
                struct.pack(
                    "<IIIIIBHII",
                    int(entry.task_id),
                    int(entry.op_id),
                    int(entry.variant_idx),
                    int(entry.tile_id),
                    int(entry.tile_count),
                    _CORE_MODE_CODE[entry.core_mode],
                    len(entry.wait_tasks),
                    len(entry.io_slots),
                    len(entry.args_bytes),
                )
            )
            for wt in entry.wait_tasks:
                buf.extend(struct.pack("<I", int(wt)))
            for slot in entry.io_slots:
                buf.extend(struct.pack("<I", int(slot)))
            buf.extend(entry.args_bytes)

    return bytes(buf)


def decode_control_blob(blob: bytes) -> dict[str, Any]:
    """Decode binary control blob produced by ``encode_control_blob`` for executor/Host verification."""
    if len(blob) < 16:
        raise ValueError("control blob truncated")
    magic = blob[:4]
    if magic not in (_MAGIC_DEC, _MAGIC_AICPU):
        raise ValueError(f"unknown control blob magic {magic!r}")
    version, num_tasks, num_slots = struct.unpack_from("<III", blob, 4)
    if version != _VERSION:
        raise ValueError(f"unsupported control blob version {version}")
    pos = 16
    slots: dict[int, tuple[MemoryPool, int, int]] = {}
    for _ in range(num_slots):
        sid, pool_val, off, nbytes = struct.unpack_from("<IBQQ", blob, pos)
        pos += struct.calcsize("<IBQQ")
        slots[sid] = (MemoryPool(pool_val), off, nbytes)

    if magic == _MAGIC_DEC:
        (num_queues,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        queues: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for _ in range(num_queues):
            cg, role_code, n_entries = struct.unpack_from("<HBI", blob, pos)
            pos += struct.calcsize("<HBI")
            entries: list[dict[str, Any]] = []
            for _ in range(n_entries):
                tid, op_id, variant_idx, tile_id, tile_count, n_wait, n_pub, n_io = struct.unpack_from("<IIIIIHHI", blob, pos)
                pos += struct.calcsize("<IIIIIHHI")
                (n_args,) = struct.unpack_from("<I", blob, pos)
                pos += 4
                waits = tuple(struct.unpack_from(f"<{n_wait}I", blob, pos)) if n_wait else ()
                pos += 4 * n_wait
                pubs = tuple(struct.unpack_from(f"<{n_pub}H", blob, pos)) if n_pub else ()
                pos += 2 * n_pub
                io_slots = tuple(struct.unpack_from(f"<{n_io}I", blob, pos)) if n_io else ()
                pos += 4 * n_io
                args_bytes = blob[pos : pos + n_args]
                pos += n_args
                entries.append(
                    {
                        "task_id": tid,
                        "op_id": op_id,
                        "variant_idx": variant_idx,
                        "tile_id": tile_id,
                        "tile_count": tile_count,
                        "wait_tasks": waits,
                        "publish_workers": pubs,
                        "io_slots": io_slots,
                        "args_bytes": args_bytes,
                    }
                )
            queues[(cg, _CODE_ROLE[role_code])] = entries
        return {"backend": "decentralized", "num_tasks": num_tasks, "slots": slots, "worker_queues": queues}

    (n_aicpu,) = struct.unpack_from("<I", blob, pos)
    pos += 4
    tasks: list[dict[str, Any]] = []
    for _ in range(n_aicpu):
        tid, op_id, variant_idx, tile_id, tile_count, cm_code, n_wait, n_io, n_args = struct.unpack_from("<IIIIIBHII", blob, pos)
        pos += struct.calcsize("<IIIIIBHII")
        waits = tuple(struct.unpack_from(f"<{n_wait}I", blob, pos)) if n_wait else ()
        pos += 4 * n_wait
        io_slots = tuple(struct.unpack_from(f"<{n_io}I", blob, pos)) if n_io else ()
        pos += 4 * n_io
        args_bytes = blob[pos : pos + n_args]
        pos += n_args
        tasks.append(
            {
                "task_id": tid,
                "op_id": op_id,
                "variant_idx": variant_idx,
                "tile_id": tile_id,
                "tile_count": tile_count,
                "core_mode": _CODE_CORE_MODE[cm_code],
                "wait_tasks": waits,
                "io_slots": io_slots,
                "args_bytes": args_bytes,
            }
        )
    return {"backend": "aicpu", "num_tasks": num_tasks, "slots": slots, "aicpu_tasks": tasks}
