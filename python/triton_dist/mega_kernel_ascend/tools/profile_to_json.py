#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
"""Convert native megakernel raw profiles to Chrome/Perfetto trace JSON.

Adapted from megakernel/tools/profile/to_json.py. Uses only the Python standard
library; run this file directly on a host without Torch, CANN, or an NPU.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re


FILES = re.compile(r"raw_profile_(aicore_)?\d+\.data\Z")
TASK = re.compile(r"(\d+)_(\d+)\Z")


def _read_metadata(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict) or value.get('schema_version') != 1:
        raise ValueError(f'{path}: unsupported profiling metadata schema')
    for field in ('block_dim', 'vector_companions'):
        if type(value.get(field)) is not int or value[field] <= 0:
            raise ValueError(f'{path}: {field} must be a positive integer')
    if value.get('platform') not in ('A3', 'A5'):
        raise ValueError(f'{path}: platform must be A3 or A5')
    if not isinstance(value.get('ops'), list):
        raise ValueError(f'{path}: ops must be a list')
    ops = {}
    for op in value['ops']:
        if (not isinstance(op, dict) or type(op.get('id')) is not int or op['id'] < 0 or
                not isinstance(op.get('name'), str) or not op['name'] or
                not isinstance(op.get('type'), str)):
            raise ValueError(f'{path}: invalid operator metadata')
        if op['id'] in ops:
            raise ValueError(f"{path}: duplicate operator ID {op['id']}")
        ops[op['id']] = op
    return value, ops


def convert(data_dir, *, platform=None, op_names=(), block_dim=None,
            vector_companions=None, source_label="", pid_offset=0,
            aicore_time_factor=None, metadata=None):
    """Return a trace event list. Raw timestamps retain their counter epochs.

    block_dim is the logical cube-slot count, even for vector-only launches.
    Without it, categories provide only a best-effort worker classification.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise ValueError(f"Input is not a directory: {root}")
    metadata_path = Path(metadata) if metadata is not None else root / 'profile_metadata.json'
    op_metadata = None
    if metadata is not None or metadata_path.is_file():
        document, op_metadata = _read_metadata(metadata_path)
        for name, actual in (('block_dim', block_dim), ('vector_companions', vector_companions)):
            if actual is not None and actual != document[name]:
                raise ValueError(f'{metadata_path}: supplied {name} conflicts with launch metadata')
        if platform is not None and platform.upper() != document['platform']:
            raise ValueError(f'{metadata_path}: supplied platform conflicts with launch metadata')
        platform = document['platform']
        block_dim = document['block_dim']
        vector_companions = document['vector_companions']
    platform = platform or 'A5'
    vector_companions = 2 if vector_companions is None else vector_companions
    if platform.upper() not in ("A3", "A5"):
        raise ValueError("platform must be A3 or A5")
    if block_dim is not None and block_dim <= 0:
        raise ValueError("block_dim must be positive")
    if vector_companions <= 0:
        raise ValueError("vector_companions must be positive")
    core_factor = aicore_time_factor if aicore_time_factor is not None else (
        1000 if platform.upper() == "A5" else 50)
    if not math.isfinite(core_factor) or core_factor <= 0:
        raise ValueError("AI Core counter frequency must be finite and positive")
    if isinstance(op_names, str):
        op_names = [name.strip() for name in op_names.split(',')]
    paths = sorted(path for path in root.iterdir() if FILES.fullmatch(path.name))
    if not paths:
        raise ValueError(f"No raw_profile_<thread>.data or raw_profile_aicore_<thread>.data in {root}")

    events, threads, processes = [], {}, {}
    for path in paths:
        is_core = path.name.startswith("raw_profile_aicore_")
        factor = core_factor if is_core else 1000
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            where = f"{path}:{line_number}"
            fields = line.split()
            if len(fields) not in (7, 8):
                raise ValueError(f"{where}: expected phase category name pid tid timestamp duration [graphId]")
            phase, category, raw_name, pid, tid, start, duration = fields[:7]
            try:
                pid, tid, start, duration = map(int, (pid, tid, start, duration))
                graph_id = int(fields[7]) if len(fields) == 8 else None
            except ValueError as exc:
                raise ValueError(f"{where}: invalid integer field") from exc
            if phase != 'X' or tid < 0 or start < 0 or duration < 0:
                raise ValueError(f"{where}: expected X event with nonnegative thread, timestamp and duration")
            pid += pid_offset
            domain = 'AI Core workers (logical IDs)' if is_core else 'AICPU scheduler'
            if pid in processes and processes[pid] != domain:
                raise ValueError(f"{where}: process ID reused across clock domains")
            processes[pid] = domain
            args = {'raw_name': raw_name, 'source_file': path.name,
                    'raw_timestamp': start, 'raw_duration': duration,
                    'raw_time_unit': 'counter ticks' if is_core else 'ns',
                    'start_us': start / factor, 'duration_us': duration / factor,
                    'end_us': (start + duration) / factor}
            if graph_id is not None:
                args['graph_id'] = graph_id
            name = raw_name
            if is_core:
                if block_dim is not None:
                    if tid >= block_dim * (1 + vector_companions):
                        raise ValueError(f"{where}: worker {tid} outside supplied launch geometry")
                    cube = tid < block_dim
                else:
                    if category not in ('aic_op', 'aiv_op'):
                        raise ValueError(f"{where}: unknown AI Core category {category!r}")
                    cube = category == 'aic_op'
                args['logical_worker_id'] = tid
                args['worker_kind'] = 'cube' if cube else 'vector'
                if cube:
                    label = f'Cube worker {tid} (logical)'
                elif block_dim is not None:
                    group, companion = divmod(tid - block_dim, vector_companions)
                    label = f'Vector worker {group}.{companion} (logical {tid})'
                    args['worker_group'] = group
                    args['vector_companion'] = companion
                else:
                    label = f'Vector worker {tid} (logical)'
                # Explicit launch geometry overrides the native cid > blockDim
                # category check, which mislabels the first vector slot.
                category = 'aic_op' if cube else 'aiv_op'
                match = TASK.fullmatch(raw_name)
                if match:
                    op_id, tile_id = map(int, match.groups())
                    args.update(op_id=op_id, tile_id=tile_id)
                    if op_metadata is not None:
                        if op_id not in op_metadata:
                            raise ValueError(f'{where}: operator {op_id} is absent from launch metadata')
                        op = op_metadata[op_id]
                        op_name = op['name']
                        args.update(op_name=op_name, op_type=op['type'])
                    else:
                        op_name = f'Op {op_id}'
                    if op_id < len(op_names) and op_names[op_id]:
                        op_name = op_names[op_id]
                    name = f'{op_name} [op {op_id}, tile {tile_id}]'
            else:
                label = f'AICPU scheduler thread {tid}'
            key = (pid, tid)
            if key in threads and threads[key] != label:
                raise ValueError(f"{where}: conflicting worker categories; supply --block-dim")
            threads[key] = label
            events.append(dict(ph='X', cat=category, name=name, pid=pid, tid=tid,
                               ts=start / factor, dur=duration / factor, args=args))
    if not events:
        raise ValueError(f"No timestamp events found in {root}")
    # Events are appended at span end by the runtime. Order by start time, with
    # parents first for equal starts, so viewers reconstruct nesting correctly.
    events.sort(key=lambda event: (event['ts'], -event['dur'], event['pid'], event['tid']))
    metadata = []
    for pid, domain in sorted(processes.items()):
        suffix = f' [{source_label}]' if source_label else ''
        metadata.append(dict(ph='M', name='process_name', pid=pid, tid=0,
                             args={'name': domain + suffix}))
    # Only threads with actual spans get lanes; empty files create none.
    for (pid, tid), label in sorted(threads.items()):
        metadata.append(dict(ph='M', name='thread_name', pid=pid, tid=tid, args={'name': label}))
        metadata.append(dict(ph='M', name='thread_sort_index', pid=pid, tid=tid,
                             args={'sort_index': tid}))
    return metadata + events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', '--data_path', default='.', help='One exported hisi_logs directory')
    parser.add_argument('--output', default='', help='Output JSON file')
    parser.add_argument('--platform', type=str.upper, choices=('A3', 'A5'), help='Default: metadata platform, otherwise A5')
    parser.add_argument('--metadata', help='Host profile_metadata.json from the same launch; auto-detected beside raw files')
    parser.add_argument('--op-names', '--op_names', default='', help='Comma-separated names in graph op-ID order')
    parser.add_argument('--block-dim', type=int, help='Launch blockDim, used to distinguish cube/vector slots')
    parser.add_argument('--vector-companions', type=int, help='Vector workers per cube slot (default: metadata, otherwise 2)')
    parser.add_argument('--aicore-time-factor', type=float, help='Override AI Core counter frequency in MHz')
    parser.add_argument('--source-label', default='')
    parser.add_argument('--pid-offset', type=int, default=0)
    options = parser.parse_args(argv)
    try:
        trace = convert(options.data_path, platform=options.platform,
                        op_names=options.op_names, block_dim=options.block_dim,
                        vector_companions=options.vector_companions,
                        source_label=options.source_label, pid_offset=options.pid_offset,
                        aicore_time_factor=options.aicore_time_factor, metadata=options.metadata)
        output = Path(options.output) if options.output else Path(options.data_path) / (
            'mk_profile_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w') as stream:
            json.dump(trace, stream, indent=2)
            stream.write('\n')
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(f"Wrote {sum(event['ph'] == 'X' for event in trace)} spans to {output}")
    if (options.block_dim is None and options.metadata is None and
            not (Path(options.data_path) / 'profile_metadata.json').is_file()):
        print('Worker kinds inferred from native categories; use --block-dim for exact logical lane labels.')


if __name__ == '__main__':
    main()
