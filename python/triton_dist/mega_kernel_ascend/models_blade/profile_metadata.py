# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side graph labels for exported device traces; standard library only."""
import json
import os
from pathlib import Path
import tempfile


def profiling_requested():
    return (os.getenv('PROFILE_FILTER_LEVEL', '') in ('1', '2', '3', '4', '5') or
            os.getenv('ENABLE_PROFILE_AICORE', '').lower() in ('on', 'true', '1'))


def write_profile_metadata(metadata):
    root = Path(os.getenv('TD_PROFILE_METADATA_DIR') or './profile_metadata').resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"device{metadata['device_id']}-launch-", dir=root))
    path = folder / 'profile_metadata.json'
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[PROFILE_METADATA] {path}', flush=True)
    return path


def run_profiled_session(session, stream_address):
    """Save labels only after a successful profiled Session replay."""
    metadata = {} if profiling_requested() else None
    if metadata is None:
        session.run(stream_address)
    else:
        session.run(stream_address, profile_metadata=metadata)
        write_profile_metadata(metadata)
