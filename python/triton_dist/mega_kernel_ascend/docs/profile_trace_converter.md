<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# Ascend megakernel trace converter

TD includes a standalone adaptation of native megakernel's
`tools/profile/to_json.py` at `tools/profile_to_json.py` in this package.
It reads the existing seven-column raw event format from both
`raw_profile_<thread>.data` and `raw_profile_aicore_<thread>.data` and writes a
Chrome trace JSON array suitable for Perfetto. No Torch, CANN, or NPU is needed
to convert logs: invoke the file directly.

Eight-column rows with a trailing integer `graphId` are also supported, including
mixed seven/eight-column inputs. The optional ID is preserved as `args.graph_id`
in each trace event; it does not change the operator ID or timestamp conversion.
Operator labels still come from the supplied launch metadata, so use metadata
matching the recorded graph.

When profiling is enabled, the TD launcher automatically saves the operator
names and geometry used by that successful launch. Look for:

```text
[PROFILE_METADATA] /.../profile_metadata/device0-launch-XXXXXX/profile_metadata.json
```

These are the final serialized graph IDs, after graph compaction. The metadata
includes operator names/types, device ID, platform, `block_dim`, and the actual
vector companion count reported by the native launch context. Files are stored
in a unique directory per launch under `./profile_metadata`, or under the host
directory selected by `TD_PROFILE_METADATA_DIR`. No metadata is generated when
profiling is off.

From the TD repository root, pass that launch's metadata file:

```bash
python python/triton_dist/mega_kernel_ascend/tools/profile_to_json.py \
  --data-path /path/to/export/hisi_logs \
  --metadata /path/printed/by/launcher/profile_metadata.json \
  --output /path/to/combined_trace.json
```

No manual `--op-names`, `--platform`, or `--block-dim` is needed with metadata.
Alternatively, copy that file into the raw directory as `profile_metadata.json`;
the converter discovers it automatically, so `--metadata` can also be omitted.
Use metadata from the same launch/graph as the raw files. The converter rejects
unknown operator IDs and explicit geometry/platform options that conflict with
the metadata, but cannot prove that files with identical IDs came from the same
run. Export immediately after a test to avoid mixing graph launches.

Older traces without metadata remain supported: supply the launch's
`--block-dim 28 --op-names "Abs int32,Abs float32" --platform A5` manually.
Without names or metadata, spans use `Op <id> [op <id>, tile <id>]`. Manual
`--op-names` can also override display names supplied by metadata.

Download the JSON file and open it in your trace viewer. The trace includes:

- `AICPU scheduler thread 0`, etc., with the original scheduler span names.
- `Cube worker 0 (logical)`, etc., for cube launch slots.
- `Vector worker 0.0 (logical 28)`, etc., for vector launch slots. The number
  before the dot is the associated logical cube slot; the number after it is
  the vector companion index, not an operating-system thread index.
- Task spans labeled with the graph name, operator ID, and tile ID.
- Selection details containing operator/tile IDs, logical worker ID, source
  file, raw counter values, and start/end/duration in microseconds.

Only workers with recorded spans receive lanes. Empty raw files do not create
idle tracks. For mixed kernels, the mapping is:

```text
cube:   tid = cube_slot
vector: tid = blockDim + cube_slot * vector_companions + companion
```

Without metadata, `--vector-companions` defaults to 2; supply the launcher's
`vdc` value if it differs. Metadata or `--block-dim` also corrects the native dumper's boundary
classification (`cid > blockDim`), which can label the first vector slot as
cube. Without `--block-dim`, labels use the raw category as a best effort and
vector group/companion indices are not inferred.

These IDs describe persistent logical workers. The current raw files do not
contain physical hardware core IDs, so the converter does not invent them.
It also cannot reconstruct detailed operations inside a task from two timing
samples. Gaps on a worker's lane mean no task span was recorded during that
interval; they are not a hardware utilization measurement.

## Clock and input handling

AICPU raw nanoseconds are divided by 1000. AI Core ticks are divided by 1000
on A5 and 50 on A3, matching the native converter. Override the latter with
`--aicore-time-factor <MHz>` if required by the hardware. The platform is taken
from metadata unless explicitly supplied; without either, A5 is used. Output times are
microseconds. Counter epochs are preserved; the converter does not assume or
manufacture alignment between the AICPU and AI Core clocks.

Events are sorted by start time, with enclosing spans first when starts match.
This handles native records written at span end. Nested event durations must
not be added together as independent costs.

Pass one run/device's raw directory at a time. The converter searches the
supplied directory directly, so it does not silently mix runs/devices from a
larger export tree. `--source-label` names the source in the process lanes, and
`--pid-offset` can distinguish separately converted devices when traces are
merged. Malformed records, invalid launch geometry, and empty inputs produce
errors with source locations where applicable.

The native CLI spellings `--data_path` and `--op_names` are also accepted. If
`--output` is omitted, a uniquely timestamped `mk_profile_*.json` is created in
the input directory.

## CPU tests

```bash
python python/triton_dist/mega_kernel_ascend/test/host/test_profile_to_json.py
python python/triton_dist/mega_kernel_ascend/test/host/test_profile_metadata.py
```
