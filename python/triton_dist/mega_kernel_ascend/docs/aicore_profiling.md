<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# AI Core task profiling for the TD Blade worker

Set `ENABLE_PROFILE_AICORE=ON` before both `builder.compile()` and `builder.run()`.
The generated worker then records an operator ID, tile ID, and hardware-counter
start/end timestamps for each task on each cube/vector worker. The TD launcher
allocates the native `Metrics` layout and enables `MEGA_PROFILE_AICORE` alongside
AICPU profiling. The existing native AICPU runtime dumps these records.

The launcher keeps profiling buffers in each persistent graph Session and resets
those buffers before every replay. Profiled runs wait for graph completion before
validating metrics and exporting metadata; runs with both profilers disabled keep
the normal asynchronous Session behavior. The buffers are released when the
Session closes. Changing `PROFILE_FILTER_LEVEL` between replays refreshes the
Session's device context without recompiling its worker.

## Build and run on A5

This change adds device functions to TD's megakernel bitcode. Rebuild TD using
your existing CANN/compiler environment; editing Python alone is insufficient.
From the TD repository root, the standard editable Ascend build is:

```bash
TRITON_USE_ASCEND=ON TRITON_BUILD_WITH_CLANG_LLD=ON \
TRITON_BUILD_PROTON=OFF TRITON_BUILD_LITTLE_KERNEL=OFF \
  python -m pip install -e ./python --verbose --no-build-isolation
```

Keep any existing build options you need, such as `TRITON_ENABLE_ASCENDC_OPS=ON`
for AscendC operator bundles. CMake must reconfigure: the device bitcode is
compiled and published during configuration. The four published
`megakernel_op.*.c310.bc` files must contain the new `dtile_profile_*` functions.
An unresolved `_mlir_ciface_dtile_profile_*` symbol means the linked bitcode has
not been rebuilt/published. No new compiler IR operation is needed.

Use the installed native megakernel runtime that already supports `Metrics`,
`MEGA_PROFILE_AICORE`, and `DumpAicoreProf`. No native runtime patch is required.
On the server, ensure `DumpAicoreProf()` writes to:

```text
/var/log/npu/hisi_logs/raw_profile_aicore_%d.data
```

A custom host-home-directory path is not suitable for device-log export.

Start with the vector-only test in a fresh Python process:

```bash
ENABLE_PROFILE_AICORE=ON \
  python -m triton_dist.mega_kernel_ascend.test.ops.test_abs_blade_auto
```

Choose AICPU detail at launch time with `PROFILE_FILTER_LEVEL=0..5`. It defaults
to 0 when unset or empty. Level 0 disables AICPU timestamps, 1 records broad
phases, 2 adds scheduler detail, and 3 adds the
dispatched-task span where that path is active. Levels 4 and 5 currently add no
events beyond level 3. Invalid values are rejected before device work starts.
AI Core profiling is controlled independently:

```bash
PROFILE_FILTER_LEVEL=2 ENABLE_PROFILE_AICORE=ON \
  python -m triton_dist.mega_kernel_ascend.test.ops.test_abs_blade_auto
```

The selected AICPU level is printed as `[AICPU_PROFILE] requested=... level=...`.
It is read for every launch and does not specialize the generated worker. Once
this launcher version is built, changing the environment value does not rebuild
the host launcher, device bitcode, or native AICPU runtime. Within Python,
`os.environ["PROFILE_FILTER_LEVEL"] = "2"` before `builder.run()` has the same effect.

Then exercise the mixed cube/vector route:

```bash
ENABLE_PROFILE_AICORE=ON \
  python -m triton_dist.mega_kernel_ascend.test.ops.test_matmul_blade
```

Expect the normal precision PASS and launcher diagnostics like:

```text
[AICORE_PROFILE] enabled=1 workers=84 capacity=10000 events/worker
[AICORE_PROFILE] recorded=... saturated_workers=0 (raw_profile_aicore_*.data on device)
```

The worker count depends on hardware. Unused worker buffers are marked complete
with zero records, so native dumping does not wait for unlaunched companions.
The final count is checked by copying each buffer's header to the host after
stream completion. It proves records exist in device memory; it does not prove
the native file write succeeded.

Each successful profiled launch also writes a host metadata file containing
the final graph operator IDs/names/types and actual launch geometry. Its path
is printed as `[PROFILE_METADATA] /.../profile_metadata.json`. Files go into
unique launch directories under `./profile_metadata` by default; set
`TD_PROFILE_METADATA_DIR=/path/to/metadata` to choose another host directory.
Unprofiled launches do not write metadata. This file is host graph metadata,
not an export of device timestamp buffers, and requires no native runtime patch.

Export immediately after each test, using the tool that works on your server.
Replace the example paths below with your export directory and the location of
the `msnpureport` executable:

```bash
mkdir -p /path/to/profile-export
cd /path/to/profile-export
/path/to/msnpureport --docker
```

In the new timestamped export directory:

```bash
find hisi_logs -name 'raw_profile_aicore_*.data' -exec head -5 {} \;
```

From the TD repository root, convert the directory containing both AICPU and
AI Core files with TD's standalone converter. Supply the metadata file printed for the same launch;
operator names, platform, and worker geometry are read automatically:

```bash
python python/triton_dist/mega_kernel_ascend/tools/profile_to_json.py \
  --data-path /path/to/export/hisi_logs \
  --metadata /path/printed/by/launcher/profile_metadata.json \
  --output /path/to/combined_trace.json
```

Raw AI Core rows have `opId_tileId` names and a logical worker ID in `tid`. Their times are
system-counter ticks, converted by the existing A5 converter at 1000 ticks/us.
AICPU records remain nanoseconds. Absolute alignment of the two counter epochs
must be established separately before interpreting cross-device causal gaps.
See [Trace converter](profile_trace_converter.md) for lane labels and options.

## Measurement scope and limits

- The worker samples before dispatching the compute branch (including declared
  cache refresh) and after its completion barrier. These are per-task elapsed
  spans, including stalls, not hardware utilization counters.
- The begin helper drains the worker pipelines; the end helper relies on the
  generated worker's existing completion barrier. Profiling adds overhead and
  can reduce overlap. Use uninstrumented runs for throughput.
- Records are flushed before the worker announces `STAGE_QUIT`; the native
  AICPU dumper can then read them using its existing completion protocol.
- Each worker retains the first 10000 task records. A nonzero
  `saturated_workers` means that capacity was reached and records may be missing.
- Buffers are reset before every launch. Native file append behavior can retain
  multiple launches within one process; a fresh process overwrites the first
  dump for each thread.
- Set the option before compilation and leave it unchanged through launch.
  ModelBuilder rejects changes after compilation; recompile or use a fresh
  process when toggling profiling.
- Leave `ENABLE_PROFILE_AICORE` unset to generate the original worker without
  the extra calls/barriers and without allocating profiling memory.
- Memory use is approximately 625 KiB per hardware worker (for example, around
  51 MiB for 84 workers), plus a small pinned header used for initialization.

## Local validation

```bash
python python/triton_dist/mega_kernel_ascend/test/host/test_aicore_profile.py
```

CPU tests cover opt-in source generation, timer/completion ordering, native
layout compatibility, record bounds, and cache-flush/completion publication
with simulated device primitives. The helper translation unit has also been
compiled with CANN for A5 cube, vector, mixed cube, and mixed vector variants.
End-to-end NPU correctness and timing still need the two smoke tests above.
