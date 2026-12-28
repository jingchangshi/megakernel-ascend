# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU checks for generated worker instrumentation and native Metrics ABI.

Run directly with Python; does not require Torch or CANN.
"""
import ast
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from triton.language import core as tlc
except ImportError:
    tlc = None

ROOT = Path(__file__).resolve().parents[5]
GENERATOR = ROOT / 'python/triton_dist/mega_kernel_ascend/core/code_generator.py'


class AicoreProfileTest(unittest.TestCase):
    @unittest.skipIf(tlc is None, 'Triton required for constexpr regression')
    def test_profile_extern_accepts_jit_constexpr_metadata(self):
        path = ROOT / 'python/triton_dist/mega_kernel_ascend/kernels/ascendc/device.py'
        tree = ast.parse(path.read_text())
        body = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == 'CORE_TYPE'
                    for target in node.targets):
                body.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name == 'call':
                node.decorator_list = []
                body.append(node)
        scope = {'tlc': tlc}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), scope)
        calls, attrs = [], []

        def create_extern_call(lib, path, symbol, args, returns, pure):
            # This is the pybind boundary that rejected constexpr[str] on NPU.
            self.assertIs(type(symbol), str)
            self.assertIs(type(pure), bool)
            self.assertFalse(pure)
            self.assertEqual(returns, [])
            calls.append((symbol, len(args)))
            return SimpleNamespace(set_attr=lambda key, value: attrs.append((key, value)))

        semantic = SimpleNamespace(
            builder=SimpleNamespace(create_extern_call=create_extern_call,
                                    get_string_attr=lambda value: value),
            to_tensor=lambda value: SimpleNamespace(type=SimpleNamespace(is_block=lambda: False),
                                                    handle=value))
        for symbol, nargs in [('dtile_profile_begin', 4), ('dtile_profile_end', 2),
                              ('dtile_profile_finish', 2)]:
            for wrapped in (False, True):
                wrap = tlc.constexpr if wrapped else lambda value: value
                scope['call'](wrap(symbol), list(range(nargs)),
                              ret_dtype=wrap(None), is_pure=wrap(False), _semantic=semantic)
                self.assertEqual(calls[-1], (symbol, nargs))
                self.assertEqual(attrs[-1], ('distributed.core_type', 'cube_or_vector'))

    @unittest.skipIf(tlc is None, 'Triton required for builtin wrapper checks')
    def test_named_profile_wrappers_emit_impure_calls_on_both_core_types(self):
        path = ROOT / 'python/triton_dist/mega_kernel_ascend/kernels/ascendc/device.py'
        tree = ast.parse(path.read_text())
        wrappers = ('profile_begin', 'profile_end', 'profile_finish')
        body = [node for node in tree.body
                if (isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == 'CORE_TYPE'
                    for target in node.targets)) or
                (isinstance(node, ast.FunctionDef) and node.name in ('call', *wrappers))]
        scope = {'tlc': tlc, 'builtin': tlc.builtin}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), scope)
        calls, attrs = [], []

        def create_extern_call(lib, path, symbol, args, returns, pure):
            self.assertEqual(lib, 'megakernel_op')
            self.assertIs(type(symbol), str)
            self.assertEqual(returns, [])
            self.assertIs(pure, False)
            calls.append((symbol, args))
            return SimpleNamespace(set_attr=lambda key, value: attrs.append((key, value)))

        semantic = SimpleNamespace(
            builder=SimpleNamespace(create_extern_call=create_extern_call,
                                    get_string_attr=lambda value: value),
            to_tensor=lambda value: SimpleNamespace(type=SimpleNamespace(is_block=lambda: False),
                                                    handle=tlc._unwrap_if_constexpr(value)))
        for name, values in (('profile_begin', [4096, 3, 7, 9]),
                             ('profile_end', [4096, 3]),
                             ('profile_finish', [4096, 4])):
            for wrapped in (False, True):
                with self.subTest(wrapper=name, wrapped=wrapped):
                    args = [tlc.constexpr(value) for value in values] if wrapped else values
                    self.assertIsNone(scope[name](*args, _semantic=semantic))
                    self.assertEqual(calls[-1], ('dtile_' + name, values))
                    self.assertEqual(attrs[-1], ('distributed.core_type', 'cube_or_vector'))

    def test_aligned_profile_record_follows_publication(self):
        tree = ast.parse(GENERATOR.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if not (isinstance(node, ast.ImportFrom) and node.level)]
        def fake_compute():
            pass
        registry = SimpleNamespace(get_codegen=lambda _: lambda task: 'fake_compute(ios, args)',
                                   get_compute=lambda _: fake_compute)
        scope = {'registry': registry, 'OpTask': object}
        exec(compile(tree, str(GENERATOR), 'exec'), scope)
        task = SimpleNamespace(op_type='fake', op_id=0, dispatch_type=0)
        for pre in ('ON', 'OFF'):
            with self.subTest(pre=pre), patch.dict('os.environ', {
                    'ENABLE_PROFILE_AICORE': 'ON', 'TD_GLM52_ALIGNED_PROFILE': '1', 'ENABLE_PRE_DISPATCH': pre}):
                source = scope['make_mega_kernel_src']({0: task})
                ast.parse(source)
                start = source.index('profile_start = profile_clock()')
                op = source.index('fake_compute(ios, args)')
                barrier = source.index('tl.debug_barrier()', op)
                stop = source.index('profile_stop = profile_clock()')
                notify = source.rindex('notify_downstream(' if pre == 'ON' else 'lctx.notify_cond(')
                record = source.index('profile_record(')
                order = [start, op, barrier, stop, notify, record, source.index('profile_finish(')]
                self.assertEqual(order, sorted(order))
                self.assertEqual(source.count('if profile_capture:'), 4)
                self.assertNotIn('profile_begin(', source)
                self.assertNotIn('profile_end(', source)
                with patch.dict('os.environ', {'ENABLE_PROFILE_AICORE': 'OFF'}):
                    plain = scope['make_mega_kernel_src']({0: task})
                    self.assertNotIn('profile_', plain)

    def test_codegen_opt_in_and_publication_order(self):
        tree = ast.parse(GENERATOR.read_text())
        tree.body = [node for node in tree.body
                     if not (isinstance(node, ast.ImportFrom) and node.level)]
        def fake_compute():
            pass
        registry = SimpleNamespace(get_codegen=lambda _: lambda task: 'fake_compute(ios, args)',
                                   get_compute=lambda _: fake_compute)
        scope = {'registry': registry, 'OpTask': object}
        exec(compile(tree, str(GENERATOR), 'exec'), scope)
        task = SimpleNamespace(op_type='fake', op_id=0, dispatch_type=0)
        for enabled in ('', '0', 'off', 'ON', 'true', '1'):
            with self.subTest(enabled=enabled), patch.dict('os.environ', {'ENABLE_PROFILE_AICORE': enabled}):
                source = scope['make_mega_kernel_src']({0: task})
                ast.parse(source)
                self.assertNotIn('profile_call', source)
                self.assertNotIn('dtile_profile_', source)
                if enabled in ('', '0', 'off'):
                    self.assertNotIn('profile_begin', source)
                    self.assertNotIn('profile_end', source)
                    self.assertNotIn('profile_finish', source)
                    continue
                begin = source.index('profile_begin(')
                compute = source.index('fake_compute(ios, args)')
                end = source.index('profile_end(')
                # Pre-dispatch also emits a pre-notify before the op body.
                # The completion notify is the last occurrence.
                notify = source.rindex('lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)')
                finish = source.index('profile_finish(')
                quit_ = source.index('lctx.quit()')
                self.assertLess(begin, compute)
                self.assertLess(compute, end)
                self.assertLess(end, notify)
                self.assertLess(notify, finish)
                self.assertLess(finish, quit_)

    def test_profiled_exported_call_keeps_completion_sync(self):
        tree = ast.parse(GENERATOR.read_text())
        tree.body = [node for node in tree.body
                     if not (isinstance(node, ast.ImportFrom) and node.level)]
        scope = {'registry': SimpleNamespace(), 'OpTask': object}
        exec(compile(tree, str(GENERATOR), 'exec'), scope)
        task = SimpleNamespace(op_type='fake', op_id=0, dispatch_type=0)
        for mode in ('aic', 'aiv', 'mix'):
            call = SimpleNamespace(function=SimpleNamespace(symbol='exported_op', mode=mode),
                                   bind_sub_block=False)
            for enabled in ('OFF', 'ON'):
                with self.subTest(mode=mode, enabled=enabled), patch.dict(
                        'os.environ', {'ENABLE_PROFILE_AICORE': enabled}):
                    source = scope['make_mega_kernel_src']({0: task}, exported_calls={0: call})
                    parsed = ast.parse(source)
                    worker = next(node for node in parsed.body
                                  if isinstance(node, ast.FunctionDef) and node.name == 'kernel')
                    source = ast.get_source_segment(source, worker)
                    compute = source.index('dl.ascend.mk_dispatch_arm_call(')
                    completion = source.index('tl.debug_barrier()', compute)
                    notify = source.rindex('lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)')
                    self.assertLess(compute, completion)
                    self.assertLess(completion, notify)
                    self.assertNotIn('{post_dispatch_sync}', source)
                    if enabled == 'OFF':
                        self.assertNotIn('profile_begin', source)
                    else:
                        begin = source.index('profile_begin(')
                        end = source.index('profile_end(')
                        self.assertLess(begin, compute)
                        self.assertLess(completion, end)
                        self.assertLess(end, notify)
                    if mode == 'mix':
                        self.assertEqual(source.count('mix_task_sync()'), 1)
                        self.assertLess(source.rindex('mix_task_sync()'), compute)
                    else:
                        self.assertNotIn('mix_task_sync()', source)

    def test_registered_mix_task_gets_entry_sync(self):
        tree = ast.parse(GENERATOR.read_text())
        tree.body = [node for node in tree.body
                     if not (isinstance(node, ast.ImportFrom) and node.level)]

        def fake_compute():
            pass

        registry = SimpleNamespace(get_codegen=lambda _: lambda task: 'fake_compute(ios, args)',
                                   get_compute=lambda _: fake_compute)
        scope = {'registry': registry, 'OpTask': object}
        exec(compile(tree, str(GENERATOR), 'exec'), scope)
        task = SimpleNamespace(op_type='fake', op_id=0, dispatch_type=0)
        for mode in ('aic', 'aiv', 'mix'):
            with self.subTest(mode=mode):
                task.is_mix = mode == 'mix'
                source = scope['CodeGenerator']().generate_code({0: task})
                parsed = ast.parse(source)
                worker = next(node for node in parsed.body
                              if isinstance(node, ast.FunctionDef) and node.name == 'kernel')
                worker_source = ast.get_source_segment(source, worker)
                self.assertEqual(worker_source.count('mix_task_sync()'), int(mode == 'mix'))
                if mode == 'mix':
                    self.assertLess(worker_source.index('mix_task_sync()'), worker_source.index('fake_compute('))
                self.assertLess(worker_source.index('fake_compute('),
                                worker_source.index('tl.debug_barrier()', worker_source.index('fake_compute(')))
                repeated = SimpleNamespace(op_type='fake', op_id=1, dispatch_type=0,
                                           is_mix=task.is_mix)
                self.assertEqual(scope['CodeGenerator']().generate_code({0: task, 1: repeated}),
                                 source)

                call = SimpleNamespace(function=SimpleNamespace(symbol='exported_op', mode=mode),
                                       bind_sub_block=False)
                source = scope['CodeGenerator']().generate_code(
                    {0: task}, exported_calls={0: call})
                parsed = ast.parse(source)
                worker = next(node for node in parsed.body
                              if isinstance(node, ast.FunctionDef) and node.name == 'kernel')
                self.assertEqual(ast.get_source_segment(source, worker).count('mix_task_sync()'),
                                 int(mode == 'mix'))

    @unittest.skipUnless(shutil.which('g++'), 'g++ required')
    def test_device_recording_bounds_flush_and_native_layout(self):
        with tempfile.TemporaryDirectory(prefix='td-aicore-profile-test-') as tmp:
            cpp = Path(tmp) / 'test.cpp'
            binary = Path(tmp) / 'test'
            cpp.write_text(HARNESS)
            subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-Wno-attributes', '-I', str(ROOT), str(cpp), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)


HARNESS = r'''
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "python/triton_dist/mega_kernel_ascend/models_blade/include/utils.h"
#define __aicore__ inline
#define __gm__
constexpr int PIPE_ALL = 0, SINGLE_CACHE_LINE = 0, CACHELINE_OUT = 2;
int barriers = 0, flushes = 0;
uint64_t ticks = 100;
void pipe_barrier(int) { ++barriers; }
uint64_t get_sys_cnt() { return ++ticks; }
void dcci(void *, int, int) { ++flushes; }
#include "lib/Template/Megakernel/AicoreProfile.h"
static_assert(sizeof(TaskStat) == sizeof(TdCoreTaskStat));
static_assert(sizeof(Metrics) == sizeof(TdCoreMetrics));
static_assert(offsetof(TaskStat, execStart) == offsetof(TdCoreTaskStat, execStart));
static_assert(offsetof(TaskStat, execEnd) == offsetof(TdCoreTaskStat, execEnd));
static_assert(offsetof(Metrics, tasks) == offsetof(TdCoreMetrics, tasks));
int main() {
    auto buffer = std::make_unique<TdCoreMetrics>();
    auto address = reinterpret_cast<uint64_t>(buffer.get());
    _mlir_ciface_dtile_profile_begin(address, 0, 3, 7);
    _mlir_ciface_dtile_profile_end(address, 0);
    assert(buffer->taskCount == 1);
    assert(buffer->tasks[0].opId == 3 && buffer->tasks[0].tileId == 7);
    assert(buffer->tasks[0].execEnd > buffer->tasks[0].execStart);
    _mlir_ciface_dtile_profile_begin(address, 9999, 4, 9);
    _mlir_ciface_dtile_profile_end(address, 9999);
    assert(buffer->taskCount == 10000);
    auto last = buffer->tasks[9999];
    _mlir_ciface_dtile_profile_begin(address, 10000, 5, 10);
    _mlir_ciface_dtile_profile_end(address, 10000);
    assert(buffer->tasks[9999].execEnd == last.execEnd);
    _mlir_ciface_dtile_profile_finish(address, 10001);
    assert(buffer->taskCount == 10000 && buffer->isMetricStop == 1);
    assert(flushes == 10001);
    assert(barriers >= 4);
    _mlir_ciface_dtile_profile_begin(0, 0, 0, 0);
    _mlir_ciface_dtile_profile_end(0, 0);
    _mlir_ciface_dtile_profile_finish(0, 0);
    buffer = std::make_unique<TdCoreMetrics>();
    _mlir_ciface_dtile_profile_finish(reinterpret_cast<uint64_t>(buffer.get()), 0);
    assert(buffer->taskCount == 0 && buffer->isMetricStop == 1);
    buffer = std::make_unique<TdCoreMetrics>();
    address = reinterpret_cast<uint64_t>(buffer.get());
    int before = barriers;
    auto start = _mlir_ciface_dtile_profile_clock();
    auto stop = _mlir_ciface_dtile_profile_clock();
    _mlir_ciface_dtile_profile_record(address, 0, 5, 7, start, stop);
    _mlir_ciface_dtile_profile_record(address, 10000, 9, 9, 0, 0);
    assert(barriers == before && buffer->taskCount == 0 && buffer->isMetricStop == 0);
    assert(buffer->tasks[0].opId == 5 && buffer->tasks[0].tileId == 7);
    assert(buffer->tasks[0].execStart == start && buffer->tasks[0].execEnd == stop);
    _mlir_ciface_dtile_profile_finish(address, 1);
    assert(buffer->taskCount == 1 && buffer->isMetricStop == 1);
}
'''

if __name__ == '__main__':
    unittest.main()
