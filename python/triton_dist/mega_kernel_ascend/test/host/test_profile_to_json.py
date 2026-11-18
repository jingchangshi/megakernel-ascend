# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Standalone converter tests; no Torch, CANN, or NPU required."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[5]
SCRIPT = ROOT / 'python/triton_dist/mega_kernel_ascend/tools/profile_to_json.py'
spec = importlib.util.spec_from_file_location('profile_to_json', SCRIPT)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


class ProfileConverterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='td-trace-convert-')
        self.addCleanup(self.tmp.cleanup)
        # A directory name containing aicore must not change AICPU units.
        self.root = Path(self.tmp.name) / 'aicore-parent'
        self.root.mkdir()

    def write(self, name, text):
        (self.root / name).write_text(text)

    def metadata(self, **changes):
        value = dict(schema_version=1, device_id=0, platform='A5', block_dim=2,
                     vector_companions=2, ops=[
                         {'id': 10, 'name': 'layer.7/rms_norm', 'type': 'RMSNorm'},
                         {'id': 2, 'name': 'layer.1/abs', 'type': 'Abs'}])
        value.update(changes)
        path = self.root / 'profile_metadata.json'
        path.write_text(json.dumps(value))
        return path

    def test_automatic_operator_names_and_geometry_from_launch_metadata(self):
        self.metadata()
        self.write('raw_profile_aicore_0.data',
                   'X aic_op 10_4 5678 2 1000 2000\n'
                   'X aic_op 2_3 5678 0 4000 500\n')
        trace = converter.convert(self.root)
        events = [event for event in trace if event['ph'] == 'X']
        self.assertEqual(events[0]['name'], 'layer.7/rms_norm [op 10, tile 4]')
        self.assertEqual(events[0]['cat'], 'aiv_op')
        self.assertEqual(events[0]['args']['op_type'], 'RMSNorm')
        self.assertEqual(events[1]['name'], 'layer.1/abs [op 2, tile 3]')

    def test_explicit_metadata_path_and_cli_without_manual_names(self):
        path = self.metadata()
        moved = self.root.parent / 'launch_metadata.json'
        path.rename(moved)
        self.write('raw_profile_aicore_0.data', 'X aic_op 2_3 5678 0 1000 2000\n')
        output = self.root / 'trace.json'
        result = subprocess.run([sys.executable, str(SCRIPT), '--data-path', str(self.root),
                                 '--metadata', str(moved), '--output', str(output)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        trace = json.loads(output.read_text())
        self.assertEqual(next(event for event in trace if event['ph'] == 'X')['name'],
                         'layer.1/abs [op 2, tile 3]')
        self.assertNotIn('Worker kinds inferred', result.stdout)

    def test_optional_graph_id_with_legacy_rows_and_metadata(self):
        self.metadata()
        self.write('raw_profile_0.data', 'X aicpu_op work 1234 0 1000 2000\n')
        self.write('raw_profile_aicore_0.data',
                   'X aic_op 2_3 5678 0 1000 2000 0\n'
                   'X aic_op 10_4 5678 2 4000 500 42\n'
                   'X aic_op 2_5 5678 0 5000 100\n')
        output = self.root / 'trace.json'
        result = subprocess.run([sys.executable, str(SCRIPT), '--data-path', str(self.root),
                                 '--output', str(output)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        spans = [event for event in json.loads(output.read_text()) if event['ph'] == 'X']
        core = [event for event in spans if event['pid'] == 5678]
        self.assertEqual(core[0]['args']['graph_id'], 0)
        self.assertEqual(core[1]['args']['graph_id'], 42)
        self.assertEqual(core[1]['args']['op_id'], 10)
        self.assertEqual(core[1]['name'], 'layer.7/rms_norm [op 10, tile 4]')
        self.assertEqual((core[1]['ts'], core[1]['dur']), (4, 0.5))
        self.assertNotIn('graph_id', core[2]['args'])
        self.assertNotIn('graph_id', next(event for event in spans if event['pid'] == 1234)['args'])

    def test_invalid_graph_id_and_extra_columns_are_errors(self):
        for suffix in ('not-an-integer', '1 extra'):
            with self.subTest(suffix=suffix):
                self.write('raw_profile_aicore_0.data',
                           f'X aic_op 0_0 5678 0 1000 2000 {suffix}\n')
                with self.assertRaisesRegex(ValueError, r'raw_profile_aicore_0.data:1:'):
                    converter.convert(self.root)

    def test_metadata_errors_prevent_silent_mislabeling(self):
        self.write('raw_profile_aicore_0.data', 'X aic_op 2_3 5678 0 1000 2000\n')
        self.metadata()
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            converter.convert(self.root, block_dim=3)
        self.metadata(ops=[])
        with self.assertRaisesRegex(ValueError, 'absent from launch metadata'):
            converter.convert(self.root)
        self.metadata(schema_version=99)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            converter.convert(self.root)
        self.metadata(ops=[{'id': 2, 'name': 'Abs', 'type': 'Abs'}] * 2)
        with self.assertRaisesRegex(ValueError, 'duplicate operator'):
            converter.convert(self.root)

    def test_named_active_lanes_boundary_and_task_details(self):
        self.write('raw_profile_0.data',
                   'X aicpu_op readCond 1234 0 101000 1000\n'
                   'X aicpu_op work 1234 0 100000 10000\n')
        self.write('raw_profile_aicore_0.data',
                   'X aic_op 0_3 5678 0 102000 2000\n'
                   'X aic_op 1_4 5678 2 102000 3000\n')
        self.write('raw_profile_aicore_1.data', '')
        trace = converter.convert(self.root, block_dim=2, op_names='Abs int32,Abs float32')
        spans = [event for event in trace if event['ph'] == 'X']
        self.assertEqual(spans[0]['name'], 'work')
        self.assertEqual((spans[0]['ts'], spans[0]['dur']), (100, 10))
        vector = next(event for event in spans if event['pid'] == 5678 and event['tid'] == 2)
        self.assertEqual(vector['cat'], 'aiv_op')
        self.assertEqual(vector['name'], 'Abs float32 [op 1, tile 4]')
        self.assertEqual(vector['args']['logical_worker_id'], 2)
        self.assertEqual(vector['args']['raw_name'], '1_4')
        self.assertEqual(vector['args']['tile_id'], 4)
        self.assertEqual(vector['args']['end_us'], 105)
        names = {(event['pid'], event['tid']): event['args']['name']
                 for event in trace if event['name'] == 'thread_name'}
        self.assertEqual(names, {(1234, 0): 'AICPU scheduler thread 0',
                                 (5678, 0): 'Cube worker 0 (logical)',
                                 (5678, 2): 'Vector worker 0.0 (logical 2)'})
        self.assertNotIn('physical_core_id', vector['args'])

    def test_counter_units_source_label_and_offset(self):
        self.write('raw_profile_0.data', 'X aicpu_op work 1234 0 5000 1000\n')
        self.write('raw_profile_aicore_0.data', 'X aiv_op 0_0 5678 4 5000 1000\n')
        trace = converter.convert(self.root, platform='A3', pid_offset=10, source_label='device0')
        spans = {event['pid']: event for event in trace if event['ph'] == 'X'}
        self.assertEqual(spans[1244]['dur'], 1)
        self.assertEqual(spans[5688]['dur'], 20)
        self.assertTrue(all(event['args']['name'].endswith('[device0]')
                            for event in trace if event['name'] == 'process_name'))
        trace = converter.convert(self.root, aicore_time_factor=500)
        core = next(event for event in trace if event.get('cat') == 'aiv_op')
        self.assertEqual(core['dur'], 2)

    def test_missing_empty_and_invalid_inputs_are_errors(self):
        with self.assertRaisesRegex(ValueError, 'No raw_profile'):
            converter.convert(self.root)
        self.write('raw_profile_0.data', '')
        with self.assertRaisesRegex(ValueError, 'No timestamp events'):
            converter.convert(self.root)
        for line in ('bad row', 'X aicpu_op work 1234 0 bad 1',
                     'X aicpu_op work 1234 0 100 -1'):
            self.write('raw_profile_0.data', line + '\n')
            with self.assertRaisesRegex(ValueError, r'raw_profile_0.data:1:'):
                converter.convert(self.root)

    def test_geometry_and_frequency_validation(self):
        self.write('raw_profile_aicore_0.data', 'X aiv_op 0_0 5678 6 5000 1000\n')
        with self.assertRaisesRegex(ValueError, 'outside supplied launch geometry'):
            converter.convert(self.root, block_dim=2)
        for value in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                converter.convert(self.root, aicore_time_factor=value)

    def test_cli_compatible_arguments_write_valid_json(self):
        self.write('raw_profile_aicore_0.data', 'X aic_op 0_3 5678 0 1000 2000\n')
        output = self.root / 'out' / 'trace.json'
        result = subprocess.run([sys.executable, str(SCRIPT), '--data_path', str(self.root),
                                 '--op_names', 'Abs', '--block-dim', '2', '--platform', 'a5',
                                 '--output', str(output)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Wrote 1 spans', result.stdout)
        data = json.loads(output.read_text())
        self.assertEqual(next(event for event in data if event['ph'] == 'X')['name'],
                         'Abs [op 0, tile 3]')


if __name__ == '__main__':
    unittest.main()
