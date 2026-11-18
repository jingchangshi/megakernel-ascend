# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU checks for automatic metadata writing through the launcher boundary."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

BLADE = Path(__file__).resolve().parents[2] / 'models_blade'
spec = importlib.util.spec_from_file_location('profile_metadata', BLADE / 'profile_metadata.py')
metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metadata)


class ProfileMetadataTest(unittest.TestCase):
    def test_session_exports_only_successful_profiled_runs(self):
        calls = []
        document = dict(schema_version=1, platform='A5', device_id=0, block_dim=24,
                        vector_companions=2, ops=[{'id': 0, 'name': 'Abs "input"', 'type': 'Abs'}])

        def native(stream_address, **kwargs):
            self.assertEqual(stream_address, 12345)
            calls.append(kwargs)
            if 'profile_metadata' in kwargs:
                kwargs['profile_metadata'].update(document)

        session = SimpleNamespace(run=native)
        def run():
            return metadata.run_profiled_session(session, 12345)

        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {
                'PROFILE_FILTER_LEVEL': '0', 'ENABLE_PROFILE_AICORE': 'OFF',
                'TD_PROFILE_METADATA_DIR': tmp}):
            run()
            self.assertEqual(calls[-1], {})
            self.assertEqual(list(Path(tmp).iterdir()), [])
            with patch.dict('os.environ', {'PROFILE_FILTER_LEVEL': '2'}):
                run()
                run()
            with patch.dict('os.environ', {'ENABLE_PROFILE_AICORE': 'ON'}):
                run()
            paths = sorted(Path(tmp).glob('*/profile_metadata.json'))
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(json.loads(path.read_text()) == document for path in paths))
            def failed_run(*args, **kwargs):
                raise RuntimeError('session launch failed')
            session.run = failed_run
            with patch.dict('os.environ', {'PROFILE_FILTER_LEVEL': '2'}):
                with self.assertRaisesRegex(RuntimeError, 'launch failed'):
                    run()
            self.assertEqual(len(list(Path(tmp).glob('*/profile_metadata.json'))), 3)


if __name__ == '__main__':
    unittest.main()
