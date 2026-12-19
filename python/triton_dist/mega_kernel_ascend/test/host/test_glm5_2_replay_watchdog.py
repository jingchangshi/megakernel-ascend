# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host tests for multi-rank replay watchdog parsing and timeout enforcement."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

from triton_dist.mega_kernel_ascend.test.models import test_glm5_2_golden_pipeline as pipeline


class TestReplayWatchdog(unittest.TestCase):
    def test_parse_replay_events_handles_interleaved_and_framed_lines(self):
        self.assertEqual(
            pipeline._parse_replay_events("[rank0] [TD_REPLAY_BEGIN seq=1]\n"),
            [("0", "TD_REPLAY_BEGIN", 1)],
        )
        self.assertEqual(
            pipeline._parse_replay_events("[rank3]:[rank3] [TD_REPLAY_END seq=2]\n"),
            [("3", "TD_REPLAY_END", 2)],
        )
        self.assertEqual(
            pipeline._parse_replay_events(
                "[rank0] [TD_REPLAY_BEGIN seq=1][rank1] [TD_REPLAY_BEGIN seq=1]\n"
            ),
            [("0", "TD_REPLAY_BEGIN", 1), ("1", "TD_REPLAY_BEGIN", 1)],
        )
        self.assertEqual(
            pipeline._parse_replay_events(
                "[rank0] [TD_REPLAY_END][rank2] [TD_REPLAY_BEGIN]\n"
            ),
            [("0", "TD_REPLAY_END", None), ("2", "TD_REPLAY_BEGIN", None)],
        )
        # Diagnostic prose containing a marker token must not forge an event.
        self.assertEqual(
            pipeline._parse_replay_events("[rank2] diagnostic: [TD_REPLAY_BEGIN]\n"),
            [],
        )
        # Unranked lines are accepted only when single-worker fallback is enabled.
        self.assertEqual(
            pipeline._parse_replay_events("[TD_REPLAY_BEGIN seq=4]\n", allow_unranked=True),
            [("worker", "TD_REPLAY_BEGIN", 4)],
        )
        self.assertEqual(
            pipeline._parse_replay_events("[TD_REPLAY_BEGIN seq=4]\n", allow_unranked=False),
            [],
        )

    def test_run_logged_detects_overdue_replay_before_heartbeat_and_on_end(self):
        import tempfile

        script = (
            "import sys, time\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_BEGIN seq=1]\\n'); sys.stdout.flush()\n"
            "time.sleep(0.24)\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_END seq=1]\\n'); sys.stdout.flush()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "overdue.log"
            with self.assertRaises(TimeoutError):
                pipeline._run_logged(
                    [sys.executable, "-c", script],
                    Path(tmp),
                    os.environ.copy(),
                    log,
                    timeout=5.0,
                    interval=1.0,
                    launch_timeout=0.10,
                    memory_devices=2,
                )

    def test_run_logged_rejects_unclosed_replay_on_zero_exit(self):
        import tempfile

        script = (
            "import sys, time\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_BEGIN seq=1]\\n'); sys.stdout.flush()\n"
            "time.sleep(0.02)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "unclosed.log"
            with self.assertRaises(RuntimeError):
                pipeline._run_logged(
                    [sys.executable, "-c", script],
                    Path(tmp),
                    os.environ.copy(),
                    log,
                    timeout=5.0,
                    interval=1.0,
                    launch_timeout=1.0,
                    memory_devices=2,
                )

    def test_run_logged_passes_interleaved_multirank_markers_within_budget(self):
        import tempfile

        script = (
            "import sys, time\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_BEGIN seq=1][rank1] [TD_REPLAY_BEGIN seq=1]\\n')\n"
            "sys.stdout.flush()\n"
            "time.sleep(0.02)\n"
            "sys.stdout.write('[rank1] [TD_REPLAY_END seq=1][rank0] [TD_REPLAY_END seq=1]\\n')\n"
            "sys.stdout.flush()\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_BEGIN seq=2]\\n[rank1] [TD_REPLAY_BEGIN seq=2]\\n')\n"
            "sys.stdout.flush()\n"
            "time.sleep(0.02)\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_END seq=2]\\n[rank1] [TD_REPLAY_END seq=2]\\n')\n"
            "sys.stdout.flush()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "interleaved_ok.log"
            rc = pipeline._run_logged(
                [sys.executable, "-c", script],
                Path(tmp),
                os.environ.copy(),
                log,
                timeout=5.0,
                interval=1.0,
                launch_timeout=0.5,
                memory_devices=2,
            )
            self.assertEqual(rc, 0)

    def test_run_logged_identifies_hanging_rank_after_interleaved_begin(self):
        import tempfile

        script = (
            "import sys, time\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_BEGIN seq=1][rank1] [TD_REPLAY_BEGIN seq=1]\\n')\n"
            "sys.stdout.flush()\n"
            "sys.stdout.write('[rank0] [TD_REPLAY_END seq=1]\\n'); sys.stdout.flush()\n"
            "time.sleep(1.0)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "hang_rank1.log"
            with self.assertRaises(TimeoutError) as ctx:
                pipeline._run_logged(
                    [sys.executable, "-c", script],
                    Path(tmp),
                    os.environ.copy(),
                    log,
                    timeout=5.0,
                    interval=1.0,
                    launch_timeout=0.12,
                    memory_devices=2,
                )
            self.assertIn("'1': 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
