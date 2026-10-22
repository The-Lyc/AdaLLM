# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only validation and supervisor tests for the stage-one CE backend.

Run directly without importing the repository's GPU-dependent conftest:
    python tests/v1/kv_offload/test_runkv_ce_pipeline.py
or:
    pytest --noconftest tests/v1/kv_offload/test_runkv_ce_pipeline.py

GPU interoperability is tested by the separately supervised probe, not inferred
from these range-validation and process-management checks.
"""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_PROBE = (
    Path(__file__).resolve().parents[3]
    / "examples/offline_inference/probe_runkv_ce_interop.py"
)
_SPEC = importlib.util.spec_from_file_location("_runkv_ce_probe", _PROBE)
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)
backend_module = probe._load_backend_module()


class TestCopyRangeValidation(unittest.TestCase):
    def test_source_overlap_is_allowed_and_destination_adjacency_is_allowed(self):
        ranges = [(8, 16, 16), (0, 0, 16)]
        self.assertEqual(backend_module.validate_copy_ranges(ranges, 24, 32, 2), ranges)

    def test_source_bounds_are_the_view_not_its_larger_owning_storage(self):
        for source_offset, length in [(32, 1), (31, 2), (64, 1)]:
            with (
                self.subTest(offset=source_offset, length=length),
                self.assertRaisesRegex(ValueError, "registered tensor view"),
            ):
                backend_module.validate_copy_ranges(
                    [(source_offset, 0, length)], 32, 128, 4
                )

    def test_destination_bounds_are_checked_before_submission(self):
        for destination_offset, length in [(32, 1), (31, 2), (64, 1)]:
            with (
                self.subTest(offset=destination_offset, length=length),
                self.assertRaisesRegex(ValueError, "staging allocation"),
            ):
                backend_module.validate_copy_ranges(
                    [(0, destination_offset, length)], 128, 32, 4
                )

    def test_destination_overlap_is_rejected_independent_of_input_order(self):
        cases = [
            [(0, 0, 16), (16, 8, 16)],
            [(16, 8, 16), (0, 0, 16)],
            [(0, 0, 32), (32, 8, 8)],
            [(0, 0, 8), (8, 0, 8)],
        ]
        for ranges in cases:
            with (
                self.subTest(ranges=ranges),
                self.assertRaisesRegex(ValueError, "Destination ranges overlap"),
            ):
                backend_module.validate_copy_ranges(ranges, 64, 64, 4)

    def test_uint64_overflow_is_rejected_without_wrapping(self):
        maximum = (1 << 64) - 1
        cases = [
            ([], maximum + 1, 16),
            ([], 16, maximum + 1),
            ([(maximum, 0, 2)], maximum, 16),
            ([(0, maximum, 2)], 16, maximum),
            ([(maximum + 1, 0, 1)], maximum, 16),
            ([(0, 0, maximum + 1)], maximum, maximum),
        ]
        for ranges, source_bytes, target_bytes in cases:
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                backend_module.validate_copy_ranges(
                    ranges, source_bytes, target_bytes, 4
                )

    def test_hardware_length_limit_splits_and_advances_both_offsets(self):
        maximum = 0xFFFFFFFF
        result = backend_module.validate_copy_ranges(
            [(11, 13, maximum + 19)], maximum + 30, maximum + 32, 2
        )
        self.assertEqual(result, [(11, 13, maximum), (11 + maximum, 13 + maximum, 19)])
        self.assertEqual(
            backend_module.validate_copy_ranges([(0, 0, maximum)], maximum, maximum, 1),
            [(0, 0, maximum)],
        )

    def test_copy_capacity_counts_hardware_splits(self):
        maximum = 0xFFFFFFFF
        with self.assertRaisesRegex(ValueError, "capacity is 1"):
            backend_module.validate_copy_ranges(
                [(0, 0, maximum + 1)], maximum + 1, maximum + 1, 1
            )
        with self.assertRaisesRegex(ValueError, "capacity is 1"):
            backend_module.validate_copy_ranges([(0, 0, 8), (8, 8, 8)], 16, 16, 1)
        excessive_length = maximum * (backend_module.MAX_COPIES + 1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            backend_module.validate_copy_ranges(
                [(0, 0, excessive_length)],
                excessive_length,
                excessive_length,
                backend_module.MAX_COPIES,
            )

    def test_empty_batch_is_valid_but_zero_length_copy_is_not(self):
        self.assertEqual(backend_module.validate_copy_ranges([], 16, 16, 1), [])
        with self.assertRaisesRegex(ValueError, "lengths positive"):
            backend_module.validate_copy_ranges([(0, 0, 0)], 16, 16, 1)

    def test_invalid_offsets_lengths_and_limits_are_rejected(self):
        for ranges in [
            [(-1, 0, 1)],
            [(0, -1, 1)],
            [(0, 0, -1)],
            [(True, 0, 1)],
            [(0, 0, 1.5)],
            [(0, 1)],
        ]:
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                backend_module.validate_copy_ranges(ranges, 16, 16, 1)
        for source_bytes, target_bytes, capacity in [
            (0, 16, 1),
            (16, 0, 1),
            (16, 16, 0),
            (16, 16, True),
            (16, 16, backend_module.MAX_COPIES + 1),
        ]:
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                backend_module.validate_copy_ranges(
                    [], source_bytes, target_bytes, capacity
                )

    def test_empty_copy_does_not_wait_or_touch_native_submission(self):
        backend = backend_module.CePipelineBackend.__new__(
            backend_module.CePipelineBackend
        )
        backend._closed = backend._poisoned = False
        backend._thread_id = threading.get_ident()
        backend.max_copies = 4
        src = SimpleNamespace(_backend=backend, nbytes=16)
        dst = SimpleNamespace(_backend=backend, nbytes=16)
        with patch.object(backend, "_wait_cuda") as wait_cuda:
            self.assertEqual(
                backend.copy_sync(src, dst, []),
                {"copies": 0, "bytes": 0, "doorbells": 0},
            )
        wait_cuda.assert_not_called()

    def test_sleep_mode_is_rejected_before_loading_optional_dependencies(self):
        with (
            patch.object(backend_module.importlib, "import_module") as importer,
            self.assertRaisesRegex(ValueError, "does not support sleep mode"),
        ):
            backend_module.CePipelineBackend(
                tinygrad_path="unused", enable_sleep_mode=True
            )
        importer.assert_not_called()


class TestProbeSupervisor(unittest.TestCase):
    def run_child(self, source: str, timeout_s: float = 5.0):
        with tempfile.TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "report.json"
            command = [sys.executable, "-c", source, str(report_path)]
            return probe.run_supervised(
                command, timeout_s=timeout_s, report_path=report_path
            )

    def test_timeout_preserves_stage_and_reaps_child(self):
        result = self.run_child(
            "import json, os, pathlib, sys, time\n"
            "pathlib.Path(sys.argv[1]).write_text(json.dumps({\n"
            " 'status': 'running', 'stage': 'raw_completion',\n"
            " 'child_pid': os.getpid(), 'checks': ['cuda_available']}))\n"
            "time.sleep(60)\n",
            timeout_s=1.0,
        )
        self.assertEqual(result["status"], "timed_out")
        self.assertEqual(result["stage"], "raw_completion")
        self.assertEqual(result["checks"], ["cuda_available"])
        self.assertLess(result["child_returncode"], 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(result["child_pid"], 0)

    def test_failure_preserves_diagnostic_and_logs(self):
        result = self.run_child(
            "import json, pathlib, sys\n"
            "pathlib.Path(sys.argv[1]).write_text(json.dumps({\n"
            " 'status': 'failed', 'stage': 'import_allocation',\n"
            " 'error': 'incompatible export object'}))\n"
            "print('driver detail', file=sys.stderr)\n"
            "sys.exit(3)\n"
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stage"], "import_allocation")
        self.assertEqual(result["error"], "incompatible export object")
        self.assertIn("driver detail", result["stderr_tail"])

    def test_zero_exit_without_validation_is_failure(self):
        result = self.run_child("pass")
        self.assertEqual(result["status"], "failed")
        self.assertIn("without a completed passing report", result["error"])

    def test_nonzero_exit_cannot_report_pass(self):
        result = self.run_child(
            "import json, pathlib, sys\n"
            "pathlib.Path(sys.argv[1]).write_text(json.dumps({\n"
            " 'status': 'passed', 'stage': 'complete'}))\n"
            "sys.exit(7)\n"
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["child_returncode"], 7)

    def test_success_requires_completed_report_and_zero_exit(self):
        result = self.run_child(
            "import json, pathlib, sys\n"
            "pathlib.Path(sys.argv[1]).write_text(json.dumps({\n"
            " 'status': 'passed', 'stage': 'complete',\n"
            " 'checks': ['raw_ce_to_cuda', 'existing_uva_d2h']}))\n"
        )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["child_returncode"], 0)

    def test_malformed_report_is_failure(self):
        result = self.run_child(
            "import pathlib, sys\npathlib.Path(sys.argv[1]).write_text('not json')\n"
        )
        self.assertEqual(result["status"], "failed")

    def test_launch_error_has_stage_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = probe.run_supervised(
                [str(Path(temporary) / "missing-python")],
                timeout_s=5.0,
                report_path=Path(temporary) / "report.json",
            )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["stage"], "child_startup")
        self.assertIn("FileNotFoundError", result["error"])

    def test_no_cuda_reports_failure_without_loading_backend(self):
        fake_torch = SimpleNamespace(
            __version__="test",
            version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        with tempfile.TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "report.json"
            args = SimpleNamespace(
                device=0, tinygrad=Path("unused"), _report_file=report_path
            )
            with (
                patch.dict(sys.modules, {"torch": fake_torch}),
                patch.object(probe, "_load_backend_module") as backend_loader,
            ):
                exit_code = probe._run_child(args)
            backend_loader.assert_not_called()
            report = json.loads(report_path.read_text())
        self.assertEqual(exit_code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["stage"], "cuda_availability")
        self.assertIn("GPU checks were not run", report["error"])
        self.assertEqual(report["checks"], [])

    def test_failure_keeps_updated_backend_diagnostics_across_cleanup(self):
        diagnostics = {"stage": "nvk_initialized"}

        def fail_allocation(*args, **kwargs):
            diagnostics.update(stage="allocation_failed", native_detail="driver error")
            raise RuntimeError("allocation failed")

        def close():
            diagnostics["stage"] = "closed"

        fake_backend = SimpleNamespace(diagnostics=diagnostics, close=close)
        fake_backend_module = SimpleNamespace(
            CePipelineBackend=lambda *args, **kwargs: fake_backend
        )
        fake_torch = SimpleNamespace(empty=fail_allocation, uint8=object())
        args = SimpleNamespace(device=0, tinygrad=Path("unused"), timeout=5.0)
        report = {"checks": []}
        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            probe._exercise_interop(
                args, fake_torch, fake_backend_module, report, lambda stage: None
            )
        self.assertEqual(report["backend"]["native_detail"], "driver error")
        self.assertEqual(report["backend"]["stage"], "closed")
        self.assertEqual(report["backend_at_failure"]["stage"], "allocation_failed")

    def test_nonpositive_or_infinite_timeout_is_rejected(self):
        for timeout in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                probe.run_supervised(
                    [sys.executable, "-c", "pass"],
                    timeout_s=timeout,
                    report_path=Path("unused.json"),
                )


if __name__ == "__main__":
    unittest.main()
