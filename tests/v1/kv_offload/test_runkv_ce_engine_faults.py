# SPDX-License-Identifier: Apache-2.0
"""Fault reports must prove actual waiting and independent worker termination."""

import copy
import importlib.util
import signal
import unittest
from pathlib import Path

PATH = (
    Path(__file__).resolve().parents[3]
    / "examples/offline_inference/runkv_ce_engine_faults.py"
)
SPEC = importlib.util.spec_from_file_location("_ce_engine_faults", PATH)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class TestFaultEvidence(unittest.TestCase):
    def report(self):
        return {
            "status": "failed",
            "child_returncode": -signal.SIGTERM,
            "stderr_tail": "runkv_ce watchdog: worker 123 deadline exceeded",
            "fault": {
                "prefill_completed": True,
                "injected": True,
                "redirected_release_observed": True,
                "wait_sites": [{"target": "feedback", "pending_at_entry": True}],
                "signals": {
                    "generation": 7,
                    "gate": 7,
                    "done": 0,
                    "alternate_done": 7,
                    "consumer_marker": 0,
                },
            },
        }

    def test_expected_failure_is_not_reported_as_normal_success(self):
        report = self.report()
        self.assertTrue(module.classify_expected_failure(report, "done", "feedback"))
        self.assertEqual(report["status"], "expected_failure")
        self.assertEqual(report["supervisor_status"], "failed")

    def test_missing_completion_wait_or_watchdog_evidence_fails(self):
        original = self.report()
        variants = []
        report = copy.deepcopy(original)
        report["status"] = "timed_out"
        variants.append(report)
        report = copy.deepcopy(original)
        report["fault"]["wait_sites"][0]["pending_at_entry"] = False
        variants.append(report)
        report = copy.deepcopy(original)
        report["fault"]["signals"]["done"] = 7
        variants.append(report)
        report = copy.deepcopy(original)
        report["fault"]["signals"]["alternate_done"] = 0
        variants.append(report)
        report = copy.deepcopy(original)
        report["child_returncode"] = 1
        variants.append(report)
        report = copy.deepcopy(original)
        report["stderr_tail"] = ""
        variants.append(report)
        for report in variants:
            with self.subTest(report=report):
                self.assertFalse(
                    module.classify_expected_failure(report, "done", "feedback")
                )
                self.assertEqual(report["status"], "fault_probe_failed")

    def test_gate_evidence_requires_an_unsatisfied_gate(self):
        report = self.report()
        self.assertFalse(module.classify_expected_failure(report, "gate", "feedback"))
        report = self.report()
        report["fault"]["signals"]["gate"] = 0
        self.assertTrue(module.classify_expected_failure(report, "gate", "feedback"))


if __name__ == "__main__":
    unittest.main()
