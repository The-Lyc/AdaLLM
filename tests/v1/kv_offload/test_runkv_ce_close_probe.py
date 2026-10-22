# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks that close-fault reports require real watchdog evidence."""

import copy
import importlib.util
import signal
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples/offline_inference/probe_runkv_ce_close.py"
)
_SPEC = importlib.util.spec_from_file_location("_ce_close_probe_test", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def report(case):
    result = {
        "status": "failed",
        "case": case,
        "stderr_tail": "runkv_ce watchdog: CE worker failed; awaiting process exit",
    }
    if case == "traceback":
        result.update(
            stage="native_cleanup_blocked",
            child_returncode=-signal.SIGTERM,
            checks=sorted(probe._EVIDENCE),
            backend={"stage": "failed_worker_drained"},
        )
    else:
        result.update(
            stage="unregister_failure_retained",
            child_returncode=-signal.SIGKILL,
            checks=sorted(probe._UNREGISTER_EVIDENCE),
            poisoned=True,
            close_error="cuMemHostUnregister: CUDA_ERROR_INVALID_VALUE",
        )
    return result


@pytest.mark.parametrize("case", ["traceback", "unregister_error"])
def test_accepts_only_expected_failure_with_complete_evidence(case):
    result = report(case)
    assert probe.classify_expected_failure(result)
    assert result["status"] == "expected_failure"
    assert result["status"] != "passed"


@pytest.mark.parametrize("case", ["traceback", "unregister_error"])
def test_every_reported_check_is_required(case):
    baseline = report(case)
    for missing in baseline["checks"]:
        result = copy.deepcopy(baseline)
        result["checks"].remove(missing)
        assert not probe.classify_expected_failure(result), missing


@pytest.mark.parametrize("error", probe._UNREGISTER_ERRORS)
def test_accepts_driver_specific_already_unregistered_errors(error):
    result = report("unregister_error")
    result["close_error"] = f"cuMemHostUnregister: {error}"
    assert probe.classify_expected_failure(result)


def test_rejects_unrelated_native_close_errors():
    result = report("unregister_error")
    result["close_error"] = "cuMemHostUnregister: CUDA_ERROR_INVALID_CONTEXT"
    assert not probe.classify_expected_failure(result)


@pytest.mark.parametrize("case", ["traceback", "unregister_error"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "timed_out"),
        ("status", "passed"),
        ("child_returncode", 1),
        ("stderr_tail", "external supervisor terminated child"),
        ("stage", "initialize_actual_runner_resources"),
        ("case", "unknown"),
    ],
)
def test_rejects_unrelated_failures_and_external_timeouts(case, field, value):
    result = report(case)
    result[field] = value
    assert not probe.classify_expected_failure(result)
