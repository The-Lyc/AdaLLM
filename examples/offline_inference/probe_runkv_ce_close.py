#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prove that failed-worker supervision survives traceback-owned CUDA views.

This disposable child executes the real runner exception wrapper and CE close
path. Its synthetic forward queues an unflushed consumer and raises while a
tensor view is local to the traceback. After verifying the drained view, the
child blocks in a native call holding the GIL. Only evidence-backed termination
by the independent CE watchdog is classified as expected_failure.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

_MAPPER_PATH = Path(__file__).with_name("probe_runkv_ce_mapper.py")
_SPEC = importlib.util.spec_from_file_location("_ce_close_mapper", _MAPPER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mapper_probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mapper_probe)
supervisor = mapper_probe.supervisor

_EVIDENCE = {
    "original_forward_exception_preserved",
    "unflushed_consumer_pending_when_forward_raised",
    "error_close_waited_for_compute_tail",
    "error_close_cleared_runner_bindings",
    "traceback_kept_cuda_view_alive_after_close",
    "traceback_view_contains_completed_consumer_write",
    "failed_worker_retains_device_lease",
    "failed_worker_watchdog_still_running",
}
_UNREGISTER_EVIDENCE = {
    "all_ce_and_cuda_work_drained_before_fault",
    "first_external_signal_unregister_succeeded",
    "native_close_propagates_unregister_error",
    "failed_close_did_not_release_nvk_aliases_or_host_pages",
    "failed_close_retains_signal_slots_and_mapping_owner",
    "failed_close_preserves_runner_views",
    "failed_close_quarantines_backend",
}
_UNREGISTER_ERRORS = (
    "CUDA_ERROR_INVALID_VALUE",
    "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED",
)


def classify_expected_failure(report: dict[str, Any]) -> bool:
    common = report.get("status") == "failed" and "runkv_ce watchdog:" in report.get(
        "stderr_tail", ""
    )
    if report.get("case") == "unregister_error":
        accepted = (
            common
            and report.get("stage") == "unregister_failure_retained"
            and report.get("child_returncode") == -signal.SIGKILL
            and _UNREGISTER_EVIDENCE.issubset(report.get("checks", []))
            and report.get("poisoned") is True
            and "cuMemHostUnregister" in report.get("close_error", "")
            and any(
                error in report.get("close_error", "") for error in _UNREGISTER_ERRORS
            )
        )
    elif report.get("case") == "traceback":
        accepted = (
            common
            and report.get("stage") == "native_cleanup_blocked"
            and report.get("child_returncode") == -signal.SIGTERM
            and _EVIDENCE.issubset(report.get("checks", []))
            and report.get("backend", {}).get("stage") == "failed_worker_drained"
            and "CE worker failed; awaiting process exit"
            in report.get("stderr_tail", "")
        )
    else:
        accepted = False
    if accepted:
        report["status"] = "expected_failure"
        report["checks"].append("independent_watchdog_terminates_native_cleanup_block")
    return accepted


class InjectedForwardError(RuntimeError):
    pass


def _block_native() -> None:
    # PyDLL holds the GIL, so a worker Python thread cannot rescue this wait.
    libc = ctypes.PyDLL(None)
    libc.sleep.argtypes = [ctypes.c_uint]
    libc.sleep.restype = ctypes.c_uint
    libc.sleep(10)


def _unregister_failure(torch, runner, mapper, backend, report, stage) -> None:
    stage("drain_before_unregister_fault")
    mapper._assign_slots([0, 4])
    mapper.load_layer_async("layer0", 0)
    mapper.sync_load_layer(0)
    mapper.flush_layer_async("layer0", 0, set())
    mapper.sync_all_offloads()
    backend.reap_completed()
    assert all(slot.ticket is None and slot.queue is None for slot in backend._slots)
    report["checks"].append("all_ce_and_cuda_work_drained_before_fault")
    slots = list(backend._slots)
    address = slots[0].cuda_mapping.host_address
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuMemHostUnregister.argtypes = [ctypes.c_void_p]
    driver.cuMemHostUnregister.restype = ctypes.c_int
    result = driver.cuMemHostUnregister(address)
    assert result == 0, f"external cuMemHostUnregister returned {result}"
    report["checks"].append("first_external_signal_unregister_succeeded")
    releases = []
    release_mapping = backend._release_mapping

    def observed_release(*args, **kwargs):
        releases.append({"owned_host": bool(kwargs.get("owned_host", False))})
        return release_mapping(*args, **kwargs)

    backend._release_mapping = observed_release
    # Preserve the error evidence after immediate SIGTERM; the monitor must
    # escalate to SIGKILL after the configured close grace period.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    stage("actual_runner_close_with_unregistered_signal")
    try:
        runner.close_runkv_ce_backend()
    except RuntimeError as caught:
        report["close_error"] = str(caught)
        assert "cuMemHostUnregister" in str(caught)
        assert any(error in str(caught) for error in _UNREGISTER_ERRORS)
        report["checks"].append("native_close_propagates_unregister_error")
        assert not releases
        report["release_mapping_calls"] = releases
        report["checks"].append(
            "failed_close_did_not_release_nvk_aliases_or_host_pages"
        )
        assert len(backend._slots) == len(slots)
        assert all(left is right for left, right in zip(backend._slots, slots))
        assert slots[0].cuda_mapping.host_address == address
        report["checks"].append("failed_close_retains_signal_slots_and_mapping_owner")
        assert runner._ce_backend is backend
        assert runner.kv_buffers and runner.paged_block_mappers
        report["checks"].append("failed_close_preserves_runner_views")
        report["poisoned"] = backend._poisoned
        assert backend._poisoned and not backend._closed
        report["checks"].append("failed_close_quarantines_backend")
        stage("unregister_failure_retained")
        _block_native()
        raise AssertionError("watchdog did not terminate failed close") from caught
    else:
        raise AssertionError("native close silently accepted a second unregister")


def _run_child(args: Any) -> int:
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "import_torch",
        "checks": [],
        "verification_scope": "actual_runner_exception_close_and_traceback_tail",
        "close_timeout_s": args.close_timeout,
        "case": args.case,
    }

    def stage(name: str) -> None:
        report["stage"] = name
        supervisor._write_report(args._report_file, report)

    stage("import_torch")
    try:
        import torch

        from vllm.v1.worker.gpu_model_runner import GPUModelRunner, PagedBlockMapper
        from vllm.v1.worker.runkv_ce_pipeline import _ACTIVE_BACKENDS

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; exceptional close was not tested")
        torch.cuda.set_device(args.device)
        stage("initialize_actual_runner_resources")
        runner, mapper = mapper_probe._make_runner(
            torch, GPUModelRunner, PagedBlockMapper, args
        )
        runner.use_runkv = True
        runner.kv_offload_config.h2d_copy_mode = "ce_pipeline"
        backend = runner._ce_backend
        report["backend"] = backend.diagnostics
        report["native_extension"] = backend._native.__file__
        if args.case == "unregister_error":
            _unregister_failure(torch, runner, mapper, backend, report, stage)
            raise AssertionError("unregister fault unexpectedly returned")
        compute = torch.cuda.Stream(device=args.device)
        consumer_tail = torch.cuda.Event()
        sentinel = 1234.0

        # Warm all kernels used by the measured consumer and post-close check.
        torch.cuda._sleep(1)
        mapper.gpu_buffers[0].fill_(sentinel)
        torch.eq(mapper.gpu_buffers[0], sentinel).all().item()
        warmed = torch.cuda.Event()
        warmed.record(torch.cuda.current_stream(args.device))
        backend.wait_event(warmed)
        mapper._assign_slots([0, 4])
        mapper.load_layer_async("layer0", 0)
        injected = InjectedForwardError("synthetic forward failed after CUDA enqueue")

        def failing_execute(scheduler_output, intermediate_tensors):
            gpu_buffer = mapper.gpu_buffers[0][:, :4]
            mapper.sync_load_layer(0)
            torch.cuda._sleep(args.delay_cycles)
            gpu_buffer.fill_(sentinel)
            consumer_tail.record(compute)
            if consumer_tail.query():
                raise RuntimeError("consumer finished early; increase --delay-cycles")
            report["checks"].append("unflushed_consumer_pending_when_forward_raised")
            # Do not flush or record a mapper release. The actual runner close
            # must discover this consumer through its current-stream tail.
            raise injected

        runner._execute_model = failing_execute
        stage("actual_execute_model_exception_wrapper")
        close_started = time.monotonic()
        with torch.cuda.stream(compute):
            try:
                runner.execute_model(object())
            except InjectedForwardError as caught:
                assert caught is injected
                report["checks"].append("original_forward_exception_preserved")
                assert backend._closed
                assert backend.diagnostics["stage"] == "failed_worker_drained"
                assert consumer_tail.query(), "close returned before compute finished"
                report["close_wait_ms"] = (time.monotonic() - close_started) * 1000
                report["checks"].append("error_close_waited_for_compute_tail")
                assert runner._ce_backend is None
                assert not runner.kv_buffers and not runner.paged_block_mappers
                modules = runner.compilation_config.static_forward_context.values()
                assert all(not module.kv_cache for module in modules)
                report["checks"].append("error_close_cleared_runner_bindings")

                retained_view = None
                retained_traceback = caught.__traceback__
                while retained_traceback is not None:
                    frame = retained_traceback.tb_frame
                    if frame.f_code.co_name == "failing_execute":
                        retained_view = frame.f_locals["gpu_buffer"]
                        break
                    retained_traceback = retained_traceback.tb_next
                assert retained_view is not None
                report["checks"].append("traceback_kept_cuda_view_alive_after_close")
                assert torch.eq(retained_view, sentinel).all().item()
                report["checks"].append(
                    "traceback_view_contains_completed_consumer_write"
                )
                assert _ACTIVE_BACKENDS.get(backend._device_key) is backend
                report["checks"].append("failed_worker_retains_device_lease")
                backend._watchdog.check()
                report["checks"].append("failed_worker_watchdog_still_running")
                report["native_block_seconds"] = 10
                stage("native_cleanup_blocked")
                _block_native()
                raise AssertionError(
                    "failed-worker watchdog did not terminate child"
                ) from caught
            else:
                raise AssertionError("synthetic forward did not raise")
    except BaseException as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        supervisor._write_report(args._report_file, report)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tinygrad", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--case", choices=["traceback", "unregister_error"], default="traceback"
    )
    parser.add_argument("--timeout", type=supervisor._positive_seconds, default=60)
    parser.add_argument(
        "--batch-timeout", type=supervisor._positive_seconds, default=10
    )
    parser.add_argument(
        "--close-timeout", type=supervisor._positive_seconds, default=0.5
    )
    parser.add_argument(
        "--delay-cycles", type=supervisor._positive_int, default=800_000_000
    )
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--_report-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.device < 0:
        parser.error("--device must be nonnegative")
    if args._report_file:
        return _run_child(args)
    with tempfile.TemporaryDirectory(prefix="runkv-ce-close-") as temporary:
        progress = Path(temporary) / "progress.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--tinygrad",
            str(args.tinygrad.resolve()),
            "--device",
            str(args.device),
            "--case",
            args.case,
            "--batch-timeout",
            str(args.batch_timeout),
            "--close-timeout",
            str(args.close_timeout),
            "--delay-cycles",
            str(args.delay_cycles),
            "--json-output",
            str(args.json_output),
            "--_report-file",
            str(progress),
        ]
        report = supervisor.run_supervised(
            command, timeout_s=args.timeout, report_path=progress
        )
    accepted = classify_expected_failure(report)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    supervisor._write_report(args.json_output, report)
    print(json.dumps(report, indent=2))
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
