#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Supervised stage-two probe for raw CE / CUDA stream ordering.

This exercises the standalone backend, not the model runner. CPU observation
uses bounded event queries; no per-batch CUDA/global synchronization is used.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

_SUPERVISOR_PATH = Path(__file__).with_name("probe_runkv_ce_interop.py")
_SPEC = importlib.util.spec_from_file_location("_runkv_ce_supervisor", _SUPERVISOR_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"cannot load supervisor from {_SUPERVISOR_PATH}")
supervisor = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(supervisor)


def _assert_submission_pending(producer: Any, ready: Any, ticket: Any) -> None:
    """Do not label a run asynchronous when its producer finished too early."""
    if producer.query():
        raise RuntimeError(
            "producer finished before the submission observation; "
            "increase --delay-cycles and rerun to establish asynchronous return"
        )
    if ready.query():
        raise AssertionError("load-ready completed before its delayed producer")
    if ticket.query():
        raise AssertionError("CE ticket retired before its delayed producer")


def _prepare_data(torch: Any, backend: Any, batches: int, pool_depth: int) -> Any:
    source_shape, destination_shape = (2, 9, 16), (2, 7, 16)
    block_bytes = 16 * 4
    source_bytes, destination_bytes = 2 * 9 * block_bytes, 2 * 7 * block_bytes
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    # Every pending batch has its own immutable source view. The CPU never
    # overwrites a source while raw CE may still be reading it.
    needed_bytes = 64 + batches * source_bytes
    owner_bytes = (needed_bytes + page_bytes - 1) // page_bytes * page_bytes
    owner = torch.empty(owner_bytes, dtype=torch.uint8, pin_memory=True)
    storage = owner.untyped_storage()
    if storage.data_ptr() % page_bytes or storage.nbytes() % page_bytes:
        raise RuntimeError("pinned owning storage is not page aligned")
    segments = [(0, 0, 1), (3, 2, 2), (8, 6, 1)]
    ranges = [
        (
            (outer * 9 + src) * block_bytes,
            (outer * 7 + dst) * block_bytes,
            count * block_bytes,
        )
        for outer in range(2)
        for src, dst, count in segments
    ]
    sources, handles, expected = [], [], []
    for batch in range(batches):
        offset = 64 + batch * source_bytes
        source = (
            owner[offset : offset + source_bytes]
            .view(torch.float32)
            .reshape(source_shape)
        )
        source.copy_(torch.arange(source.numel()).reshape(source_shape) + 1000 * batch)
        sources.append(source)
        handles.append(backend.register_host_storage(source))
        answer = torch.full(destination_shape, -17.0, dtype=torch.float32)
        for src, dst, count in segments:
            answer[:, dst : dst + count].copy_(source[:, src : src + count])
        expected.append(answer.to(device=f"cuda:{backend.device}"))
    staging = [backend.allocate_staging(destination_bytes) for _ in range(pool_depth)]
    tensors = [
        item.tensor.view(torch.float32).reshape(destination_shape) for item in staging
    ]
    for tensor in tensors:
        tensor.fill_(-17.0)
    return sources, handles, expected, staging, tensors, ranges


def _run_pipeline(
    args: argparse.Namespace,
    torch: Any,
    module: Any,
    report: dict[str, Any],
    stage: Any,
) -> None:
    stage("initialize_async_backend")
    backend = module.CePipelineAsyncBackend(
        args.device,
        tinygrad_path=args.tinygrad,
        max_copies=16,
        timeout_s=args.batch_timeout,
        pool_depth=args.pool_depth,
    )
    report["backend"] = backend.diagnostics
    try:
        stage("prepare_immutable_sources_and_shared_buffers")
        # Reserve a separate source for the close-with-pending-consumer check.
        sources, handles, expected, staging, tensors, ranges = _prepare_data(
            torch, backend, args.batches + 1, args.pool_depth
        )
        producer = torch.cuda.Stream(device=args.device)
        load = torch.cuda.Stream(device=args.device)
        compute = torch.cuda.Stream(device=args.device)
        # Warm up all CUDA kernels before measuring submission. First-use CUDA
        # module loading can otherwise stall the host behind the delayed work.
        torch.cuda._sleep(1)
        torch.eq(tensors[0], expected[0]).all()
        initialized = torch.cuda.Event()
        initialized.record(torch.cuda.current_stream(args.device))
        backend.wait_event(initialized)

        producer_ready = torch.cuda.Event()
        with torch.cuda.stream(producer):
            torch.cuda._sleep(args.delay_cycles)
            producer_ready.record(producer)
        load.wait_event(producer_ready)
        releases: list[Any] = [None] * args.pool_depth
        tickets, checks = [], []
        stage("enqueue_with_delayed_producer")
        for batch in range(args.batches):
            slot = batch % args.pool_depth
            if releases[slot] is not None:
                load.wait_event(releases[slot])
            started = time.monotonic()
            ticket = backend.enqueue(
                handles[batch], staging[slot], ranges, load, layer_idx=batch
            )
            if ticket is None:
                raise AssertionError("nonempty batch returned no CE ticket")
            returned = time.monotonic()
            ready = torch.cuda.Event()
            ready.record(load)
            if batch == 0:
                _assert_submission_pending(producer_ready, ready, ticket)
                report["first_enqueue_us"] = (returned - started) * 1e6
                report["checks"].append("enqueue_returns_before_producer_and_ready")
                stage("ring_reuse_with_stream_release_events")
            tickets.append(ticket)
            with torch.cuda.stream(compute):
                compute.wait_event(ready)
                # Keep the comparison on CUDA. Reading .item() here would mask
                # missing asynchronous dependencies with a per-batch host wait.
                checks.append(torch.eq(tensors[slot], expected[batch]).all())
                release = torch.cuda.Event()
                release.record(compute)
                releases[slot] = release
            if batch == 0:
                _assert_submission_pending(producer_ready, ready, ticket)
                if release.query():
                    raise AssertionError("queued consumer bypassed the load-ready wait")
                report["checks"].append("queued_consumer_waits_for_load_ready")
            if batch == args.pool_depth - 1:
                if producer_ready.query() or any(item.query() for item in tickets):
                    raise RuntimeError(
                        "the slot pool did not fill while the producer was pending; "
                        "increase --delay-cycles and rerun"
                    )
                report["checks"].append(
                    "full_slot_pool_observed_before_producer_release"
                )
            backend.reap_completed()

        stage("verify_all_batches_after_final_consumer")
        pipeline_tail = torch.cuda.Event()
        pipeline_tail.record(compute)
        backend.wait_event(pipeline_tail)
        if not torch.stack(checks).all().item():
            failed = [index for index, result in enumerate(checks) if not result.item()]
            raise AssertionError(f"CUDA full-buffer checks failed for batches {failed}")
        generations = [ticket.generation for ticket in tickets]
        if any(right <= left for left, right in zip(generations, generations[1:])):
            raise AssertionError("batch generations are not strictly increasing")
        if not all(ticket.query() for ticket in tickets):
            raise AssertionError("completed consumers left an unretired ticket")
        report["batch_generations"] = generations
        report["batch_metrics"] = [dict(ticket.metrics) for ticket in tickets]
        report["checks"].extend(
            [
                "immutable_source_per_pending_batch",
                "k_v_gaps_holes_full_buffer_comparison",
                "more_batches_than_pool_depth",
                "buffer_reuse_waits_for_compute_release",
                "strictly_increasing_generations",
            ]
        )

        stage("close_after_raw_completion_with_delayed_consumer")
        final_batch, slot = args.batches, 0
        load.wait_event(releases[slot])
        final_ticket = backend.enqueue(
            handles[final_batch], staging[slot], ranges, load, layer_idx=final_batch
        )
        final_ready = torch.cuda.Event()
        final_ready.record(load)
        with torch.cuda.stream(compute):
            compute.wait_event(final_ready)
            torch.cuda._sleep(args.delay_cycles)
            final_check = torch.eq(tensors[slot], expected[final_batch]).all()
            compute_tail = torch.cuda.Event()
            compute_tail.record(compute)
        backend.wait_event(final_ready)
        if final_ticket is None or not final_ticket.query():
            raise AssertionError("load-ready completed without signal retirement")
        if compute_tail.query():
            raise RuntimeError(
                "consumer finished before close observation; increase --delay-cycles"
            )
        load_tail, producer_tail = torch.cuda.Event(), torch.cuda.Event()
        load_tail.record(load)
        producer_tail.record(producer)
        surviving_view = tensors[slot][:, 2:4]
        del tensors, staging
        close_started = time.monotonic()
        backend.close(
            last_use_events=[compute_tail, load_tail, producer_tail],
            timeout_s=args.batch_timeout,
        )
        report["close_wait_ms"] = (time.monotonic() - close_started) * 1000
        if not compute_tail.query() or not final_check.item():
            raise AssertionError("close returned before the final consumer completed")
        if not torch.eq(surviving_view, expected[final_batch][:, 2:4]).all().item():
            raise AssertionError("a retained CUDA view did not survive async close")
        report["checks"].extend(
            [
                "raw_completion_precedes_delayed_consumer",
                "close_waits_for_all_stream_tail_events",
                "tensor_view_survives_async_close",
            ]
        )
        report["layout"] = {
            "batches": args.batches,
            "pool_depth": args.pool_depth,
            "source_shape": list(sources[0].shape),
            "destination_shape": [2, 7, 16],
            "copies_per_batch": len(ranges),
        }
        report["verification_scope"] = "standalone_stage_two_pipeline"
    except Exception:
        # GPU waits may still be pending. The supervisor terminates this child;
        # do not claim that an unspecified set of streams was safely drained.
        report["backend_at_failure"] = dict(backend.diagnostics)
        raise


def _wait_after_expected_failure(event: Any, timeout_s: float) -> None:
    """Let the finite fault-injection producer finish without using failed CE."""
    deadline = time.monotonic() + timeout_s
    while not event.query():
        if time.monotonic() >= deadline:
            raise TimeoutError("the finite fault-injection producer did not finish")
        time.sleep(0.0001)


def _run_timeout_case(
    args: argparse.Namespace,
    torch: Any,
    module: Any,
    report: dict[str, Any],
    stage: Any,
) -> None:
    stage("initialize_fault_injection_backend")
    backend = module.CePipelineAsyncBackend(
        args.device,
        tinygrad_path=args.tinygrad,
        max_copies=16,
        timeout_s=args.batch_timeout,
        pool_depth=1,
    )
    report["backend"] = backend.diagnostics
    # Hold the handles for the whole child. Expected failures must not free
    # memory that a queued gate/copy/CUDA wait can still access.
    _sources, handles, expected, staging, tensors, ranges = _prepare_data(
        torch, backend, 1, 1
    )
    producer, load = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda._sleep(1)
    initialized = torch.cuda.Event()
    initialized.record()
    backend.wait_event(initialized, timeout_s=args.batch_timeout)
    if args.case == "gate_timeout":
        # Shorten only the injected batch deadline after cold initialization.
        # The test child records SIGTERM so the query/retention diagnostics can
        # be saved; the independent watchdog's later SIGKILL remains enabled.
        backend.timeout_s = args.fault_timeout
        report["fault_timeout_s"] = args.fault_timeout
        report["watchdog_sigterm_observed"] = False

        def observe_sigterm(signum: int, frame: Any) -> None:
            report["watchdog_sigterm_observed"] = True

        signal.signal(signal.SIGTERM, observe_sigterm)
    producer_ready = torch.cuda.Event()
    with torch.cuda.stream(producer):
        torch.cuda._sleep(args.fault_delay_cycles)
        producer_ready.record(producer)
    load.wait_event(producer_ready)
    ticket = backend.enqueue(handles[0], staging[0], ranges, load, layer_idx=700)
    ready = torch.cuda.Event()
    ready.record(load)
    if ticket is None:
        raise AssertionError("fault-injection batch returned no ticket")
    _assert_submission_pending(producer_ready, ready, ticket)

    if args.case == "host_timeout":
        stage("intentional_unbounded_cuda_wait")
        # Deliberately model an existing unbounded CUDA wait. Only the separate
        # supervisor can enforce --timeout while this execution thread blocks.
        report["expected_host_timeout"] = True
        supervisor._write_report(args._report_file, report)
        ready.synchronize()
        raise RuntimeError(
            "the child outlived the injected delay; set --timeout shorter than "
            "the producer delay to exercise independent host termination"
        )

    stage("observe_unreleased_gate_deadline")
    started = time.monotonic()
    try:
        backend.wait_event(ready, timeout_s=args.batch_timeout)
    except TimeoutError as error:
        report["expected_backend_failure"] = str(error)
        report["fault_observation_ms"] = (time.monotonic() - started) * 1000
    else:
        raise AssertionError("a blocked CE gate did not fail at its batch deadline")
    if producer_ready.query() or ready.query():
        raise AssertionError(
            "the producer was already released when timeout was reported"
        )
    try:
        backend.close(last_use_events=[ready], timeout_s=args.fault_timeout)
    except module.CeInteropError as error:
        report["failed_close_error"] = str(error)
    else:
        raise AssertionError(
            "failed backend allowed close to release in-flight resources"
        )
    report["checks"].extend(
        [
            "unreleased_gate_reports_batch_deadline",
            "timeout_while_producer_and_ready_remain_pending",
            "failed_backend_rejects_resource_release",
        ]
    )
    stage("retain_resources_until_finite_injection_finishes")
    _wait_after_expected_failure(ready, args.batch_timeout)
    if not torch.eq(tensors[0], expected[0]).all().item():
        raise AssertionError(
            "retained resources were invalidated before delayed copy finished"
        )
    report["checks"].append("retained_resources_survive_eventual_gate_release")
    report["verification_scope"] = "standalone_stage_two_expected_gate_timeout"


def _run_child(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "import_torch",
        "device": args.device,
        "tinygrad_path": str(args.tinygrad),
        "checks": [],
        "batch_timeout_s": args.batch_timeout,
        "delay_cycles": args.delay_cycles,
        "case": args.case,
    }

    def stage(name: str) -> None:
        report["stage"] = name
        supervisor._write_report(args._report_file, report)

    stage("import_torch")
    try:
        import torch

        stage("cuda_availability")
        report["torch_version"] = torch.__version__
        report["torch_cuda_version"] = torch.version.cuda
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; asynchronous GPU checks were not run"
            )
        if args.device < 0 or args.device >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {args.device} does not exist")
        torch.cuda.set_device(args.device)
        report["gpu_name"] = torch.cuda.get_device_name(args.device)
        stage("load_backend")
        module = supervisor._load_backend_module()
        if args.case == "pipeline":
            _run_pipeline(args, torch, module, report, stage)
        else:
            _run_timeout_case(args, torch, module, report, stage)
        report.update(status="passed", stage="complete")
        supervisor._write_report(args._report_file, report)
        return 0
    except Exception as error:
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
    parser.add_argument("--timeout", type=supervisor._positive_seconds, default=60.0)
    parser.add_argument(
        "--batch-timeout", type=supervisor._positive_seconds, default=5.0
    )
    parser.add_argument("--pool-depth", type=supervisor._positive_int, default=3)
    parser.add_argument("--batches", type=supervisor._positive_int, default=12)
    parser.add_argument(
        "--case",
        choices=("pipeline", "gate_timeout", "host_timeout"),
        default="pipeline",
    )
    parser.add_argument(
        "--fault-timeout", type=supervisor._positive_seconds, default=0.05
    )
    parser.add_argument(
        "--fault-delay-cycles", type=supervisor._positive_int, default=8_000_000_000
    )
    parser.add_argument(
        "--delay-cycles", type=supervisor._positive_int, default=1_000_000_000
    )
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_report-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.device < 0:
        parser.error("--device must be nonnegative")
    if args.batches <= args.pool_depth:
        parser.error("--batches must exceed --pool-depth to test slot reuse")
    if args._child:
        if args._report_file is None:
            parser.error("the internal child mode requires --_report-file")
        return _run_child(args)
    with tempfile.TemporaryDirectory(prefix="runkv-ce-async-") as temporary:
        report_path = Path(temporary) / "progress.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_child",
            "--_report-file",
            str(report_path),
            "--tinygrad",
            str(args.tinygrad.resolve()),
            "--device",
            str(args.device),
            "--timeout",
            str(args.timeout),
            "--batch-timeout",
            str(args.batch_timeout),
            "--pool-depth",
            str(args.pool_depth),
            "--batches",
            str(args.batches),
            "--delay-cycles",
            str(args.delay_cycles),
            "--case",
            args.case,
            "--fault-timeout",
            str(args.fault_timeout),
            "--fault-delay-cycles",
            str(args.fault_delay_cycles),
        ]
        report = supervisor.run_supervised(
            command, timeout_s=args.timeout, report_path=report_path
        )
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        supervisor._write_report(args.json_output, report)
    print(json.dumps(report, indent=2))
    return {"passed": 0, "failed": 1, "timed_out": 124}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
