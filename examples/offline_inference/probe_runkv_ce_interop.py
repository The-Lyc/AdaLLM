#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the stage-one CE/CUDA interoperability probe in a supervised process.

The supervisor uses only the standard library: CUDA initialization and every
GPU operation happen in a child that can be killed if the driver stops making
progress. A missing GPU or extension is a failed probe, never a passing check.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive duration")
    return seconds


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _write_report(path: Path, report: dict[str, Any]) -> None:
    """Publish progress atomically so the supervisor can read after SIGKILL."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_report(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return report if isinstance(report, dict) else {}


def _log_tail(log: Any, limit: int = 65536) -> str:
    log.seek(0, os.SEEK_END)
    size = log.tell()
    log.seek(max(0, size - limit))
    return log.read().decode("utf-8", errors="replace")


def _kill_child(process: subprocess.Popen[Any]) -> None:
    # start_new_session=True gives this probe its own process group. Include
    # extension/compiler subprocesses in cleanup if initialization spawned any.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_supervised(
    command: list[str], *, timeout_s: float, report_path: Path
) -> dict[str, Any]:
    """Execute a probe and preserve its last stage on failure or timeout."""
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")
    started = time.monotonic()
    timed_out = False
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, start_new_session=True
            )
        except OSError as error:
            return {
                "schema_version": 1,
                "status": "failed",
                "stage": "child_startup",
                "checks": [],
                "error": f"{type(error).__name__}: {error}",
                "child_returncode": None,
                "elapsed_s": time.monotonic() - started,
                "timeout_s": timeout_s,
                "stdout_tail": "",
                "stderr_tail": "",
            }
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_child(process)
        except BaseException:
            _kill_child(process)
            raise

        report = _read_report(report_path)
        report.setdefault("schema_version", 1)
        report.setdefault("stage", "child_startup")
        report.setdefault("checks", [])
        if timed_out:
            report.update(
                status="timed_out",
                error=f"probe exceeded the {timeout_s:g}s host deadline",
            )
        elif process.returncode != 0:
            report["status"] = "failed"
            report.setdefault("error", f"child exited with code {process.returncode}")
        elif report.get("status") != "passed" or report.get("stage") != "complete":
            report.update(
                status="failed",
                error="child exited without a completed passing report",
            )
        report.update(
            child_returncode=process.returncode,
            elapsed_s=time.monotonic() - started,
            timeout_s=timeout_s,
            stdout_tail=_log_tail(stdout),
            stderr_tail=_log_tail(stderr),
        )
        return report


def _load_backend_module() -> Any:
    # Avoid importing vllm.__init__ or an installed vLLM's GPU extensions. This
    # standalone probe must exercise the backend from this checkout.
    root = Path(__file__).resolve().parents[2]
    # Direct script execution normally exposes only examples/offline_inference.
    # Include the checkout so optional extensions built --inplace are found.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    path = root / "vllm/v1/worker/runkv_ce_pipeline.py"
    name = "_runkv_ce_interop_backend"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load backend from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _cuda_access_flags(device: int, address: int) -> dict[str, int | None]:
    """Query VMM metadata without touching a potentially released address."""

    class MemoryLocation(ctypes.Structure):
        # CUDA 12.8 cuda.h: CUmemLocation is an enum (int) and device ordinal.
        _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

    driver = ctypes.CDLL("libcuda.so.1")
    query = driver.cuMemGetAccess
    query.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(MemoryLocation),
        ctypes.c_ulonglong,
    ]
    query.restype = ctypes.c_int
    flags = ctypes.c_ulonglong()
    location = MemoryLocation(1, device)  # CU_MEM_LOCATION_TYPE_DEVICE
    result = query(ctypes.byref(flags), ctypes.byref(location), address)
    return {"result": result, "flags": flags.value if result == 0 else None}


def _run_child(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "import_torch",
        "device": args.device,
        "tinygrad_path": str(args.tinygrad),
        "checks": [],
    }

    def stage(name: str) -> None:
        report["stage"] = name
        _write_report(args._report_file, report)

    stage("import_torch")
    try:
        import torch

        stage("cuda_availability")
        report["torch_version"] = torch.__version__
        report["torch_cuda_version"] = torch.version.cuda
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; stage-one GPU checks were not run")
        if args.device < 0 or args.device >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {args.device} does not exist")
        torch.cuda.set_device(args.device)
        report["gpu_name"] = torch.cuda.get_device_name(args.device)
        stage("load_backend")
        backend_module = _load_backend_module()
        _exercise_interop(args, torch, backend_module, report, stage)
        report.update(status="passed", stage="complete")
        _write_report(args._report_file, report)
        return 0
    except Exception as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        _write_report(args._report_file, report)
        return 1


def _exercise_interop(
    args: argparse.Namespace,
    torch: Any,
    backend_module: Any,
    report: dict[str, Any],
    stage: Any,
) -> None:
    # CUDA synchronizations here are intentional: this is the stage-one memory
    # sharing probe. They are not evidence for the later asynchronous bridge.
    stage("initialize_backend")
    backend = backend_module.CePipelineBackend(
        args.device,
        tinygrad_path=args.tinygrad,
        max_copies=16,
        timeout_s=min(args.timeout, 5.0),
    )
    try:
        # Keep the live dictionary: import failures can add export-object and
        # mapping-stage diagnostics after this point.
        report["backend"] = backend.diagnostics
        stage("allocate_pinned_source")
        page_size = os.sysconf("SC_PAGE_SIZE")
        owner_bytes = 16 * page_size
        source_owner = torch.empty(owner_bytes, dtype=torch.uint8, pin_memory=True)
        storage = source_owner.untyped_storage()
        report["source_storage"] = {
            "address": storage.data_ptr(),
            "nbytes": storage.nbytes(),
            "page_size": page_size,
        }
        if storage.data_ptr() % page_size or storage.nbytes() % page_size:
            raise RuntimeError(
                "PyTorch pinned owning storage is not page aligned; "
                "stage one requires a dedicated backing allocation route"
            )
        outer_slices, source_blocks, target_blocks, block_words = 2, 9, 7, 16
        element_bytes = 4
        block_bytes = block_words * element_bytes
        view_offset = 64
        source_bytes = outer_slices * source_blocks * block_bytes
        source = (
            source_owner[view_offset : view_offset + source_bytes]
            .view(torch.float32)
            .reshape(outer_slices, source_blocks, block_words)
        )
        stage("register_pinned_source_view")
        source_handle = backend.register_host_storage(source)
        if source_handle.view_offset != view_offset:
            raise AssertionError("registration lost the source tensor's storage offset")
        if source_handle.nbytes != source_bytes:
            raise AssertionError("registration reported an incorrect view length")
        stage("register_second_view_of_same_storage")
        second_view = source.reshape(-1)[block_words:]
        second_handle = backend.register_host_storage(second_view)
        if second_handle.view_offset != view_offset + block_bytes:
            raise AssertionError("second registration lost its distinct storage offset")
        if second_handle.raw_address != source_handle.raw_address + block_bytes:
            raise AssertionError(
                "views of the same storage have different raw mappings"
            )
        report["checks"].append("shared_storage_views_use_same_raw_mapping")
        # register_host_storage must retain the owning allocation, not only an
        # integer pointer. The view itself also stays alive for pattern updates.
        del source_owner, storage

        stage("allocate_shared_staging")
        destination = backend.allocate_staging(
            outer_slices * target_blocks * block_bytes
        )
        gpu = destination.tensor.view(torch.float32).reshape(
            outer_slices, target_blocks, block_words
        )
        segments = [(0, 0, 1), (3, 2, 2), (8, 6, 1)]
        ranges = [
            (
                (outer * source_blocks + src) * block_bytes,
                (outer * target_blocks + dst) * block_bytes,
                count * block_bytes,
            )
            for outer in range(outer_slices)
            for src, dst, count in segments
        ]
        report["layout"] = {
            "source_shape": list(source.shape),
            "destination_shape": list(gpu.shape),
            "source_storage_offset_bytes": view_offset,
            "segments": segments,
            "copy_count": len(ranges),
        }
        report["copy_metrics"] = []
        for iteration in range(args.repeats):
            stage(f"raw_ce_copy_{iteration}")
            source.copy_(
                torch.arange(source.numel(), dtype=torch.float32).reshape_as(source)
                + iteration * 1000
            )
            # Different sentinels and patterns expose stale reads or omitted
            # copies on repeated use of the same allocation.
            sentinel = -17.0 - iteration
            gpu.fill_(sentinel)
            torch.cuda.synchronize(args.device)
            metrics = backend.copy_sync(source_handle, destination, ranges)
            report["copy_metrics"].append(metrics)
            expected = torch.full(
                (outer_slices, target_blocks, block_words),
                sentinel,
                dtype=torch.float32,
            )
            for src, dst, count in segments:
                expected[:, dst : dst + count].copy_(source[:, src : src + count])
            stage(f"cuda_verify_{iteration}")
            # Both comparison and reduction execute through the CUDA VA; all
            # copied elements and all untouched destination holes are checked.
            if not torch.eq(gpu, expected.to(gpu.device)).all().item():
                torch.testing.assert_close(gpu.cpu(), expected, rtol=0, atol=0)
                raise AssertionError("CUDA full-buffer comparison failed")
        report["checks"].extend(
            [
                "source_storage_offset",
                "source_gaps_and_destination_holes",
                "distinct_k_v_outer_strides",
                "repeated_raw_ce_to_cuda_full_buffer_check",
            ]
        )

        stage("cuda_write_shared_staging")
        gpu.add_(0.5)
        expected.add_(0.5)
        if not torch.eq(gpu, expected.to(gpu.device)).all().item():
            raise AssertionError("CUDA read/write of the shared allocation failed")
        report["checks"].append("cuda_read_write")

        stage("load_existing_d2h_extension")
        # The existing RunKV kernel dispatches floating point dtypes, so this
        # probe uses float32 even though the backend's allocation is byte based.
        import runkv_kernels

        stage("existing_uva_d2h")
        host_output = torch.full(
            (outer_slices, 10, block_words),
            -29.0,
            dtype=torch.float32,
            pin_memory=True,
        )
        dst_ids = torch.tensor([1, 5, 8], dtype=torch.int64, pin_memory=True)
        src_ids = torch.tensor([0, 3, 6], dtype=torch.int64, pin_memory=True)
        runkv_kernels.batch_copy_blocks(host_output, gpu, dst_ids, src_ids, 1)
        torch.cuda.synchronize(args.device)
        expected_d2h = torch.full_like(host_output, -29.0)
        for src_id, dst_id in zip(src_ids.tolist(), dst_ids.tolist()):
            expected_d2h[:, dst_id].copy_(expected[:, src_id])
        torch.testing.assert_close(host_output, expected_d2h, rtol=0, atol=0)
        report["checks"].append("existing_uva_d2h")

        stage("close_with_surviving_tensor_view")
        allocation_address = gpu.untyped_storage().data_ptr()
        surviving_view = gpu[:, 2:4]
        expected_view = expected[:, 2:4].clone()
        expected_source = source.clone()
        del gpu, destination
        backend.close()
        stage("cpu_use_source_after_backend_close")
        source.add_(7.0)
        torch.testing.assert_close(source, expected_source + 7.0, rtol=0, atol=0)
        report["checks"].append("source_view_survives_unregistration")
        stage("cuda_use_view_after_backend_close")
        surviving_view.add_(2.0)
        retained_expected = (expected_view + 2.0).to(surviving_view.device)
        if not torch.eq(surviving_view, retained_expected).all().item():
            raise AssertionError("shared CUDA allocation did not outlive backend.close")
        torch.cuda.synchronize(args.device)
        stage("query_mapping_with_last_external_view")
        live_access = _cuda_access_flags(args.device, allocation_address)
        report["last_view_mapping"] = {
            "address": allocation_address,
            "while_view_alive": live_access,
            "scope": "CUDA VA access metadata; no freed-address dereference",
        }
        if live_access != {"result": 0, "flags": 3}:
            raise AssertionError("surviving view must retain a read-write CUDA mapping")
        report["checks"].append("last_external_view_retains_cuda_readwrite_mapping")
        del surviving_view
        gc.collect()
        stage("query_mapping_after_last_external_view_deleted")
        released_access = _cuda_access_flags(args.device, allocation_address)
        report["last_view_mapping"]["after_view_deleted"] = released_access
        # CUDA_ERROR_INVALID_VALUE (1) rejects the released VA. Some driver
        # versions return CUDA_SUCCESS with CU_MEM_ACCESS_FLAGS_PROT_NONE (0).
        # Other errors must not be mistaken for successful resource cleanup.
        if released_access not in (
            {"result": 1, "flags": None},
            {"result": 0, "flags": 0},
        ):
            raise AssertionError("last external view deletion retained CUDA VA access")
        report["checks"].append("last_external_view_deletion_revokes_cuda_va_access")
        report["checks"].append("tensor_view_survives_backend_close")
        # Idempotence matters when explicit release is followed by cleanup.
        stage("close_again")
        backend.close()
        report["checks"].append("idempotent_close")
    except Exception:
        # Keep the first failing stage and exception. A separate cleanup error
        # must not hide whether allocation import or correctness failed.
        report["backend_at_failure"] = dict(backend.diagnostics)
        try:
            backend.close()
        except Exception as cleanup_error:
            report["cleanup_error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tinygrad", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--timeout", type=_positive_seconds, default=60.0)
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_report-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.device < 0:
        parser.error("--device must be nonnegative")
    if args._child:
        if args._report_file is None:
            parser.error("the internal child mode requires --_report-file")
        return _run_child(args)

    with tempfile.TemporaryDirectory(prefix="runkv-ce-probe-") as temporary:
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
            "--repeats",
            str(args.repeats),
            "--timeout",
            str(args.timeout),
        ]
        report = run_supervised(
            command, timeout_s=args.timeout, report_path=report_path
        )
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        _write_report(args.json_output, report)
    print(json.dumps(report, indent=2))
    return {"passed": 0, "failed": 1, "timed_out": 124}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
