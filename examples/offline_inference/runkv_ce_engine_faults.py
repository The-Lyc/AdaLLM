# SPDX-License-Identifier: Apache-2.0
"""Test-only engine fault injection; no production backend API changes.

The completion fault redirects raw signal writes to an unused 64-byte region
of the same registered signal page. CUDA continues waiting on the original
done word. A real, stream-ordered CUDA write releases the redirected HOST gate.
No expected completion word is written and no published command is patched.
"""

from __future__ import annotations

import ctypes
import signal
import threading
import time
import traceback
from typing import Any


class EngineFault:
    def __init__(self, args: Any, runner: Any, torch: Any, report: dict, save: Any):
        self.args, self.runner, self.torch = args, runner, torch
        self.report, self.save = report, save
        self.backend = runner._ce_backend
        self.injected = False
        self.injecting = False
        self.generation = 0
        self.signal_cpu = 0
        self.gate_cuda = 0
        # Dynamic replay can skip every H2D block at layer zero. Inject its
        # first actual copy batch; later pre-hook timing must then wait for it.
        self.target_layer = (
            None
            if args.fault_target == "feedback"
            else len(runner.cpu_kv_caches_per_layer) - 1
        )
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.write_value = self.driver.cuStreamWriteValue32_v2
        self.write_value.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.write_value.restype = ctypes.c_int
        report["fault"] = {
            "kind": args.fault,
            "target": args.fault_target,
            "target_layer": self.target_layer,
            "description": (
                "completion-address diversion; original done is never written"
                if args.fault == "done"
                else "finite CUDA producer delay before the HOST gate"
            ),
            "wait_sites": [],
            "injected": False,
        }
        # Warm the CUDA sleep kernel while the ordinary initialization deadline
        # is still active; compilation must not consume the injected deadline.
        torch.cuda._sleep(1)
        ready = torch.cuda.Event()
        ready.record()
        self.backend.wait_event(ready)

    def _write(self, stream: int, address: int, value: int) -> None:
        status = self.write_value(stream, address, value, 0)
        if status:
            raise RuntimeError(f"fault injector cuStreamWriteValue32 failed: {status}")

    def snapshot(self) -> dict[str, int]:
        if not self.signal_cpu:
            return {}

        def word(offset: int) -> int:
            return ctypes.c_uint32.from_address(self.signal_cpu + offset).value

        return {
            "generation": self.generation,
            "gate": word(48),
            "done": word(32),
            "alternate_gate": word(112),
            "alternate_done": word(96),
            "consumer_marker": word(160),
        }

    def capture(self) -> None:
        snapshot = self.snapshot()
        if snapshot:
            self.report["fault"]["signals"] = snapshot
            if self.args.fault == "done" and (
                snapshot["generation"] > 0
                and snapshot["alternate_done"] == snapshot["generation"]
                and snapshot["done"] == 0
            ):
                self.report["fault"]["redirected_release_observed"] = True
        self.save()

    def install(self) -> None:
        backend, native = self.backend, self.backend._native
        backend.reap_completed()
        if any(slot.ticket is not None for slot in backend._slots):
            raise RuntimeError(
                "prefill left a CE batch in flight before fault injection"
            )
        backend.timeout_s = self.args.fault_timeout
        self.report["fault"]["batch_timeout_s"] = backend.timeout_s
        self.report["fault"]["watchdog_grace_s"] = backend.close_timeout_s
        self.report["fault"]["prefill_completed"] = True
        original_queue = native.AsyncCeQueue
        original_native_enqueue = native.enqueue_async
        original_enqueue = backend.enqueue

        def queue_factory(descriptor: dict, *args: Any, **kwargs: Any) -> Any:
            if self.injecting:
                descriptor = dict(descriptor)
                self.signal_cpu = descriptor["signal_cpu"]
                # The backend invokes this constructor only after the previous
                # slot ticket retired. Reset this unused page so the failure
                # report can distinguish an unwritten done from an older value.
                ctypes.memset(self.signal_cpu, 0, 4096)
                if self.args.fault == "done":
                    descriptor["signal_gpu"] += 64
            return original_queue(descriptor, *args, **kwargs)

        def native_enqueue(
            queue: Any,
            srcs: Any,
            dsts: Any,
            sizes: Any,
            stream: int,
            generation: int,
            gate: int,
            done: int,
        ) -> Any:
            if self.injecting:
                self.generation, self.gate_cuda = generation, gate
                if self.args.fault == "done":
                    self._write(stream, gate + 64, generation)
            ticket = original_native_enqueue(
                queue, srcs, dsts, sizes, stream, generation, gate, done
            )
            if self.injecting:
                # This marker is queued after the actual CUDA done wait. Its
                # CPU-visible word must remain unchanged throughout failure.
                self._write(stream, gate + 112, generation)
            return ticket

        def enqueue(src: Any, dst: Any, ranges: Any, stream: Any, **kwargs: Any) -> Any:
            selected = (
                not self.injected
                and (
                    self.target_layer is None
                    or kwargs.get("layer_idx") == self.target_layer
                )
                and bool(ranges)
            )
            if not selected:
                return original_enqueue(src, dst, ranges, stream, **kwargs)
            self.injected = self.injecting = True
            self.report["fault"].update(
                injected=True, injection_step=1, target_layer=kwargs.get("layer_idx")
            )
            self.report["stage"] = "engine_fault_submission"
            self.save()
            if self.args.fault == "gate":
                with self.torch.cuda.stream(stream):
                    self.torch.cuda._sleep(self.args.fault_delay_cycles)
            try:
                ticket = original_enqueue(src, dst, ranges, stream, **kwargs)
            finally:
                self.injecting = False
            self.capture()

            def observe() -> None:
                # Read only CPU mappings. Never wait on CUDA or manufacture a
                # completion. The worker watchdog terminates this daemon too.
                while True:
                    time.sleep(0.005)
                    self.capture()

            threading.Thread(target=observe, daemon=True).start()
            return ticket

        native.AsyncCeQueue, native.enqueue_async = queue_factory, native_enqueue
        backend.enqueue = enqueue
        for mapper in self.runner.paged_block_mappers:
            original_wait = mapper.wait_cuda_event

            def wait(event: Any, _original: Any = original_wait) -> Any:
                if self.injected:
                    names = [frame.name for frame in traceback.extract_stack(limit=40)]
                    actual = (
                        "feedback"
                        if "_runkv_pre_hook" in names
                        else "step_end"
                        if "sync_all_offloads" in names
                        else "other"
                    )
                    entry = {
                        "target": actual,
                        "stack": names,
                        "pending_at_entry": not event.query(),
                    }
                    sites = self.report["fault"]["wait_sites"]
                    if entry not in sites:
                        sites.append(entry)
                    self.report["stage"] = f"engine_fault_wait_{actual}"
                    self.capture()
                return _original(event)

            mapper.wait_cuda_event = wait
        self.save()


def classify_expected_failure(report: dict[str, Any], kind: str, target: str) -> bool:
    """Accept only an evidenced engine failure terminated by its own monitor."""
    fault = report.get("fault", {})
    words = fault.get("signals", {})
    generation = words.get("generation", 0)
    checks = {
        "prefill_completed": bool(fault.get("prefill_completed")),
        "decode_fault_injected": bool(fault.get("injected")),
        "actual_wait_target_observed": any(
            entry.get("target") == target and entry.get("pending_at_entry")
            for entry in fault.get("wait_sites", [])
        ),
        "expected_done_never_completed": bool(generation and words.get("done") == 0),
        "consumer_did_not_pass_wait": words.get("consumer_marker") == 0,
        "worker_terminated_by_signal": report.get("child_returncode")
        in (-signal.SIGTERM, -signal.SIGKILL),
        "independent_worker_watchdog_fired": "runkv_ce watchdog: worker"
        in report.get("stderr_tail", ""),
        "outer_supervisor_was_not_timeout_source": report.get("status") != "timed_out",
    }
    if kind == "done":
        checks["real_raw_release_diverted"] = bool(
            generation
            and words.get("gate") == generation
            and words.get("alternate_done") == generation
            and fault.get("redirected_release_observed")
        )
    else:
        checks["producer_gate_still_blocked"] = bool(
            generation and words.get("gate", generation) < generation
        )
    report["fault_checks"] = checks
    report["supervisor_status"] = report.get("status")
    accepted = all(checks.values())
    report["status"] = "expected_failure" if accepted else "fault_probe_failed"
    return accepted
