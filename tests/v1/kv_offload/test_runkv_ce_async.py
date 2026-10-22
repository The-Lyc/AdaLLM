# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for honest asynchronous-probe observations.

Run with pytest --noconftest; GPU pipeline verification uses the separately
supervised examples/offline_inference/probe_runkv_ce_async.py entry point.
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_PROBE = (
    Path(__file__).resolve().parents[3]
    / "examples/offline_inference/probe_runkv_ce_async.py"
)
_SPEC = importlib.util.spec_from_file_location("_runkv_ce_async_probe", _PROBE)
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)
backend_module = probe.supervisor._load_backend_module()


def event(completed: bool):
    return SimpleNamespace(query=lambda: completed)


class TestAsyncLifecycle(unittest.TestCase):
    def make_ticket(self, state, deadline=100.0):
        backend = SimpleNamespace(
            _check_open=Mock(), _fail_async=Mock(), _update_watchdog=Mock()
        )
        native = SimpleNamespace(query=Mock(return_value=state))
        ticket = backend_module.CeTicket(backend, 2, native, object(), 9, deadline, 17)
        return backend, native, ticket

    def test_raw_done_alone_does_not_retire_signal_storage(self):
        state = {"raw_done": True, "retired": False, "gate": 9, "done": 9}
        backend, native, ticket = self.make_ticket(state)
        with patch.object(backend_module.time, "monotonic", return_value=10.0):
            self.assertFalse(ticket.query())
        self.assertIs(ticket._native, native)
        self.assertIsNotNone(ticket._queue)
        backend._update_watchdog.assert_not_called()

    def test_retired_ticket_is_safe_after_backend_and_signal_release(self):
        state = {"raw_done": True, "retired": True, "metrics": {"doorbells": 1}}
        backend, native, ticket = self.make_ticket(state)
        self.assertTrue(ticket.query())
        self.assertEqual(ticket.metrics, {"doorbells": 1})
        self.assertIsNone(ticket._native)
        self.assertIsNone(ticket._queue)
        backend._update_watchdog.assert_called_once()
        backend._check_open.side_effect = RuntimeError("backend has been closed")
        native.query.side_effect = AssertionError("signal storage has been released")
        self.assertTrue(ticket.query())

    def test_query_does_not_extend_the_original_batch_deadline(self):
        state = {"raw_done": False, "retired": False, "gate": 0, "done": 0}
        backend, _, ticket = self.make_ticket(state, deadline=10.0)
        with patch.object(backend_module.time, "monotonic", side_effect=[9.9, 10.1]):
            self.assertFalse(ticket.query())
            with self.assertRaisesRegex(TimeoutError, "generation=9.*layer=17.*slot=2"):
                ticket.query()
        self.assertEqual(ticket.deadline, 10.0)
        message = backend._fail_async.call_args.args[0]
        self.assertIn("gate=0, done=0", message)

    def test_native_query_error_marks_backend_failed(self):
        backend, native, ticket = self.make_ticket({})
        native.query.side_effect = RuntimeError("channel error")
        with self.assertRaisesRegex(RuntimeError, "channel error"):
            ticket.query()
        backend._fail_async.assert_called_once()

    def test_reap_keeps_unretired_queue_and_releases_only_retired_slot(self):
        backend = backend_module.CePipelineAsyncBackend.__new__(
            backend_module.CePipelineAsyncBackend
        )
        backend._check_open, backend._update_watchdog = Mock(), Mock()
        pending = SimpleNamespace(
            ticket=SimpleNamespace(query=lambda: False), queue=object()
        )
        retired = SimpleNamespace(
            ticket=SimpleNamespace(query=lambda: True), queue=object()
        )
        backend._slots = [pending, retired]
        self.assertEqual(backend.reap_completed(), 1)
        self.assertIsNotNone(pending.ticket)
        self.assertIsNotNone(pending.queue)
        self.assertIsNone(retired.ticket)
        self.assertIsNone(retired.queue)
        backend._update_watchdog.assert_called_once()

    def make_wait_backend(self):
        backend = backend_module.CePipelineAsyncBackend.__new__(
            backend_module.CePipelineAsyncBackend
        )
        backend._check_open = Mock()
        backend._arm_operation = Mock()
        backend._finish_operation = Mock()
        backend.reap_completed = Mock()
        backend._fail_async = Mock()
        backend.timeout_s = 1.0
        return backend

    def test_event_wait_checks_ticket_failures_before_observing_cuda(self):
        backend = self.make_wait_backend()
        failure = TimeoutError("generation 1 exceeded deadline")
        backend.reap_completed.side_effect = failure
        cuda_event = SimpleNamespace(query=Mock(return_value=True))
        with self.assertRaisesRegex(TimeoutError, "generation 1"):
            backend.wait_event(cuda_event)
        cuda_event.query.assert_not_called()

    def test_event_wait_timeout_quarantines_without_finishing_operation(self):
        backend = self.make_wait_backend()
        with (
            patch.object(backend_module.time, "monotonic", side_effect=[10.0, 11.1]),
            self.assertRaisesRegex(TimeoutError, "wait deadline"),
        ):
            backend.wait_event(event(False))
        backend._fail_async.assert_called_once()
        backend._finish_operation.assert_not_called()

    def test_event_wait_clears_watchdog_operation_only_on_success(self):
        backend = self.make_wait_backend()
        backend.wait_event(event(True))
        backend._finish_operation.assert_called_once()
        backend._fail_async.assert_not_called()

    def test_event_wait_reuses_only_an_equal_or_earlier_execution_deadline(self):
        for execution_deadline, owns_wait in (
            (10.5, False),
            (11.0, False),
            (12.0, True),
        ):
            with self.subTest(execution_deadline=execution_deadline):
                backend = self.make_wait_backend()
                backend._execution_deadline = execution_deadline
                with patch.object(backend_module.time, "monotonic", return_value=10.0):
                    backend.wait_event(event(True))
                self.assertEqual(backend._arm_operation.call_count, int(owns_wait))
                self.assertEqual(backend._finish_operation.call_count, int(owns_wait))
                self.assertEqual(backend._execution_deadline, execution_deadline)
                backend.reap_completed.assert_called_once()

    def test_supervised_event_query_error_still_quarantines(self):
        backend = self.make_wait_backend()
        backend._execution_deadline = 10.5
        cuda_event = SimpleNamespace(
            query=Mock(side_effect=RuntimeError("query error"))
        )
        with (
            patch.object(backend_module.time, "monotonic", return_value=10.0),
            self.assertRaisesRegex(RuntimeError, "query error"),
        ):
            backend.wait_event(cuda_event)
        backend.reap_completed.assert_called_once()
        backend._fail_async.assert_called_once()
        backend._finish_operation.assert_not_called()

    def test_watchdog_tracks_oldest_unretired_batch_not_latest_submission(self):
        backend = backend_module.CePipelineAsyncBackend.__new__(
            backend_module.CePipelineAsyncBackend
        )
        backend._slots = [
            SimpleNamespace(
                ticket=SimpleNamespace(
                    deadline=10.0, generation=1, layer_idx=0, _retired=False
                )
            ),
            SimpleNamespace(
                ticket=SimpleNamespace(
                    deadline=20.0, generation=2, layer_idx=1, _retired=False
                )
            ),
        ]
        backend._operation_deadline, backend._operation_detail = 30.0, "feedback wait"
        backend._watchdog = SimpleNamespace(update=Mock())
        backend._watchdog_state = None
        backend._update_watchdog()
        self.assertEqual(backend._watchdog.update.call_args.args[0], 10.0)
        backend._slots[0].ticket._retired = True
        backend._update_watchdog()
        self.assertEqual(backend._watchdog.update.call_args.args[0], 20.0)

    def test_empty_forward_remains_supervised_when_operation_finishes(self):
        backend = self.make_wait_backend()
        backend._slots = []
        backend._operation_deadline = None
        backend._operation_detail = ""
        backend._watchdog_state = None
        backend._watchdog = SimpleNamespace(update=Mock(), check=Mock())
        with (
            patch.object(backend_module.time, "monotonic", return_value=10.0),
            backend.execution_scope(),
        ):
            self.assertEqual(backend._watchdog.update.call_args.args[0], 11.0)
            backend_module.CePipelineAsyncBackend._finish_operation(backend)
            self.assertEqual(backend._watchdog.update.call_args.args[0], 11.0)
        self.assertIsNone(backend._watchdog.update.call_args.args[0])

    def test_forward_exception_keeps_supervision_for_cleanup(self):
        backend = self.make_wait_backend()
        backend._update_watchdog = Mock()
        with (
            patch.object(backend_module.time, "monotonic", return_value=10.0),
            self.assertRaisesRegex(RuntimeError, "forward failed"),
            backend.execution_scope(),
        ):
            raise RuntimeError("forward failed")
        self.assertEqual(backend._execution_deadline, 11.0)

    def make_closing_backend(self):
        backend = backend_module.CePipelineAsyncBackend.__new__(
            backend_module.CePipelineAsyncBackend
        )
        backend._check_open = Mock()
        backend._arm_operation = Mock()
        backend._update_watchdog = Mock()
        backend.reap_completed = Mock()
        backend._release_mapping = Mock()
        backend._release_notifier_view = Mock()
        backend._watchdog = Mock()
        backend._closed = backend._poisoned = False
        backend._slots = [
            SimpleNamespace(
                ticket=None,
                queue=None,
                cuda_mapping=Mock(),
                command=object(),
                signal=object(),
            )
        ]
        backend._streams, backend._hosts, backend._staging = {}, {}, []
        backend._device_key = b"test-close"
        backend.close_timeout_s = 1.0
        backend.diagnostics = {}
        return backend

    def test_unregister_failure_does_not_unmap_any_signal_or_data_pages(self):
        backend = self.make_closing_backend()
        slot = backend._slots[0]
        slot.cuda_mapping.close.side_effect = RuntimeError("cuMemHostUnregister failed")
        with (
            patch.object(backend_module, "_FAILED_BACKENDS", []),
            self.assertRaisesRegex(RuntimeError, "cuMemHostUnregister failed"),
        ):
            backend.close(last_use_events=[])
        backend._release_mapping.assert_not_called()
        backend._watchdog.close.assert_not_called()
        self.assertEqual(backend._slots, [slot])
        self.assertTrue(backend._poisoned)
        self.assertFalse(backend._closed)

    def test_failed_worker_close_keeps_watchdog_and_fifo_lease(self):
        backend = self.make_closing_backend()
        with (
            patch.object(backend_module, "_FAILED_BACKENDS", []) as retained,
            patch.dict(
                backend_module._ACTIVE_BACKENDS,
                {backend._device_key: backend},
                clear=True,
            ),
        ):
            backend.close(last_use_events=[], worker_failed=True)
            self.assertTrue(backend._closed)
            self.assertIn(backend, retained)
            self.assertIs(backend_module._ACTIVE_BACKENDS[backend._device_key], backend)
        backend._watchdog.close.assert_not_called()
        self.assertIn(
            "awaiting process exit", backend._watchdog.update.call_args.args[1]
        )

    def test_view_cleanup_exception_keeps_supervision_armed(self):
        backend = self.make_closing_backend()
        callback = Mock(side_effect=RuntimeError("failed view cleanup"))
        with (
            patch.object(backend_module, "_FAILED_BACKENDS", []),
            self.assertRaisesRegex(RuntimeError, "failed view cleanup"),
        ):
            backend.close(last_use_events=[], release_views=callback)
        self.assertTrue(backend._poisoned)
        backend._watchdog.close.assert_not_called()


class TestAsyncProbe(unittest.TestCase):
    def test_completed_producer_is_inconclusive_not_asynchronous_success(self):
        with self.assertRaisesRegex(RuntimeError, "increase --delay-cycles"):
            probe._assert_submission_pending(event(True), event(False), event(False))

    def test_ready_before_producer_is_a_failure(self):
        with self.assertRaisesRegex(AssertionError, "load-ready"):
            probe._assert_submission_pending(event(False), event(True), event(False))

    def test_ticket_retired_before_producer_is_a_failure(self):
        with self.assertRaisesRegex(AssertionError, "ticket retired"):
            probe._assert_submission_pending(event(False), event(False), event(True))

    def test_pending_submission_is_observable_without_a_host_wait(self):
        probe._assert_submission_pending(event(False), event(False), event(False))

    def test_missing_cuda_is_failure_without_loading_async_backend(self):
        fake_torch = SimpleNamespace(
            __version__="test",
            version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        with tempfile.TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "progress.json"
            args = SimpleNamespace(
                device=0,
                tinygrad=Path("unused"),
                _report_file=report_path,
                batch_timeout=5.0,
                delay_cycles=1000,
                case="pipeline",
            )
            with (
                patch.dict(sys.modules, {"torch": fake_torch}),
                patch.object(probe.supervisor, "_load_backend_module") as loader,
            ):
                returncode = probe._run_child(args)
            loader.assert_not_called()
            report = json.loads(report_path.read_text())
        self.assertEqual(returncode, 1)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["stage"], "cuda_availability")
        self.assertEqual(report["checks"], [])

    def test_finite_fault_cleanup_has_its_own_deadline(self):
        with self.assertRaisesRegex(TimeoutError, "finite fault-injection producer"):
            probe._wait_after_expected_failure(event(False), 0.001)


if __name__ == "__main__":
    unittest.main()
