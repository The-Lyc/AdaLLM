# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise worker termination in disposable processes, without CUDA."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

WATCHDOG = Path(__file__).resolve().parents[3] / "vllm/v1/worker/runkv_ce_watchdog.py"
BOOTSTRAP = f"""
import ctypes
import importlib.util
import signal
import time
spec = importlib.util.spec_from_file_location('watchdog', {str(WATCHDOG)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
watchdog = module.CeWorkerWatchdog(grace_s=0.15)
"""


def worker(code):
    return subprocess.run(
        [sys.executable, "-c", BOOTSTRAP + code],
        capture_output=True,
        text=True,
        timeout=5,
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX worker supervision")
@pytest.mark.parametrize("ignore_term", [False, True])
def test_deadline_terminates_worker_even_while_native_call_holds_gil(ignore_term):
    result = worker(f"""
if {ignore_term!r}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
watchdog.update(time.monotonic() + 0.2, 'generation=7 slot=2')
ctypes.PyDLL(None).sleep(10)
raise AssertionError('deadline did not terminate worker')
""")
    expected = signal.SIGKILL if ignore_term else signal.SIGTERM
    assert result.returncode == -expected
    assert "generation=7 slot=2" in result.stderr


def test_retired_work_disarms_deadline_and_close_is_idempotent():
    result = worker("""
watchdog.update(time.monotonic() + 0.1, 'completed')
watchdog.update(None, 'idle')
time.sleep(0.25)
watchdog.check()
watchdog.close()
watchdog.close()
assert watchdog._process.returncode == 0
""")
    assert result.returncode == 0, result.stderr
    assert "deadline exceeded" not in result.stderr


def test_monitor_failure_is_reported_to_worker():
    result = worker("""
watchdog._process.kill()
watchdog._process.wait()
try:
    watchdog.update(None)
except RuntimeError as error:
    assert 'not running' in str(error)
else:
    raise AssertionError('dead supervisor was accepted')
finally:
    watchdog.close()
""")
    assert result.returncode == 0, result.stderr
