# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-level deadline supervision for an experimental raw CE worker.

The monitor imports no CUDA code and does not depend on the worker's Python GIL.
Its pipe is private to its parent. EOF means the parent exited or explicitly
stopped supervision after draining all work.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class CeWorkerWatchdog:
    def __init__(self, grace_s: float = 5.0) -> None:
        if not math.isfinite(grace_s) or grace_s <= 0:
            raise ValueError("Watchdog grace must be finite and positive")
        read_fd, self._write_fd = os.pipe()
        os.set_inheritable(self._write_fd, False)
        try:
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--parent",
                    str(os.getpid()),
                    "--pipe",
                    str(read_fd),
                    "--grace",
                    str(grace_s),
                ],
                pass_fds=(read_fd,),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
        except BaseException:
            os.close(self._write_fd)
            self._write_fd = -1
            raise
        finally:
            os.close(read_fd)
        os.set_blocking(self._write_fd, False)

    def check(self) -> None:
        if self._write_fd < 0 or self._process.poll() is not None:
            raise RuntimeError("CE worker watchdog is not running")

    def update(self, deadline: float | None, detail: str = "") -> None:
        self.check()
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("Watchdog deadline must be finite")
        # One write below PIPE_BUF is atomic. Do not let an unresponsive monitor
        # turn deadline publication itself into an unbounded host wait.
        payload = (
            json.dumps({"deadline": deadline, "detail": detail[:200]}).encode() + b"\n"
        )
        if not select.select([], [self._write_fd], [], 0.5)[1]:
            raise RuntimeError("CE watchdog control pipe stopped making progress")
        if os.write(self._write_fd, payload) != len(payload):
            raise RuntimeError("CE watchdog control message was truncated")

    def close(self) -> None:
        if self._write_fd < 0:
            return
        os.close(self._write_fd)
        self._write_fd = -1
        try:
            self._process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=2)


def monitor(parent: int, pipe_fd: int, grace_s: float) -> int:
    deadline: float | None = None
    detail = ""
    buffer = b""
    terminate_at: float | None = None
    while os.getppid() == parent:
        now = time.monotonic()
        if terminate_at is not None:
            if now >= terminate_at:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(parent, signal.SIGKILL)
                return 1
            delay = min(0.05, terminate_at - now)
        else:
            delay = 0.1 if deadline is None else max(0.0, min(0.1, deadline - now))
        readable, _, _ = select.select([pipe_fd], [], [], delay)
        if readable:
            chunk = os.read(pipe_fd, 4096)
            if not chunk:
                return 0
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                message: dict[str, Any] = json.loads(line)
                deadline = message["deadline"]
                detail = message["detail"]
            # Consume all queued updates before judging the latest deadline.
            if select.select([pipe_fd], [], [], 0)[0]:
                continue
        if (
            terminate_at is None
            and deadline is not None
            and time.monotonic() >= deadline
        ):
            print(
                f"runkv_ce watchdog: worker {parent} deadline exceeded: {detail}",
                file=sys.stderr,
                flush=True,
            )
            if os.getppid() != parent:
                return 0
            try:
                os.kill(parent, signal.SIGTERM)
            except ProcessLookupError:
                return 0
            terminate_at = time.monotonic() + grace_s
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--pipe", type=int, required=True)
    parser.add_argument("--grace", type=float, required=True)
    arguments = parser.parse_args()
    raise SystemExit(monitor(arguments.parent, arguments.pipe, arguments.grace))
