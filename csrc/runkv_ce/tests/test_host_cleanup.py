# SPDX-License-Identifier: Apache-2.0
"""Exercise the native cleanup protocol with fake driver operations, no GPU."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path


class HostCleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="runkv-ce-cleanup-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.executable = Path(cls.temporary.name) / "test_host_cleanup"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX", "c++")),
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(cls.executable),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def run_case(self, name):
        result = subprocess.run(
            [str(self.executable), name], capture_output=True, text=True, timeout=5
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_success_and_idempotence(self):
        self.run_case("success")

    def test_push_failure_retains_pages(self):
        self.run_case("push")

    def test_drain_failure_retains_registration(self):
        self.run_case("drain")

    def test_unregister_failure_retains_registration(self):
        self.run_case("unregister")

    def test_pop_failure_is_not_retried(self):
        self.run_case("pop")

    def test_context_release_failure_retains_pages(self):
        self.run_case("release_context")

    def test_live_queue_blocks_close_until_released(self):
        self.run_case("shared")

    def test_partial_initialization_cleanup(self):
        self.run_case("partial")


if __name__ == "__main__":
    unittest.main()
