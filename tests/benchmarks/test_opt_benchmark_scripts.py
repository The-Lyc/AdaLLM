# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of OPT benchmark JSON -> CLI -> observation environment."""

import json
import sys
from pathlib import Path

import pytest

from scripts import run_benchmark_batch as batch
from scripts import run_benchmark_pipeline as pipeline


@pytest.mark.parametrize(
    "runkv_mode,tightllm_mode",
    [
        (None, None),
        ("ce_pipeline", "segment"),
        ("segment", "ce_pipeline"),
        ("ce_pipeline", "ce_pipeline"),
        ("gather", "uva"),
    ],
)
def test_batch_h2d_modes_reach_each_runner_environment(
    runkv_mode: str | None,
    tightllm_mode: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = tmp_path / "profile.json"
    profile.write_text("{}")
    defaults = {
        "model": "/models/opt-1.3b",
        "cpu_memory_gb": 1,
        "cpu_memory_fraction": 0.8,
        "gpu_memory_utilization": 0.7,
        "gpu_memory_fraction": 0.6,
        "tightllm_profile": str(profile),
    }
    if runkv_mode is not None:
        defaults["runkv_h2d_copy_mode"] = runkv_mode
    if tightllm_mode is not None:
        defaults["tightllm_h2d_copy_mode"] = tightllm_mode
    config = {
        "defaults": defaults,
        "tests": [{"batch_size": 4, "prompt_length": 128, "decode_length": 32}],
    }
    config_path = tmp_path / "batch.json"
    config_path.write_text(json.dumps(config))
    _, settings = batch._load_settings(config_path)
    command = batch._command(
        settings[0], "h2d-modes", ["--skip-sqlite", "--skip-analysis"]
    )
    monkeypatch.setattr(sys, "argv", command[1:])
    monkeypatch.setattr(pipeline, "MANIFEST_DIR", tmp_path / "manifests")
    monkeypatch.setattr(pipeline, "SQLITE_OUTPUT_DIR", tmp_path / "sqlite")
    monkeypatch.setattr(pipeline, "_check_nsys_available", lambda: True)
    launched = []

    def run_step(name, runner_command, env, manifest, **kwargs):
        launched.append((Path(runner_command[-1]).name, dict(env)))
        return 0

    monkeypatch.setattr(pipeline, "_run_test_step", run_step)
    pipeline.main()

    assert [name for name, _ in launched] == [
        "run_opt_feedback_observation.py",
        "run_tightllm_observation.py",
    ]
    assert [env["H2D_COPY_MODE"] for _, env in launched] == [
        runkv_mode or "segment",
        tightllm_mode or "segment",
    ]
    assert [env["NUM_PROMPTS"] for _, env in launched] == ["4", "4"]
    assert [env["PROMPT_WORDS"] for _, env in launched] == ["128", "128"]
    assert [env["MAX_TOKENS"] for _, env in launched] == ["32", "32"]
    assert launched[0][1]["REPLAY_ALLOCATION_POLICY"] == "spread"
    assert launched[1][1]["TIGHTLLM_REPLAY_ALLOCATION_POLICY"] == "concentrate"
