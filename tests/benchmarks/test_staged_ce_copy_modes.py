# SPDX-License-Identifier: Apache-2.0
"""Exercise staged benchmark copy modes without starting a GPU workload."""

import json
import sys
from pathlib import Path

import pytest

from scripts import run_staged_resource_benchmark as pipeline
from scripts import run_staged_resource_benchmark_batch as batch


def _write_config(tmp_path: Path, pressure_kind: str = "io") -> Path:
    profile = tmp_path / "profile.json"
    profile.write_text("{}")
    config = {
        "defaults": {
            "model": "/models/opt-6.7b",
            "cpu_memory_gb": 32,
            "cpu_memory_fraction": 0.8,
            "gpu_memory_utilization": 0.7,
            "gpu_memory_fraction": 0.9,
            "tightllm_profile": str(profile),
            "resource_pressure_kind": pressure_kind,
            "resource_pressure_pattern": "0:100,16:50,48:100",
            "resource_pressure_mode": "process",
            "skip_analysis": True,
            "enable_nsys": False,
            "enable_prehook_timing": False,
            "output_root": str(tmp_path / "output"),
        },
        "tests": [
            {
                "name": "test",
                "batch_size": 4,
                "prompt_length": 128,
                "decode_length": 32,
            }
        ],
    }
    config_path = tmp_path / "batch.json"
    config_path.write_text(json.dumps(config))
    return config_path


@pytest.mark.parametrize("pressure_kind", ["io", "sm"])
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
def test_json_copy_modes_reach_independent_runner_environments(
    pressure_kind: str,
    runkv_mode: str | None,
    tightllm_mode: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = _write_config(tmp_path, pressure_kind)
    config = json.loads(config_path.read_text())
    if runkv_mode is not None:
        config["defaults"]["runkv_h2d_copy_mode"] = runkv_mode
    if tightllm_mode is not None:
        config["tests"][0]["tightllm_h2d_copy_mode"] = tightllm_mode
    config_path.write_text(json.dumps(config))
    _, settings = batch._load_settings(config_path)
    tag = batch._run_tag(settings[0], 1, "stamp")
    legacy_tag = f"stamp_j001_test_opt-6p7b_{pressure_kind}-process_bs4_p128_d32"
    expected_tag = legacy_tag
    for label, mode in (("rkcopy", runkv_mode), ("tlcopy", tightllm_mode)):
        if mode not in (None, "segment"):
            expected_tag += f"_{label}-{mode}"
    assert tag == expected_tag
    command = batch._command(settings[0], tag)
    monkeypatch.setattr(sys, "argv", command[1:])
    monkeypatch.setattr(pipeline, "MANIFEST_ROOT", tmp_path / "manifests")
    launched = []

    def run_step(name, runner_command, env, **kwargs):
        launched.append((runner_command, dict(env)))
        return 0

    monkeypatch.setattr(pipeline, "_run_step", run_step)
    pipeline.main()

    assert len(launched) == 2
    assert [Path(command[1]).name for command, _ in launched] == [
        "run_opt_feedback_observation.py",
        "run_tightllm_observation.py",
    ]
    assert [env["H2D_COPY_MODE"] for _, env in launched] == [
        runkv_mode or "segment",
        tightllm_mode or "segment",
    ]
    for runner_command, env in launched:
        kind_idx = runner_command.index("--resource-pressure-kind")
        assert runner_command[kind_idx + 1] == pressure_kind
        assert env["NUM_PROMPTS"] == "4"
        assert env["PROMPT_WORDS"] == "128"
        assert env["MAX_TOKENS"] == "32"
        assert env["RUN_TAG"].endswith(tag)
        assert tag in Path(env["OUTPUT_DIR"]).parts
        assert env["RUN_TAG"].count("rkcopy-ce_pipeline") <= 1
        assert env["RUN_TAG"].count("tlcopy-ce_pipeline") <= 1
    assert launched[0][1]["REPLAY_ALLOCATION_POLICY"] == "spread"
    assert launched[1][1]["TIGHTLLM_REPLAY_ALLOCATION_POLICY"] == "concentrate"
    manifests = list((tmp_path / "manifests").glob("*.json"))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_text())["run_tag"] == tag


def test_direct_pipeline_tags_keep_segment_paths_and_separate_ce_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = _write_config(tmp_path)
    _, settings = batch._load_settings(config_path)
    base_command = batch._command(settings[0], "shared-tag")
    monkeypatch.setattr(pipeline, "MANIFEST_ROOT", tmp_path / "manifests")
    output_dirs = []

    def run_step(name, command, env, **kwargs):
        output_dirs.append(Path(env["OUTPUT_DIR"]))
        return 0

    monkeypatch.setattr(pipeline, "_run_step", run_step)
    monkeypatch.setattr(sys, "argv", base_command[1:])
    pipeline.main()
    monkeypatch.setattr(
        sys,
        "argv",
        base_command[1:]
        + ["--runkv-h2d-copy-mode", "ce_pipeline", "--tightllm-h2d-copy-mode", "uva"],
    )
    pipeline.main()

    assert len(set(output_dirs)) == 4
    assert all("shared-tag" in path.parts for path in output_dirs[:2])
    assert all(
        "shared-tag_rkcopy-ce_pipeline_tlcopy-uva" in path.parts
        for path in output_dirs[2:]
    )
    assert len(list((tmp_path / "manifests").glob("*.json"))) == 2


@pytest.mark.parametrize("field", ["runkv_h2d_copy_mode", "tightllm_h2d_copy_mode"])
def test_invalid_copy_modes_are_rejected_before_launch(
    field: str, tmp_path: Path
) -> None:
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["defaults"][field] = "invalid-copy-backend"
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=field):
        batch._load_settings(config_path)
    with pytest.raises(SystemExit):
        pipeline.build_parser().parse_args(
            ["--" + field.replace("_", "-"), "invalid-copy-backend"]
        )
