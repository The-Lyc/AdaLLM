# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tools import analyze_staged_resource_comparison as staged


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.mark.parametrize("clock,kind", [("step", "io"), ("time", "sm")])
def test_current_controller_stages_use_effective_config_and_wall_times(
    tmp_path: Path, clock: str, kind: str
) -> None:
    targets = [24, 12, 24] if kind == "io" else [0, 50, 0]
    boundaries = [0, 2, 4] if clock == "step" else [0, 1, 2]
    pattern = ",".join(
        f"{start}:{target}" for start, target in zip(boundaries, targets)
    )
    manifest = {
        "resource_pressure_kind": "none",
        "resource_pressure_clock": "step",
        "resource_pressure_pattern": "0:0",
        "resource_pressure_mode": "thread",
        "passthrough_args": [
            "--resource-pressure-kind",
            "none",
            f"--resource-pressure-kind={kind}",
            "--resource-pressure-clock",
            clock,
            "--resource-pressure-pattern",
            pattern,
            "--resource-pressure-mode=process",
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    _write_jsonl(
        tmp_path / "resource_steps.jsonl",
        [
            {
                "resource_pressure_step": step,
                "step_start_s": step / 2,
                "step_end_s": step / 2 + 0.1,
                "target": targets[step // 2],
                "kind": kind,
                "mode": "process",
                "process_workers": [0, 1, 0][step // 2],
            }
            for step in range(6)
        ],
    )
    # The nested file has only even steps. Flat rows fill the missing steps,
    # with repeated per-layer scheduling metadata counted only once.
    _write_jsonl(
        tmp_path / "component.jsonl",
        [
            {"step": step, "total_scheduled_tokens": 4, "layers": []}
            for step in (0, 2, 4)
        ],
    )
    _write_jsonl(
        tmp_path / "component.flat.jsonl",
        [
            {"step": step, "layer_idx": layer, "total_scheduled_tokens": 4}
            for step in (1, 3, 5)
            for layer in (0, 1)
        ],
    )

    (run,) = staged._discover_run_inputs("runkv-feedback", [str(tmp_path)])
    rows, summary = staged.analyze_run(run, skip_warmup_steps=1)

    assert [row["stage"] for row in rows] == ["S1", "S2", "S3"]
    assert [row["step_count"] for row in rows] == [1, 2, 2]
    assert [row["target"] for row in rows] == targets
    assert [row["total_scheduled_tokens"] for row in rows] == [4, 8, 8]
    assert [row["total_wall_s"] for row in rows] == pytest.approx([0.1, 0.2, 0.2])
    assert [row["scheduled_tokens_per_s"] for row in rows] == pytest.approx([40] * 3)
    assert [row["step_wall_p95_ms"] for row in rows] == pytest.approx([100] * 3)
    assert {row["target_unit"] for row in rows} == {"GB/s" if kind == "io" else "%"}
    assert summary["effective_resource_config"] == {
        "kind": kind,
        "clock": clock,
        "pattern": pattern,
        "mode": "process",
    }
    # The wrapper's raw manifest remains untouched.
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest


def test_explicit_legacy_stage_fields_remain_authoritative() -> None:
    records = [
        {
            "resource_pressure_step": 12,
            "resource_stage": "S7",
            "step_wall_s": 0.25,
            "step_start_s": 1,
            "step_end_s": 2,
            "resource_target": 9,
            "target": 3,
            "resource_target_unit": "legacy-unit",
        }
    ]
    normalized = staged._normalize_resource_steps(
        records, {"pattern": "0:100", "clock": "step", "kind": "sm"}
    )
    assert normalized == records


def test_manual_controller_logs_preserve_repeated_target_stages() -> None:
    records = [
        {"resource_pressure_step": step, "target": target, "kind": "io"}
        for step, target in enumerate((24, 24, 12, 24))
    ]
    normalized = staged._normalize_resource_steps(records, {})
    assert [row["resource_stage"] for row in normalized] == ["S1", "S1", "S2", "S3"]


@pytest.mark.parametrize("total_tokens", [None, 1000])
def test_decode_numerator_uses_only_timed_decode_steps(
    tmp_path: Path, total_tokens: int | None
) -> None:
    nested = tmp_path / "component.jsonl"
    flat = tmp_path / "component.flat.jsonl"
    database = tmp_path / "timing.sqlite"
    records = [
        {"step": 0, "phase": "prefill", "total_scheduled_tokens": 100},
        {"step": 1, "phase": "decode", "total_scheduled_tokens": 4},
        # Explicit mixed phase wins even if num_reqs == scheduled tokens.
        {"step": 2, "phase": "mixed", "total_scheduled_tokens": 4, "num_reqs": 4},
        {"step": 3, "phase": "decode-only", "total_scheduled_tokens": 3},
        {"step": 4, "phase": "decode", "total_scheduled_tokens": 2},
    ]
    _write_jsonl(nested, [dict(record, layers=[]) for record in records[::2]])
    _write_jsonl(
        flat,
        [dict(record, layer_idx=layer) for record in records[1::2] for layer in (0, 1)],
    )
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE NVTX_EVENTS (text TEXT, start INTEGER, end INTEGER)")
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?)",
            [
                (f"step_{step}", int(start * 1e9), int(end * 1e9))
                for step, start, end in [
                    (0, 0, 1),
                    (1, 1, 2),
                    (2, 2, 12),
                    (3, 12, 14),
                    (3, 12, 12.5),
                    (4, 14, 14),
                ]
            ],
        )
    run = staged.RunInputs("runkv", tmp_path, [], [nested], [flat], [], [database])

    result = staged._decode_throughput_for_run(run, total_tokens=total_tokens)

    assert result["total_tokens"] == total_tokens
    assert result["decode_only_step_ranges"] == "1,3"
    assert result["decode_only_step_count"] == 2
    assert result["unmatched_decode_steps"] == [4]
    assert result["decode_only_step_time_s"] == 3
    assert result["decode_only_scheduled_tokens"] == 7
    assert result["decode_throughput_tokens_per_s"] == pytest.approx(7 / 3)


@pytest.mark.parametrize("tokens", [None, "invalid", float("nan"), -1, 0, 1.5])
def test_decode_phase_without_valid_scheduling_count_is_not_a_zero_rate(
    tokens: object,
) -> None:
    assert not staged._is_decode_only_step(
        {
            "phase": "decode",
            "total_scheduled_tokens": tokens,
        }
    )


def test_forward_fallback_does_not_renumber_after_invalid_timing(
    tmp_path: Path,
) -> None:
    database = tmp_path / "timing.sqlite"
    flat = tmp_path / "component.flat.jsonl"
    _write_jsonl(
        flat,
        [
            {"step": 0, "phase": "prefill", "total_scheduled_tokens": 100},
            {"step": 1, "phase": "decode", "total_scheduled_tokens": 4},
        ],
    )
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE NVTX_EVENTS (text TEXT, start INTEGER, end INTEGER)")
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, ?)",
            [
                ("gpu_model_runner: forward", 0, 0),
                ("gpu_model_runner: forward", 1_000_000_000, 3_000_000_000),
            ],
        )
    run = staged.RunInputs("runkv", tmp_path, [], [], [flat], [], [database])

    result = staged._decode_throughput_for_run(run, total_tokens=None)

    assert result["step_marker"] == "gpu_model_runner: forward"
    assert result["decode_only_step_ranges"] == "1"
    assert result["decode_only_scheduled_tokens"] == 4
    assert result["decode_only_step_time_s"] == 2
    assert result["decode_throughput_tokens_per_s"] == 2
