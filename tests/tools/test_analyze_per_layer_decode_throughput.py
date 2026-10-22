# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for matching decode token counts to measured step times."""

import pytest

from tools.analyze_per_layer_timing import (
    analyze_decode_throughput,
    extract_decode_only_step_stats,
)


class CaptureReport:
    def __init__(self):
        self.lines = []
        self.tables = []

    def h1(self, text):
        self.lines.append(text)

    def row(self, text):
        self.lines.append(text)

    def table(self, headers, rows, **kwargs):
        self.tables.append([dict(zip(headers, row, strict=True)) for row in rows])


def event(step, start_s, duration_s):
    return {
        "text": f"step_{step}",
        "start_ns": int(start_s * 1e9),
        "end_ns": int((start_s + duration_s) * 1e9),
    }


def scheduled_step(step, tokens, phase="decode"):
    return {
        "step": step,
        "phase": phase,
        "num_reqs": tokens,
        "total_scheduled_tokens": tokens,
    }


def report(nvtx, flat, *, num_prompts=None, max_tokens=None, decode_tokens=None):
    result = CaptureReport()
    analyze_decode_throughput(
        result,
        nvtx,
        [],
        flat,
        [],
        num_prompts,
        max_tokens,
        decode_tokens,
        fixed_output_length=True,
    )
    return result


@pytest.fixture
def trace():
    # Mixed work, gaps and a decode step without timing must all stay out of
    # the measured decode window. Per-layer repetitions count only once.
    nvtx = [event(0, 0, 10), event(1, 10, 1), event(2, 20, 2)]
    summaries = [
        scheduled_step(0, 3, "mixed"),
        scheduled_step(1, 3, "decode"),
        scheduled_step(2, 4, "decode-only"),
        scheduled_step(3, 100),
    ]
    flat = [dict(row, layer_idx=layer) for row in summaries for layer in (0, 1)]
    return nvtx, flat


@pytest.mark.parametrize(
    "budget",
    [
        {"num_prompts": 10, "max_tokens": 100},
        {"decode_tokens": 1000},
        {},
    ],
    ids=["configured-budget", "explicit-total", "no-cli-count"],
)
def test_report_uses_matched_tokens_in_both_tables(trace, budget):
    result = report(*trace, **budget)
    main = result.tables[0][0]
    window = result.tables[1][0]
    assert main["system"] == window["system"] == "RunKV"
    assert main["steps"] == 2
    assert main["ranges"] == "1-2"
    assert main["decode_s"] == "3.000000"
    assert main["decode_tokens"] == window["win_tokens"] == 7
    assert main["decode_tok/s"] == window["win_tok/s"] == "2.333"
    assert result.tables[0][1]["decode_tok/s"] == "N/A"
    assert result.tables[1][1]["win_tok/s"] == "N/A"
    if budget:
        assert any("1000" in line for line in result.lines)


def test_missing_nvtx_step_excluded_from_all_window_statistics(trace):
    stats = extract_decode_only_step_stats(*trace)
    assert stats is not None
    assert stats["step_count"] == 2
    assert stats["step_ranges"] == "1-2"
    assert stats["duration_s"] == 3.0
    assert stats["scheduled_tokens"] == 7
    assert stats["steady_num_reqs"] == 4
    assert stats["steady_step_ranges"] == "2"
    assert stats["steady_duration_s"] == 2.0
    assert stats["steady_tokens"] == 4


@pytest.mark.parametrize("phase", ["mixed", "prefill", "prefill_decode"])
def test_explicit_nondecode_phase_overrides_one_token_per_request(phase):
    record = scheduled_step(0, 3, phase)
    assert extract_decode_only_step_stats([event(0, 0, 1)], [record]) is None


@pytest.mark.parametrize("phase", ["decode", "decode-only"])
def test_explicit_decode_phase_accepts_scheduling_count(phase):
    record = scheduled_step(0, 3, phase)
    record["num_reqs"] = 1  # The explicit phase takes precedence over heuristics.
    stats = extract_decode_only_step_stats([event(0, 0, 1)], [record])
    assert stats is not None
    assert stats["scheduled_tokens"] == 3
    assert stats["duration_s"] == 1.0


_MISSING = object()
_INVALID_COUNTS = [
    _MISSING,
    None,
    "not-a-number",
    float("nan"),
    -1,
    0,
    1.5,
    float("inf"),
]
_INVALID_IDS = ["missing", "null", "text", "nan", "negative", "zero", "fraction", "inf"]


def invalid_record(step, count):
    record = {"step": step, "phase": "decode", "num_reqs": 1}
    if count is not _MISSING:
        record["total_scheduled_tokens"] = count
    return record


@pytest.mark.parametrize("count", _INVALID_COUNTS, ids=_INVALID_IDS)
def test_invalid_count_excluded_from_tokens_and_duration(count):
    nvtx = [event(0, 0, 30), event(1, 30, 2)]
    flat = [invalid_record(0, count), scheduled_step(1, 4)]
    stats = extract_decode_only_step_stats(nvtx, flat)
    assert stats is not None
    assert stats["step_count"] == 1
    assert stats["step_ranges"] == "1"
    assert stats["scheduled_tokens"] == 4
    assert stats["duration_s"] == 2.0
    result = report(nvtx, flat, decode_tokens=1000)
    assert result.tables[0][0]["decode_tok/s"] == "2.000"
    assert result.tables[1][0]["win_tok/s"] == "2.000"


def test_only_invalid_counts_report_unavailable_instead_of_zero_throughput():
    flat = [invalid_record(step, count) for step, count in enumerate(_INVALID_COUNTS)]
    nvtx = [event(step, step, 1) for step in range(len(flat))]
    assert extract_decode_only_step_stats(nvtx, flat) is None
    result = report(nvtx, flat, decode_tokens=1000)
    assert result.tables[0][0]["decode_tokens"] == "N/A"
    assert result.tables[0][0]["decode_tok/s"] == "N/A"
    assert result.tables[1][0]["win_tokens"] == "N/A"
    assert result.tables[1][0]["win_tok/s"] == "N/A"
