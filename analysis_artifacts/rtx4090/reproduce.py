#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the RTX 4090 data and regenerate the published tables without a GPU."""

import argparse
import csv
import hashlib
import io
import json
import statistics
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def verify_inputs():
    expected = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    actual = {
        p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in RAW.rglob("*")
        if p.is_file()
    }
    errors = [
        k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)
    ]
    if errors:
        raise ValueError(f"Missing, unexpected or modified inputs: {sorted(errors)}")
    print(f"Verified {len(actual)} raw files.")


def ce_results():
    for size in (4, 16, 32):
        directory = RAW / "ce" / ("supplement-32k" if size == 32 else "matrix")
        manifest = json.loads((directory / "manifest.json").read_text())
        data = (directory / "samples.csv").read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["samples_sha256"]:
            raise ValueError(f"Capture checksum mismatch in {directory}")
        groups = defaultdict(list)
        for row in csv.DictReader(io.StringIO(data.decode())):
            if int(row["bad"]):
                raise ValueError(f"Copy validation failed in {directory}")
            if int(row["count"]) == 1024 and int(row["segment_bytes"]) == 1024 * size:
                groups[row["mode"]].append(row)
        for mode in ("persegment_pipe", "batch_pipe", "batch_nonpipe"):
            rows = groups[mode]
            if len(rows) != manifest["measured_rounds"]:
                raise ValueError(f"Incomplete trial set for {size} KiB {mode}")
            result = {
                "size_kib": size,
                "copies": 1024,
                "mode": mode,
                "trials": len(rows),
            }
            for key in ("build_us", "publish_us", "gpu_us", "doorbells"):
                result[key] = statistics.median(float(r[key]) for r in rows)
            yield result


def json_rows(archive, member):
    with archive.open(member) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def csv_rows(archive, member):
    with archive.open(member) as stream:
        yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"))


def decode_steps(rows):
    # These captures schedule one token per active request during pure decode.
    return {
        r["step"]: r["total_scheduled_tokens"]
        for r in rows
        if r["total_scheduled_tokens"] == r["num_reqs"] > 0
    }


def planning(rows, steps):
    gains = {}
    last_layer = max(r["layer_idx"] for r in rows)
    for r in rows:
        u = r["controller_update"]
        if r["step"] in steps and u and u["gain_used"] is not None:
            gains[r["step"], r["layer_idx"]] = u["gain_used"]
    pairs = close = 0
    for (step, layer), current in gains.items():
        prior = gains.get((step, layer - 1))
        # Both snapshots must exist, with a successor layer left to plan.
        if prior is None or layer == last_layer:
            continue
        pairs += 1
        close += 2 * abs(current - prior) <= 0.1 * (abs(current) + abs(prior))
    return {"pairs": pairs, "within_10pct": close, "share_pct": 100 * close / pairs}


def throughput(archive, steps):
    durations = {}
    for event in csv_rows(archive, "nvtx.csv"):
        if event["event"].startswith("step_"):
            step = int(event["event"].removeprefix("step_"))
            elapsed = int(event["end_ns"]) - int(event["start_ns"])
            durations[step] = max(elapsed, durations.get(step, 0))
    if steps.keys() - durations.keys():
        raise ValueError(f"Unmatched NVTX step in {archive.filename}")
    seconds = sum(durations[step] for step in steps) / 1e9
    tokens = sum(steps.values())
    return {
        "decode_steps": len(steps),
        "scheduled_tokens": tokens,
        "seconds": seconds,
        "tokens_per_s": tokens / seconds,
    }


def feedback(rows):
    """Summarize each engine step, including prefill and the draining batch."""
    by_step = defaultdict(list)
    for r in rows:
        if r["imbalance_ms"] is not None:
            by_step[r["step"], r["resource_pressure_process_workers"]].append(
                r["imbalance_ms"]
            )
    for (step, workers), values in sorted(by_step.items()):
        yield {
            "step": step,
            "workers": workers,
            "layers": len(values),
            "mean_signed_ms": statistics.fmean(values),
        }


def bubble(archive, events):
    # Match compute-stream kernels by the CPU launch time inside each NVTX
    # layer interval. The kernel execution timestamps are on the GPU clock.
    launches = []
    kernels = []
    for r in csv_rows(archive, "kernels.csv"):
        launches.append(int(r["launch_ns"]))
        kernels.append((int(r["start_ns"]), int(r["end_ns"])))
    gaps = []
    for e in events:
        if not e["event"].startswith("runkv:layer_compute:L"):
            continue
        lo = bisect_left(launches, int(e["start_ns"]))
        hi = bisect_right(launches, int(e["end_ns"]))
        group = kernels[lo:hi]
        if not group:
            gaps.append(0)
            continue
        span = max(end for _, end in group) - min(start for start, _ in group)
        gaps.append(span - sum(end - start for start, end in group))
    return statistics.fmean(gaps) / 1e6


def ablation(archive, config):
    if "kernels.csv" in archive.namelist():
        events = list(csv_rows(archive, "nvtx.csv"))
        elapsed = (
            sum(
                int(e["end_ns"]) - int(e["start_ns"])
                for e in events
                if e["event"] == "inference_loop"
            )
            / 1e9
        )
        gap = bubble(archive, events)
        source = "inference_loop"
    else:
        ticks = json_rows(archive, "step_metrics.jsonl")
        elapsed = max(t["step_end_monotonic_s"] for t in ticks) - min(
            t["step_start_monotonic_s"] for t in ticks
        )
        gap = None
        source = "step_metrics_span"
    tokens = int(config["num_prompts"]) * int(config["max_tokens"])
    return {
        "mode": config["h2d_copy_mode"],
        "output_tokens": tokens,
        "seconds": elapsed,
        "tokens_per_s": tokens / elapsed,
        "timing": source,
        "measured_bubble_ms_per_layer": gap,
    }


def analyze():
    tables = defaultdict(list)
    tables["ce"] = list(ce_results())
    for path in sorted(RAW.rglob("*.zip")):
        parts = path.relative_to(RAW).with_suffix("").parts
        group = parts[0]
        env, context, variant = parts[-3:]
        with ZipFile(path) as archive:
            config = json.loads(archive.read("manifest.json"))
            rows = json_rows(archive, "layers.jsonl")
            steps = decode_steps(rows)
            model = config["model"].removesuffix("-8k")
            run = dict(model=model, regime=env, context=context, variant=variant)
            if len(rows) != len({(r["step"], r["layer_idx"]) for r in rows}):
                raise ValueError(f"Duplicate step/layer pair in {path}")
            tables["runs"].append(
                {
                    **run,
                    "file": path.relative_to(HERE).as_posix(),
                    "run_tag": config["run_tag"],
                    "prompts": config["num_prompts"],
                    "prompt_words": config["prompt_words"],
                    "max_tokens": config["max_tokens"],
                    "copy_mode": config["h2d_copy_mode"],
                    "layers_logged": len(rows),
                }
            )
            if variant in ("full", "no_async_plan"):
                tables["planning"].append({**run, **planning(rows, steps)})
            if group == "ablation":
                tables["ablation"].append({**run, **ablation(archive, config)})
            if group != "throughput":
                continue
            if model == "opt-2.7b":
                tables["throughput"].append({**run, **throughput(archive, steps)})
                if context == "1k" and env in ("io", "sm"):
                    tables["feedback"].extend({**run, **r} for r in feedback(rows))
                if env in ("stable", "io"):
                    values = [
                        abs(r["imbalance_ms"])
                        for r in rows
                        if r["step"] >= 1 and r["imbalance_ms"] is not None
                    ]
                    tables["imbalance"].append(
                        {
                            **run,
                            "observations": len(values),
                            "mean_abs_ms": statistics.fmean(values),
                        }
                    )
            if context == "1k" and variant == "tightllm" and env in ("io", "sm"):
                for workers in (1, 2):
                    values = [
                        r["imbalance_ms"]
                        for r in rows
                        if r["resource_pressure_process_workers"] == workers
                        and r["imbalance_ms"] is not None
                    ]
                    tables["contention"].append(
                        {
                            **run,
                            "workers": workers,
                            "observations": len(values),
                            "mean_signed_ms": statistics.fmean(values),
                        }
                    )
    return tables


def render(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()}
        )
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Write a separate copy of each result CSV."
    )
    args = parser.parse_args()
    verify_inputs()
    tables = analyze()
    if args.output_dir:
        args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, rows in sorted(tables.items()):
        result = render(rows)
        filename = name + ".csv"
        if args.output_dir:
            (args.output_dir / filename).write_text(result, encoding="utf-8")
        elif result != (HERE / "results" / filename).read_text(encoding="utf-8"):
            raise ValueError(f"Results differ from {filename}")
        print(f"{filename}: {len(rows)} rows")
    if not args.output_dir:
        print("All result tables match.")


if __name__ == "__main__":
    main()
