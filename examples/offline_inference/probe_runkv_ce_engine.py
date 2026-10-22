#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Supervised real-model CE regression; compare fixed-plan reports across modes.

Each invocation runs an isolated single-worker engine. For a fixed planner,
compare ``tokens`` and ``kv_hashes`` between segment and ce_pipeline reports.
Feedback plans depend on observed timing; their token results can be compared
but their intermediate caches need not have identical replay coverage.

For disposable-worker fault tests, add --fault gate|done and
--fault-target feedback|step_end. Use planner feedback for the feedback target
and planner none for step_end. Evidence-backed watchdog termination produces
status expected_failure, never an ordinary passed inference result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import probe_runkv_ce_interop as supervisor


def rebuild_with_pending_d2h(runner, torch, report):
    """Use the real mapper and runner rebuild with an old-cache D2H pending."""
    torch.cuda._sleep(1)  # Warm its CUDA module before observing pending work.
    mapper = runner.paged_block_mappers[0]
    layer = next(iter(mapper.cpu_caches_per_layer))
    mapper._assign_slots([0])
    mapper.load_layer_async(layer, 0)
    runner._ce_backend.wait_event(mapper.peek_load_ready_event(0))
    mapper.sync_load_layer(0)
    # The D2H kernel was already exercised by real inference. No global
    # synchronization after this point.
    torch.cuda._sleep(800_000_000)
    mapper.gpu_buffers[0][:, 0].fill_(73)
    mapper.flush_layer_async(layer, 0, {0})
    release = mapper.buffer_release_events[0]
    cpu_block = mapper.cpu_caches_per_layer[layer][:, 0]
    assert not release.query(), "D2H completed before rebuild was invoked"
    report["rebuild"]["d2h_pending_before_rebuild"] = True
    # Do not keep a mapper/staging reference past the runner's release callback.
    del mapper
    start = time.monotonic()
    runner.initialize_kv_cache(runner.kv_cache_config)
    report["rebuild"]["initialize_ms"] = (time.monotonic() - start) * 1000
    assert release.query(), "rebuild returned before old-cache D2H completion"
    assert torch.eq(cpu_block, 73).all().item(), "old CPU KV released before D2H"
    report["checks"].append("actual cache rebuild drains pending dirty D2H")


def run_child(args):
    import torch

    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.llm_engine import LLMEngine
    from vllm.v1.executor import Executor

    report = {
        "status": "running",
        "stage": "engine_initialization",
        "checks": [],
        "mode": args.mode,
        "planner": args.planner,
        "async_plan_build": args.async_plan_build,
        "tokens": {},
        "kv_hashes": [],
        "model": args.model,
        "sync_buffer_reuse": os.environ.get("VLLM_RUNKV_SYNC_BUFFER_REUSE"),
    }
    report_lock = threading.RLock()

    def save():
        with report_lock:
            supervisor._write_report(args._report_file, report)

    save()
    engine = None
    fault = None
    try:
        config = dict(
            enabled=True,
            num_device_buffers=3,
            max_staging_blocks=64,
            cpu_memory_limit=128 << 20,
            h2d_copy_mode=args.mode,
            ce_tinygrad_path=str(args.tinygrad),
            ce_timeout_s=10.0,
            ce_close_timeout_s=0.5 if args.fault else 5.0,
            enable_layer_recompute=args.planner != "none",
            layer_recompute_mode="prev_layer_output_dynamic",
            layer_recompute_io_prefix_blocks=[args.prefix_blocks],
            layer_recompute_planner="static"
            if args.planner == "none"
            else args.planner,
            layer_recompute_async_plan_build=args.async_plan_build,
        )
        engine_args = EngineArgs(
            model=args.model,
            dtype="float16",
            max_model_len=256,
            max_num_batched_tokens=256,
            max_num_seqs=3,
            seed=0,
            enforce_eager=True,
            disable_cascade_attn=True,
            disable_log_stats=True,
            gpu_memory_utilization=0.5,
            kv_offload_config=config,
        )
        vllm_config = engine_args.create_engine_config(UsageContext.ENGINE_CONTEXT)
        engine = LLMEngine(
            vllm_config=vllm_config,
            executor_class=Executor.get_class(vllm_config),
            log_stats=False,
            usage_context=UsageContext.ENGINE_CONTEXT,
            multiprocess_mode=False,
        )
        runner = engine.model_executor.driver_worker.worker.model_runner
        assert runner.use_runkv
        assert all(m.h2d_copy_mode == args.mode for m in runner.paged_block_mappers)
        if args.mode == "ce_pipeline":
            assert runner._ce_backend is not None
            report["backend"] = dict(runner._ce_backend.diagnostics)
            report["native_extension"] = runner._ce_backend._native.__file__
        report["environment"] = dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),
        )
        if args.throttle_gbps is not None:
            from vllm.v1.worker.io_bandwidth_throttle import (
                IOBandwidthThrottle,
                set_throttle,
            )

            throttle = IOBandwidthThrottle()
            throttle.enable(args.throttle_gbps, runner.device)
            throttle_stats = {
                "target_gbps": args.throttle_gbps,
                "calls": 0,
                "bytes": 0,
            }
            original_throttle = throttle.throttle_after_copy

            def counted_throttle(stream, n_bytes):
                if n_bytes > 0:
                    throttle_stats["calls"] += 1
                    throttle_stats["bytes"] += n_bytes
                original_throttle(stream, n_bytes)

            throttle.throttle_after_copy = counted_throttle
            set_throttle(throttle)
            report["throttle"] = throttle_stats
        report["stage"] = "prefill_decode"
        save()
        if args.fault:
            from runkv_ce_engine_faults import EngineFault

            fault = EngineFault(args, runner, torch, report, save)

        def add(request_id, words, count):
            params = SamplingParams(
                temperature=0.0,
                max_tokens=count,
                ignore_eos=True,
                output_kind=RequestOutputKind.DELTA,
            )
            engine.add_request(
                request_id,
                "Explain how a computer works. " + words,
                params=params,
            )
            report["tokens"][request_id] = []

        add("long", "memory " * 64, 12)
        add("short", "processor " * 32, 4)

        def cache_digest():
            # Keep mapper references local to this helper. Retaining a mapper
            # in run_child across rebuild would retain its old staging views.
            digest = hashlib.sha256()
            for mapper in runner.paged_block_mappers:
                for name, tensor in sorted(mapper.cpu_caches_per_layer.items()):
                    digest.update(name.encode())
                    digest.update(tensor.view(torch.uint8).numpy().tobytes())
            return digest.hexdigest()

        for step in range(40):
            if step == 1 and fault is not None:
                fault.install()
            if step == 3:
                add("arrival", "cache " * 48, 6)
            if not engine.has_unfinished_requests():
                break
            for output in engine.step():
                if output.outputs:
                    report["tokens"][output.request_id].extend(
                        output.outputs[0].token_ids
                    )
            if step == 1 and fault is not None:
                raise AssertionError(
                    "the targeted decode fault was not reached "
                    "or did not stop inference"
                )
            # Step-end D2H has completed; compare the actual CPU backing store,
            # including holes, against the same fixed-plan segment execution.
            report["kv_hashes"].append(cache_digest())
            if args.snapshot_dir is not None and step == 0:
                args.snapshot_dir.mkdir(parents=True, exist_ok=True)
                caches = runner.paged_block_mappers[0].cpu_caches_per_layer
                names = sorted(caches)
                torch.save(
                    {name: caches[name] for name in (names[0], names[-1])},
                    args.snapshot_dir / "step0.pt",
                )
                report["cache_shapes"] = {n: list(t.shape) for n, t in caches.items()}
            report["step"] = step
            save()
        assert not engine.has_unfinished_requests(), "inference exceeded 40 steps"
        if fault is not None:
            raise AssertionError("the injected engine fault did not stop inference")
        assert {k: len(v) for k, v in report["tokens"].items()} == {
            "long": 12,
            "short": 4,
            "arrival": 6,
        }
        report["checks"].extend(
            [
                "real selected H2D backend",
                "prefill and multi-step decode",
                "concurrent requests, arrival and departure",
                "step-end CPU KV snapshots",
            ]
        )
        if args.planner == "feedback":
            stats = runner.replay_plan_provider.get_imbalance_stats()
            stats["observe_feedback_count"] = (
                runner.replay_plan_provider.observe_feedback_count
            )
            report["feedback_stats"] = stats
            assert stats.get("count", 0) > 0, "feedback observed no timing samples"
            assert stats.get("observe_feedback_count", 0) > 0, (
                "feedback was never observed"
            )
            report["checks"].append("real feedback timing observations")

        # Exercise the actual runner reinitialization path, retaining the
        # original request/hash series unchanged for mode-to-mode comparison.
        report["stage"] = "runner_cache_rebuild"
        report["rebuild"] = {"tokens": [], "kv_hashes": []}
        save()
        assert engine.reset_prefix_cache(), "prefix cache reset failed before rebuild"
        if args.mode == "ce_pipeline":
            previous_backend = runner._ce_backend
            previous_hook_count = len(runner.runkv_hooks)
            rebuild_with_pending_d2h(runner, torch, report)
            assert len(runner.runkv_hooks) == previous_hook_count > 0
            assert previous_backend._closed
            assert runner._ce_backend is not None
            assert runner._ce_backend is not previous_backend
            assert runner._ce_backend._fifo is previous_backend._fifo
            report["rebuild"]["cached_fifo_reused_after_drain"] = True
            report["rebuild"]["cache_rebuilt"] = True
        else:
            # The existing segment runner has no cache-rebuild contract. Keep
            # its normal continuation as the output reference; do not add a
            # test-only reset of its internal attention/mapper state.
            report["rebuild"]["cache_rebuilt"] = False
        report["rebuild"]["hook_count"] = len(runner.runkv_hooks)
        report["stage"] = "post_rebuild_inference"
        save()
        engine.add_request(
            "rebuild",
            "Explain how a computer works. " + "storage " * 48,
            params=SamplingParams(
                temperature=0.0,
                max_tokens=4,
                ignore_eos=True,
                output_kind=RequestOutputKind.DELTA,
            ),
        )
        for step in range(10):
            if not engine.has_unfinished_requests():
                break
            for output in engine.step():
                assert output.request_id == "rebuild"
                if output.outputs:
                    report["rebuild"]["tokens"].extend(output.outputs[0].token_ids)
            report["rebuild"]["kv_hashes"].append(cache_digest())
            report["rebuild"]["step"] = step
            save()
        assert not engine.has_unfinished_requests(), "rebuilt cache inference stalled"
        assert len(report["rebuild"]["tokens"]) == 4
        if args.planner == "feedback":
            stats = runner.replay_plan_provider.get_imbalance_stats()
            stats["observe_feedback_count"] = (
                runner.replay_plan_provider.observe_feedback_count
            )
            report["rebuild"]["feedback_stats"] = stats
            assert stats.get("count", 0) > 0
            assert stats.get("observe_feedback_count", 0) > 0
        report["checks"].append("four-token request after prefix cache reset")
        if args.throttle_gbps is not None:
            report["throttle"]["aux_streams"] = len(throttle._aux_streams)
            assert report["throttle"]["calls"] > 0 and throttle._aux_streams
            report["checks"].append("real IO throttle active during inference")
        if args.mode == "ce_pipeline":
            report["checks"].append("actual runner cache rebuild")
            report["backend"] = dict(runner._ce_backend.diagnostics)
            runner.close_runkv_ce_backend()
            assert runner._ce_backend is None
            report["checks"].append("runner explicit close")
        engine.engine_core.shutdown()
        engine = None
        report.update(status="passed", stage="complete")
        save()
        return 0
    except BaseException as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        save()
        if fault is not None and fault.injected:
            # Preserve the failed worker and its mappings until the independent
            # worker monitor terminates it. Normal CUDA cleanup is inappropriate
            # after an intentionally unfulfilled stream-memory wait.
            fault.capture()
            while True:
                time.sleep(0.05)
        return 1
    finally:
        if engine is not None:
            engine.engine_core.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tinygrad", type=Path, required=True)
    parser.add_argument("--mode", choices=["segment", "ce_pipeline"], required=True)
    parser.add_argument(
        "--planner", choices=["none", "static", "feedback"], default="none"
    )
    parser.add_argument("--prefix-blocks", type=int, default=1)
    parser.add_argument(
        "--async-plan-build", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--timeout", type=supervisor._positive_seconds, default=180)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--throttle-gbps", type=supervisor._positive_seconds)
    parser.add_argument("--fault", choices=["gate", "done"])
    parser.add_argument(
        "--fault-target", choices=["feedback", "step_end"], default="step_end"
    )
    parser.add_argument(
        "--fault-timeout", type=supervisor._positive_seconds, default=0.5
    )
    parser.add_argument(
        "--fault-delay-cycles", type=supervisor._positive_int, default=5_000_000_000
    )
    parser.add_argument("--_report-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fault:
        if args.mode != "ce_pipeline":
            parser.error("--fault requires --mode ce_pipeline")
        expected_planner = "feedback" if args.fault_target == "feedback" else "none"
        if args.planner != expected_planner:
            parser.error(
                f"{args.fault_target} fault requires --planner {expected_planner}"
            )
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # Fixed-plan comparisons require the existing buffer-reuse barrier on both
    # backends. Keep this probe default separate from the production default.
    os.environ.setdefault("VLLM_RUNKV_SYNC_BUFFER_REUSE", "1")
    if args._report_file:
        return run_child(args)
    with tempfile.TemporaryDirectory(prefix="runkv-ce-engine-") as temporary:
        report = supervisor.run_supervised(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                *sys.argv[1:],
                "--_report-file",
                str(Path(temporary) / "report.json"),
            ],
            timeout_s=args.timeout,
            report_path=Path(temporary) / "report.json",
        )
    accepted = report["status"] == "passed"
    if args.fault:
        from runkv_ce_engine_faults import classify_expected_failure

        accepted = classify_expected_failure(report, args.fault, args.fault_target)
    supervisor._write_report(args.json_output, report)
    print(
        json.dumps(
            {k: report[k] for k in ("status", "stage", "checks", "elapsed_s")}, indent=2
        )
    )
    if not accepted:
        print(report.get("error", ""), file=sys.stderr)
        print(report.get("stderr_tail", ""), file=sys.stderr)
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
