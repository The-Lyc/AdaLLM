#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Supervised regression for the actual RunKV CE mapper and runner lifecycle.

Run from the checkout with its Python environment and a pinned tinygrad checkout:
    python examples/offline_inference/probe_runkv_ce_mapper.py \
        --tinygrad /path/to/tinygrad --json-output /tmp/ce-mapper.json

This allocates tiny synthetic KV caches, exercises real CUDA and raw CE, and
does not load model weights. Pending-producer observations are required so that
accidental host synchronization cannot make the ordering checks pass.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_PATH = Path(__file__).with_name("probe_runkv_ce_interop.py")
_SPEC = importlib.util.spec_from_file_location("_ce_mapper_supervisor", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
supervisor = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(supervisor)


def _check_scope(torch: Any, runner_type: Any, tinygrad: Path) -> list[str]:
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.v1.core.kv_cache_offload_config import RunKVOffloadConfig
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    runner = SimpleNamespace(
        use_runkv=True,
        kv_offload_config=RunKVOffloadConfig(
            enabled=True,
            h2d_copy_mode="ce_pipeline",
            num_device_buffers=2,
            ce_tinygrad_path=str(tinygrad),
        ),
        device=torch.device("cuda:0"),
        model_config=SimpleNamespace(enforce_eager=True, enable_sleep_mode=False),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, mode=CompilationMode.NONE
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
        ),
        speculative_config=None,
        shared_kv_cache_layers={},
    )
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32
                )
            )
        ],
        kv_cache_tensors=[None, None],
    )
    runner_type._validate_ce_scope(runner, config)
    mutations = [
        ("graph", "compilation_config", "cudagraph_mode", CUDAGraphMode.FULL),
        ("compilation", "compilation_config", "mode", 1),
        ("non_eager", "model_config", "enforce_eager", False),
        ("sleep", "model_config", "enable_sleep_mode", True),
        ("ubatching", "parallel_config", "use_ubatching", True),
        ("multi_gpu", "parallel_config", "tensor_parallel_size", 2),
        ("one_buffer", "kv_offload_config", "num_device_buffers", 1),
        ("missing_tinygrad", "kv_offload_config", "ce_tinygrad_path", None),
        ("invalid_timeout", "kv_offload_config", "ce_timeout_s", float("nan")),
    ]
    checks = []
    for name, parent, field, value in mutations:
        invalid = copy.deepcopy(runner)
        setattr(getattr(invalid, parent), field, value)
        try:
            runner_type._validate_ce_scope(invalid, config)
        except ValueError:
            checks.append(f"scope_rejects_{name}_before_backend_creation")
        else:
            raise AssertionError(f"scope accepted {name}")
    invalid_config = copy.deepcopy(config)
    invalid_config.kv_cache_groups *= 2
    try:
        runner_type._validate_ce_scope(runner, invalid_config)
    except ValueError:
        checks.append("scope_rejects_multiple_kv_groups_before_backend_creation")
    else:
        raise AssertionError("scope accepted multiple KV cache groups")
    return checks


def _make_runner(
    torch: Any,
    runner_type: Any,
    mapper_type: Any,
    args: Any,
) -> Any:
    from vllm.v1.worker.gpu_model_runner import _allocate_ce_cpu_cache
    from vllm.v1.worker.runkv_ce_pipeline import CePipelineAsyncBackend

    backend = CePipelineAsyncBackend(
        args.device,
        tinygrad_path=args.tinygrad,
        max_copies=16,
        timeout_s=args.batch_timeout,
        close_timeout_s=getattr(args, "close_timeout", args.batch_timeout),
        pool_depth=3,
    )
    shared = {index: backend.allocate_staging(2 * 8 * 16 * 4) for index in range(2)}
    buffers = {
        index: item.tensor.view(torch.float32).reshape(2, 8, 16)
        for index, item in shared.items()
    }
    for tensor in buffers.values():
        tensor.fill_(-17)
    # Sub-page allocations exercise the pinned caching allocator's split and
    # reuse paths, including the second mapper initialization in this process.
    fragments = [
        torch.empty(512 * (1 + index % 7), dtype=torch.uint8, pin_memory=True)
        for index in range(32)
    ]
    del fragments[::2]
    sources = {}
    page = os.sysconf("SC_PAGE_SIZE")
    for index in range(4):
        # Deliberately use a nonzero view offset and a larger K/V plane stride
        # than staging, plus a non-page-multiple logical tensor allocation.
        # Use exactly the production helper, not an independent probe buffer.
        owner = _allocate_ce_cpu_cache(64 + 2 * 24 * 16 * 4)
        storage = owner.untyped_storage()
        assert storage.data_ptr() % page == storage.nbytes() % page == 0
        assert owner.is_pinned()
        source = owner[64 : 64 + 2 * 24 * 16 * 4].view(torch.float32).reshape(2, 24, 16)
        source.copy_(torch.arange(source.numel()).reshape(source.shape) + index * 10000)
        sources[f"layer{index}"] = source
    initialized = torch.cuda.Event()
    initialized.record(torch.cuda.current_stream(args.device))
    mapper = mapper_type(
        16,
        buffers,
        sources,
        torch.device(f"cuda:{args.device}"),
        h2d_copy_mode="ce_pipeline",
        ce_backend=backend,
        ce_shared_buffers=shared,
        ce_initial_event=initialized,
        ce_timeout_s=args.batch_timeout,
    )
    # Exercise the real runner close path without loading a model. These are
    # the same ownership fields initialized by GPUModelRunner.__init__.
    runner = runner_type.__new__(runner_type)
    runner.device = torch.device(f"cuda:{args.device}")
    runner._ce_backend, runner._ce_shared_buffers = backend, shared
    runner._ce_initial_event = initialized
    runner.kv_offload_config = SimpleNamespace(
        ce_close_timeout_s=getattr(args, "close_timeout", args.batch_timeout)
    )
    runner.paged_block_mappers = [mapper]
    runner.runkv_hooks = []
    runner.layer_recompute_manager = runner.replay_plan_provider = None
    runner.layer_recompute_enabled = False
    runner.kv_buffers, runner.cpu_kv_caches_per_layer = buffers, sources
    runner.kv_caches = list(sources.values())
    runner._probe_pinned_fragments = fragments
    runner.paged_dirty_blocks, runner.paged_block_tables = [], []
    runner.paged_slot_mappings = []
    runner.attn_groups = []
    runner.compilation_config = SimpleNamespace(
        static_forward_context={
            name: SimpleNamespace(kv_cache=[buffers[index % 2]])
            for index, name in enumerate(sources)
        }
    )
    backend.wait_event(initialized)
    return runner, mapper


def _expected(torch: Any, previous: Any, source: Any, mapping: dict, skip=()) -> Any:
    answer = previous.clone()
    for logical, slot in mapping.items():
        if logical not in skip:
            answer[:, slot].copy_(source[:, logical])
    return answer


def _pending(release: Any, ready: Any) -> None:
    if release.query():
        raise RuntimeError(
            "delayed consumer finished too early; increase --delay-cycles"
        )
    if ready.query():
        raise AssertionError("load-ready bypassed the previous slot consumer")


def _run_gpu(args: Any, torch: Any, report: dict, stage: Any) -> None:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner, PagedBlockMapper

    stage("scope_preflight")
    report["checks"].extend(_check_scope(torch, GPUModelRunner, args.tinygrad))
    stage("initialize_actual_mapper")
    runner, mapper = _make_runner(torch, GPUModelRunner, PagedBlockMapper, args)
    backend = runner._ce_backend
    report["backend"] = backend.diagnostics
    compute = torch.cuda.Stream(device=args.device)
    checks = []
    try:
        # Warm CUDA modules before a pending-consumer observation.
        torch.cuda._sleep(1)
        torch.eq(mapper.gpu_buffers[0], 0).all()
        torch.eq(mapper.gpu_buffers[0], mapper.gpu_buffers[1]).all()
        # The first UVA D2H kernel can lazily load its CUDA module and block
        # the host. Warm the actual offload path before testing async return.
        mapper._assign_slots([0])
        mapper.load_layer_async("layer0", 0)
        with torch.cuda.stream(compute):
            mapper.sync_load_layer(0)
            mapper.flush_layer_async("layer0", 0, {0})
        mapper.sync_all_offloads()
        for buffer in mapper.gpu_buffers.values():
            buffer.fill_(-17)
        warmed = torch.cuda.Event()
        warmed.record(torch.cuda.current_stream(args.device))
        backend.wait_event(warmed)

        stage("cross_step_dirty_empty_and_gaps")
        mapper._assign_slots([0, 1, 4, 7, 8])
        initial = torch.full((2, 8, 16), -17.0)
        expected0 = _expected(
            torch,
            initial,
            mapper.cpu_caches_per_layer["layer0"],
            mapper.mapping,
            {1, 7},
        )
        expected0_gpu = expected0.to(runner.device)
        expected2 = _expected(
            torch,
            expected0,
            mapper.cpu_caches_per_layer["layer2"],
            mapper.mapping,
            {1, 7},
        )
        expected2_gpu = expected2.to(runner.device)
        mapper.load_layer_async("layer0", 0, {1, 7})
        with torch.cuda.stream(compute):
            mapper.sync_load_layer(0)
            torch.cuda._sleep(args.delay_cycles)
            checks.append(torch.eq(mapper.gpu_buffers[0], expected0_gpu).all())
            mapper.flush_layer_async("layer0", 0, set())
        release = mapper.buffer_release_events[0]
        # A new step reuses layer 0's ring slot while its previous compute is
        # still pending, even though it had no dirty blocks / D2H event.
        mapper._assign_slots([0, 1, 4, 7, 8])
        mapper.load_layer_async("layer2", 2, {1, 7})
        _pending(release, mapper.peek_load_ready_event(2))
        with torch.cuda.stream(compute):
            mapper.sync_load_layer(2)
            checks.append(torch.eq(mapper.gpu_buffers[0], expected2_gpu).all())
            mapper.flush_layer_async("layer2", 2, set())
        backend.wait_event(mapper.buffer_release_events[0])
        report["checks"].extend(
            [
                "cross_step_dirty_empty_wait_is_asynchronous",
                "separate_kv_plane_strides_and_source_view_offset",
                "source_and_destination_gaps_preserved",
            ]
        )

        stage("cross_step_nonempty_d2h")
        mapper._assign_slots([0, 1, 4])
        mapper.load_layer_async("layer0", 0)
        expected = _expected(
            torch, expected2, mapper.cpu_caches_per_layer["layer0"], mapper.mapping
        )
        expected[:, mapper.mapping[4]].fill_(4321)
        expected_gpu = expected.to(runner.device)
        with torch.cuda.stream(compute):
            mapper.sync_load_layer(0)
            torch.cuda._sleep(args.delay_cycles)
            mapper.gpu_buffers[0][:, mapper.mapping[4]].fill_(4321)
            mapper.flush_layer_async("layer0", 0, {4})
        d2h_release = mapper.buffer_release_events[0]
        mapper.load_layer_async("layer0", 0)
        _pending(d2h_release, mapper.peek_load_ready_event(0))
        with torch.cuda.stream(compute):
            mapper.sync_load_layer(0)
            checks.append(torch.eq(mapper.gpu_buffers[0], expected_gpu).all())
        mapper.sync_all_offloads()
        assert 0 not in mapper.offload_events
        assert mapper.buffer_release_events[0] is d2h_release
        assert torch.eq(mapper.cpu_caches_per_layer["layer0"][:, 4], 4321).all().item()
        with torch.cuda.stream(compute):
            mapper.flush_layer_async("layer0", 0, set())
        backend.wait_event(mapper.buffer_release_events[0])
        report["checks"].extend(
            [
                "cross_step_d2h_release_precedes_next_h2d",
                "slot_release_survives_offload_event_cleanup",
                "dirty_kv_reaches_cpu_backing_store",
            ]
        )

        for empty in (False, True):
            stage("empty_mapping" if empty else "all_skip")
            slot, layer = (1, 3) if empty else (0, 2)
            value = 91 if empty else 77
            with torch.cuda.stream(compute):
                torch.cuda._sleep(args.delay_cycles)
                mapper.gpu_buffers[slot].fill_(value)
                mapper.flush_layer_async(f"layer{slot}", slot, set())
            release = mapper.buffer_release_events[slot]
            mapper._assign_slots([] if empty else [0, 3, 8])
            selected = mapper.load_layer_async(
                f"layer{layer}", layer, set(mapper.mapping)
            )
            assert selected == slot
            assert mapper.peek_layer_load_block_count(layer) == 0
            _pending(release, mapper.peek_load_ready_event(layer))
            with torch.cuda.stream(compute):
                mapper.sync_load_layer(layer)
                checks.append(torch.eq(mapper.gpu_buffers[slot], value).all())
                mapper.flush_layer_async(f"layer{layer}", layer, set())
            backend.wait_event(mapper.buffer_release_events[slot])
            report["checks"].append(
                "empty_mapping_emits_ready_for_actual_slot"
                if empty
                else "all_skip_emits_ready_after_slot_release"
            )

        stage("close_with_unflushed_consumer")
        mapper._assign_slots([0, 1, 4])
        expected = _expected(
            torch,
            torch.full((2, 8, 16), 77.0),
            mapper.cpu_caches_per_layer["layer0"],
            mapper.mapping,
        )
        expected_gpu = expected.to(runner.device)
        mapper.load_layer_async("layer0", 0)
        with torch.cuda.stream(compute):
            mapper.sync_load_layer(0)
            torch.cuda._sleep(args.delay_cycles)
            checks.append(torch.eq(mapper.gpu_buffers[0], expected_gpu).all())
            consumer = torch.cuda.Event()
            consumer.record(compute)
            assert not consumer.query(), "unflushed consumer completed before close"
            runner.close_runkv_ce_backend()
        assert consumer.query()
        assert not runner.kv_caches and not runner.paged_block_mappers
        assert all(
            not module.kv_cache
            for module in runner.compilation_config.static_forward_context.values()
        )
        if not torch.stack(checks).all().item():
            raise AssertionError("mapper KV bytes differ from CPU reference")
        report["checks"].extend(
            [
                "all_mapper_bytes_match_cpu_reference",
                "runner_close_waits_for_unflushed_compute_consumer",
                "runner_close_removes_old_cache_bindings",
            ]
        )

        stage("rebuild_mapper_after_close")
        runner, mapper = _make_runner(torch, GPUModelRunner, PagedBlockMapper, args)
        backend = runner._ce_backend
        mapper._assign_slots([2, 5])
        expected = _expected(
            torch, initial, mapper.cpu_caches_per_layer["layer1"], mapper.mapping
        ).to(runner.device)
        mapper.load_layer_async("layer1", 1)
        with torch.cuda.stream(compute):
            mapper.sync_load_layer(1)
            result = torch.eq(mapper.gpu_buffers[1], expected).all()
            runner.close_runkv_ce_backend()
        assert result.item(), "rebuilt mapper copied incorrect KV bytes"
        report["checks"].append("same_process_backend_and_mapper_rebuild")
        report["checks"].append(
            "page_aligned_pinned_storage_after_allocator_fragmentation"
        )
    except BaseException:
        # The backend watchdog remains responsible for poisoned GPU state.
        with torch.cuda.stream(compute):
            runner._close_runkv_ce_after_error()
        raise


def _run_child(args: Any) -> int:
    report = {
        "schema_version": 1,
        "status": "running",
        "checks": [],
        "verification_scope": "actual_mapper_and_runner_close_synthetic_kv",
    }

    def stage(name: str) -> None:
        report["stage"] = name
        supervisor._write_report(args._report_file, report)

    try:
        stage("import_torch_and_model_runner")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; mapper GPU checks were not run")
        torch.cuda.set_device(args.device)
        _run_gpu(args, torch, report, stage)
        report.update(status="passed", stage="complete")
        code = 0
    except Exception as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        code = 1
    supervisor._write_report(args._report_file, report)
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tinygrad", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--timeout", type=supervisor._positive_seconds, default=90)
    parser.add_argument(
        "--batch-timeout", type=supervisor._positive_seconds, default=10
    )
    parser.add_argument(
        "--delay-cycles", type=supervisor._positive_int, default=1_000_000_000
    )
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_report-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.device < 0:
        parser.error("--device must be nonnegative")
    if args._child:
        if args._report_file is None:
            parser.error("internal child requires --_report-file")
        return _run_child(args)
    with tempfile.TemporaryDirectory(prefix="runkv-ce-mapper-") as temporary:
        report_path = Path(temporary) / "progress.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_child",
            "--_report-file",
            str(report_path),
            "--tinygrad",
            str(args.tinygrad.resolve()),
            "--device",
            str(args.device),
            "--batch-timeout",
            str(args.batch_timeout),
            "--delay-cycles",
            str(args.delay_cycles),
        ]
        report = supervisor.run_supervised(
            command, timeout_s=args.timeout, report_path=report_path
        )
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        supervisor._write_report(args.json_output, report)
    print(json.dumps(report, indent=2))
    return {"passed": 0, "failed": 1, "timed_out": 124}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
