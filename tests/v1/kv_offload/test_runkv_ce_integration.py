# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU lifecycle checks; real mapper ordering is checked by the GPU probe.

Use pytest --noconftest to avoid the repository's GPU test fixtures.
"""

import builtins
import gc
import os
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.v1.worker.gpu_model_runner import (
    GPUModelRunner,
    PagedBlockMapper,
    _allocate_ce_cpu_cache,
)
from vllm.v1.worker.gpu_worker import Worker


@pytest.mark.parametrize("method", ["sleep", "wake_up"])
def test_worker_rejects_sleep_rpc_before_any_allocator_or_cuda_call(method):
    worker = Worker.__new__(Worker)
    worker.vllm_config = SimpleNamespace(
        kv_offload_config=SimpleNamespace(enabled=True, h2d_copy_mode="ce_pipeline")
    )
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "vllm.device_allocator.cumem":
            raise AssertionError("CE sleep guard must precede allocator import")
        return real_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=guarded_import),
        patch("torch.cuda.mem_get_info", side_effect=AssertionError("CUDA touched")),
        pytest.raises(
            ValueError, match="ce_pipeline does not support sleep or wake_up"
        ),
    ):
        getattr(worker, method)()


def test_aligned_host_storage_keeps_original_owner_alive_through_tensor_views():
    page = os.sysconf("SC_PAGE_SIZE")
    allocate = torch.empty
    owner_refs = []

    def deliberately_unaligned(nbytes, **kwargs):
        # No GPU is used here. Simulate a pinned-allocator fragment whose
        # logical allocation begins 512 bytes into a physical page.
        assert kwargs.pop("pin_memory") is True
        backing = allocate(nbytes + page, **kwargs)
        offset = (512 - backing.data_ptr()) % page
        owner = backing[offset : offset + nbytes]
        assert owner.data_ptr() % page == 512
        owner_refs.append(weakref.ref(owner))
        return owner

    with patch("torch.empty", side_effect=deliberately_unaligned):
        tensor = _allocate_ce_cpu_cache(page + 1)
    assert tensor.numel() == page + 1
    assert tensor.untyped_storage().nbytes() == 2 * page
    assert tensor.data_ptr() % page == 0
    assert not tensor.any().item()
    view = tensor[32:]
    del tensor
    gc.collect()
    assert owner_refs[0]() is not None
    del view
    gc.collect()
    assert owner_refs[0]() is None


def test_empty_step_waits_for_slot_consumers_and_retains_release_events():
    mapper = PagedBlockMapper.__new__(PagedBlockMapper)
    mapper.h2d_copy_mode = "ce_pipeline"
    mapper.offload_events = {}
    mapper.buffer_release_events = {0: object(), 1: object()}
    releases = dict(mapper.buffer_release_events)
    mapper.wait_cuda_event = Mock()
    mapper.sync_all_offloads()
    assert [call.args[0] for call in mapper.wait_cuda_event.call_args_list] == list(
        releases.values()
    )
    assert mapper.buffer_release_events == releases


def _runner():
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = "cuda:0"
    runner.use_runkv = True
    runner.kv_offload_config = SimpleNamespace(
        h2d_copy_mode="ce_pipeline", ce_close_timeout_s=7.0
    )
    runner._ce_backend = Mock()
    runner._ce_backend.execution_scope.side_effect = nullcontext
    runner._ce_initial_event = object()
    runner._ce_shared_buffers = {0: object()}
    mapper = SimpleNamespace(
        load_stream=object(),
        offload_stream=object(),
        buffer_release_events={0: object()},
    )
    runner.paged_block_mappers = [mapper]
    runner.runkv_hooks = [Mock()]
    runner.layer_recompute_manager = Mock()
    runner.replay_plan_provider = object()
    runner.layer_recompute_enabled = True
    runner.compilation_config = SimpleNamespace(
        static_forward_context={"layer0": SimpleNamespace(kv_cache=[object()])}
    )
    runner.kv_caches = [object()]
    runner.kv_buffers = {0: object()}
    runner.cpu_kv_caches_per_layer = {"layer0": object()}
    runner.paged_dirty_blocks = [{0}]
    runner.paged_block_tables = [object()]
    runner.paged_slot_mappings = [object()]
    runner.attn_groups = [[object()]]
    return runner, mapper


def test_close_drains_caller_streams_before_discarding_cache_bindings():
    runner, mapper = _runner()
    backend, hook = runner._ce_backend, runner.runkv_hooks[0]
    manager = runner.layer_recompute_manager
    compute = object()

    def drain(**kwargs):
        assert runner.kv_caches and runner.kv_buffers
        assert runner.compilation_config.static_forward_context["layer0"].kv_cache
        release_views = kwargs.pop("release_views")
        assert kwargs == {
            "last_use_events": list(mapper.buffer_release_events.values()),
            "last_use_streams": [compute, mapper.load_stream, mapper.offload_stream],
            "timeout_s": 7.0,
            "worker_failed": False,
        }
        release_views()

    backend.close.side_effect = drain
    with patch("torch.cuda.current_stream", return_value=compute):
        runner.close_runkv_ce_backend()
        runner.close_runkv_ce_backend()
    backend.close.assert_called_once()
    hook.remove.assert_called_once()
    manager.remove_layernorm_hooks.assert_called_once()
    assert runner._ce_backend is None
    assert not runner.kv_caches and not runner.kv_buffers
    assert not runner.paged_block_mappers and not runner._ce_shared_buffers
    assert not runner.attn_groups
    assert not runner.compilation_config.static_forward_context["layer0"].kv_cache


def test_failed_close_preserves_mappings_and_model_views():
    runner, mapper = _runner()
    backend, hook = runner._ce_backend, runner.runkv_hooks[0]
    backend.close.side_effect = TimeoutError("pending raw CE")
    with (
        patch("torch.cuda.current_stream", return_value=object()),
        pytest.raises(TimeoutError, match="pending raw CE"),
    ):
        runner.close_runkv_ce_backend()
    assert runner._ce_backend is backend
    assert runner._ce_shared_buffers and runner.kv_buffers and runner.kv_caches
    assert runner.paged_block_mappers == [mapper]
    assert runner.compilation_config.static_forward_context["layer0"].kv_cache
    hook.remove.assert_not_called()


@pytest.mark.parametrize(
    "method,implementation",
    [
        ("execute_model", "_execute_model"),
        ("initialize_kv_cache", "_initialize_kv_cache"),
    ],
)
@pytest.mark.parametrize("close_fails", [False, True])
def test_forward_and_init_errors_use_the_same_drain_path(
    method, implementation, close_fails
):
    runner, _ = _runner()
    failure = RuntimeError("original execution error")
    setattr(runner, implementation, Mock(side_effect=failure))
    runner.close_runkv_ce_backend = Mock(
        side_effect=TimeoutError("poisoned backend") if close_fails else None
    )
    with pytest.raises(RuntimeError) as caught:
        getattr(runner, method)(object())
    assert caught.value is failure
    runner.close_runkv_ce_backend.assert_called_once_with(worker_failed=True)
