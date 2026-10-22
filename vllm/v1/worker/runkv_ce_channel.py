# SPDX-License-Identifier: Apache-2.0
"""A process-owned NVK COPY channel which does not use the graphics runlist.

This adapter targets the tinygrad revision pinned by runkv_ce_pipeline. Its
default COPY:0 channel is a graphics partner CE (GRCE), so it cannot provide
independent scheduling from CUDA graphics/compute channels. Here both the TSG
and its FIFO explicitly select an asynchronous COPY engine.

The returned owner, including a partially initialized owner, remains cached
until process exit. Backend close must release its own memory registrations and
commands, but must not free these channel resources. The caller must serialize
all producers sharing the returned FIFO, just as for tinygrad's default FIFO.
"""

from __future__ import annotations

import ctypes
import importlib
import threading
from dataclasses import dataclass, field
from typing import Any

# ctrl2080ce.h uses byte_index:bit_mask macros omitted by tinygrad's generator.
# SYSMEM_READ is a performance preference; SYSMEM is the actual capability.
_CAP_GRCE = 0x01
_CAP_SYSMEM_READ = 0x04
_CAP_SYSMEM = 0x20
_CAP_DECOMP = 0x08  # Byte 1: decompression CEs do not support async copies.
_QUEUE_NAME = "COPY:1"
_FIFO_ENTRIES = 0x10000
_FIFO_BYTES = 1 << 20  # Ring plus a separate USERD area, like pinned NVK.
_NOTIFIER_BYTES = 48 << 20


class _CopyAllocationParameters(ctypes.Structure):
    # clb0b5sw.h: this class-specific parameter is absent from pinned NVK's
    # generated bindings. Version 1 interprets engineType as NV2080_ENGINE_TYPE.
    _fields_ = [("version", ctypes.c_uint32), ("engineType", ctypes.c_uint32)]


@dataclass
class CopyChannelOwner:
    """Strong references and diagnostic metadata for the process-owned channel."""

    device: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    resources: list[Any] = field(default_factory=list)
    channel_group: int = 0
    context_share: int = 0
    channel: int = 0
    copy_object: int = 0
    fifo: Any = None
    failure: BaseException | None = None


_CHANNELS: dict[int, CopyChannelOwner] = {}
_CHANNEL_LOCK = threading.Lock()


def _select_copy_engine(device: Any, nv: Any) -> tuple[int, list[dict[str, Any]]]:
    iface = device.iface
    engines = iface.rm_control(
        device.subdevice,
        nv.NV2080_CTRL_CMD_GPU_GET_ENGINES_V2,
        nv.NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS(),
    )
    if not 0 <= engines.engineCount <= len(engines.engineList):
        raise RuntimeError("NVK returned an invalid engine count")
    candidates: list[tuple[bool, int]] = []
    diagnostics: list[dict[str, Any]] = []
    for engine in engines.engineList[: engines.engineCount]:
        engine = int(engine)
        if not nv.NV2080_ENGINE_TYPE_IS_COPY(engine):
            continue
        caps = iface.rm_control(
            device.subdevice,
            nv.NV2080_CTRL_CMD_CE_GET_CAPS_V2,
            nv.NV2080_CTRL_CE_GET_CAPS_V2_PARAMS(ceEngineType=engine),
        )
        first, second = map(int, caps.capsTbl)
        eligible = (
            not first & _CAP_GRCE
            and bool(first & _CAP_SYSMEM)
            and not second & _CAP_DECOMP
        )
        diagnostics.append(
            {"engine_type": engine, "caps": [first, second], "eligible": eligible}
        )
        if eligible:
            candidates.append((not bool(first & _CAP_SYSMEM_READ), engine))
    if not candidates:
        raise RuntimeError(
            f"No asynchronous COPY engine supports SYSMEM transfers: {diagnostics}"
        )
    return min(candidates)[1], diagnostics


def create_copy_fifo(device: Any) -> tuple[Any, CopyChannelOwner]:
    """Return ``(fifo, owner)`` with the same FIFO fields as pinned NVK.

    ``device`` must already be initialized by the pinned NVK adapter. The
    owner.metadata dictionary identifies the selected engine and all capability
    results. No fallback to a graphics CE is made if initialization fails.
    """
    with _CHANNEL_LOCK:
        existing = _CHANNELS.get(id(device))
        if existing is not None:
            if existing.failure is not None:
                raise RuntimeError(
                    "A previous dedicated COPY channel initialization failed; "
                    f"its resources are retained: {existing.failure}"
                )
            return existing.fifo, existing

        ops = importlib.import_module("tinygrad.runtime.ops_nv")
        if type(device.iface) is not ops.NVKIface:
            raise ValueError("The dedicated COPY channel requires the NVK interface")
        # Initialize pinned NVK's standard channel resources before extending its
        # FIFO dictionary and bufferization table. Its global timeline stays live.
        fifos = device.fifos
        if _QUEUE_NAME in fifos:
            raise RuntimeError("The dedicated RunKV FIFO name is already in use")
        owner = CopyChannelOwner(device)
        _CHANNELS[id(device)] = owner
        try:
            _initialize_copy_fifo(ops, owner, fifos)
        except BaseException as error:
            # Keep the traceback too: tinygrad's initializing submission owns
            # temporary command buffers on that stack until its wait completes.
            owner.failure = error
            raise
        return owner.fifo, owner


def _initialize_copy_fifo(ops: Any, owner: CopyChannelOwner, fifos: dict) -> None:
    device, nv = owner.device, ops.nv_gpu
    iface = device.iface
    engine, caps = _select_copy_engine(device, nv)
    owner.metadata.update(
        queue_name=_QUEUE_NAME,
        engine_type=engine,
        engine_caps=caps,
        context_share="implicit_sync",
        vaspace=device.vaspace,
        lifecycle="process",
    )
    owner.channel_group = iface.rm_alloc(
        device.nvdevice,
        nv.KEPLER_CHANNEL_GROUP_A,
        nv.NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS(
            engineType=engine, hVASpace=device.vaspace
        ),
    )
    # As in nvGpuOpsTsgCreate, attaching the VA space to a COPY TSG lets RM
    # supply its synchronous context share. Explicit client context-share
    # objects are used by graphics channels, not by this CE channel path.
    ring_storage = iface.alloc(
        _FIFO_BYTES,
        contiguous=True,
        cpu_access=True,
        force_devmem=True,
        map_flags=nv.NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED << 23,
    )
    owner.resources.append(ring_storage)
    ring_buffer = ops.Buffer(
        device.device, _FIFO_BYTES, ops.dtypes.uint8, opaque=ring_storage
    )
    owner.resources.append(ring_buffer)
    notifier_storage = iface.alloc(_NOTIFIER_BYTES, uncached=True)
    owner.resources.append(notifier_storage)
    notifier = ops.Buffer(
        device.device, _NOTIFIER_BYTES, ops.dtypes.uint8, opaque=notifier_storage
    )
    owner.resources.append(notifier)
    params = nv.NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS(
        gpFifoOffset=ring_buffer._buf,
        gpFifoEntries=_FIFO_ENTRIES,
        hObjectError=notifier.meta.hMemory,
        hObjectBuffer=ring_buffer.meta.hMemory,
        hUserdMemory=(ctypes.c_uint32 * 8)(ring_buffer.meta.hMemory),
        userdOffset=(ctypes.c_uint64 * 8)(_FIFO_ENTRIES * 8),
        engineType=engine,
        hContextShare=owner.context_share,
    )
    owner.channel = iface.rm_alloc(owner.channel_group, iface.gpfifo_class, params)
    owner.copy_object = iface.rm_alloc(
        owner.channel,
        iface.dma_class,
        _CopyAllocationParameters(version=1, engineType=engine),
    )
    token = iface.rm_control(
        owner.channel,
        nv.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
        nv.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS(workSubmitToken=-1),
    )
    iface.setup_gpfifo_vm(owner.channel)
    iface.rm_control(
        owner.channel_group,
        nv.NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
        nv.NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS(bEnable=1),
    )
    gpput_offset = _FIFO_ENTRIES * 8 + nv.AmpereAControlGPFifo.GPPut.offset
    fifo = ops.GPFifo(
        ring=ring_buffer.view(_FIFO_ENTRIES, ops.dtypes.uint64, 0).ensure_allocated(),
        gpput=ring_buffer.view(1, ops.dtypes.uint32, gpput_offset).ensure_allocated(),
        doorbell=ops.Buffer(
            "CPU",
            1,
            ops.dtypes.uint32,
            options=ops.BufferSpec(external_ptr=device.gpu_mmio.addr + 0x90),
            preallocate=True,
        ),
        put_value=ops.Buffer("CPU", 1, ops.dtypes.uint64, initial_value=bytes(8)),
        notifier=notifier,
        entries=_FIFO_ENTRIES,
        token=token.workSubmitToken,
    )
    owner.fifo = fifo
    fifos[_QUEUE_NAME] = fifo
    # Only initialization goes through tinygrad's compiled submission helper.
    # The CE backend uses this FIFO's raw pointers for every inference batch.
    bindings = []
    for name in ("ring", "gpput", "doorbell", "put_value"):
        value = getattr(fifo, name)
        bindings.append(
            (
                ops.UPat(ops.Ops.PARAM, tag=ops.to_name(name, _QUEUE_NAME)),
                lambda ctx, b=value: b,
            )
        )
    device.pm_bufferize = ops.PatternMatcher(bindings) + device.pm_bufferize
    device._submit_cmds(_QUEUE_NAME, *ops.nvm(4, nv.NVC6C0_SET_OBJECT, iface.dma_class))
