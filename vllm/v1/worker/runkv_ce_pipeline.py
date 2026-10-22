# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA/NVK memory sharing and asynchronous RunKV CE submission.

The synchronous backend supports isolated interoperability diagnostics. The
asynchronous backend owns the bounded slot pool and worker deadline supervisor.

The pinned tinygrad checkout is an explicit, optional dependency. Importing this
module does not import tinygrad, initialize CUDA, or open NVIDIA device nodes.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import importlib.util
import math
import mmap
import os
import platform
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TINYGRAD_COMMIT = "794d314db5f67328b86886898e30f3c6a6d21a39"
MAX_COPIES = 65500
MAX_COPY_BYTES = 0xFFFFFFFF
UINT64_MAX = (1 << 64) - 1

# A failed submission must not lose its allocations through Python unwinding.
# The supervising probe process terminates instead of trying to reuse them.
_FAILED_BACKENDS: list[Any] = []

# NVK caches devices and their channels for the process lifetime. Its first
# interface also owns the UVM MM-initialization fd, which must outlive every
# backend that reuses those cached devices.
_PROCESS_NVK_PROBES: dict[type, Any] = {}
_ACTIVE_BACKENDS: dict[bytes, Any] = {}
_NVK_RESOURCE_LOCK = threading.RLock()


class CeInteropError(RuntimeError):
    """An unsupported or failed CUDA/NVK interoperability step."""


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    if value > UINT64_MAX:
        raise ValueError(f"{name} exceeds uint64")
    return value


def validate_copy_ranges(
    ranges: Sequence[tuple[int, int, int]],
    src_nbytes: int,
    dst_nbytes: int,
    max_copies: int,
) -> list[tuple[int, int, int]]:
    """Validate view-relative ranges, then split hardware-length overflows.

    This runs before touching command memory or publishing GPU work. Source
    ranges may overlap, but destination ranges must be independent.
    """
    _positive_int(src_nbytes, "src_nbytes")
    _positive_int(dst_nbytes, "dst_nbytes")
    if not 0 < _positive_int(max_copies, "max_copies") <= MAX_COPIES:
        raise ValueError(f"max_copies must be <= {MAX_COPIES}")
    normalized: list[tuple[int, int, int]] = []
    destinations: list[tuple[int, int]] = []
    count = 0
    for item in ranges:
        if len(item) != 3:
            raise ValueError("Each range must contain src_offset, dst_offset, nbytes")
        src, dst, size = item
        if any(isinstance(v, bool) or not isinstance(v, int) for v in item):
            raise ValueError("Range offsets and lengths must be integers")
        if src < 0 or dst < 0 or size <= 0:
            raise ValueError("Range offsets must be nonnegative and lengths positive")
        if src > src_nbytes or size > src_nbytes - src:
            raise ValueError("Source range exceeds the registered tensor view")
        if dst > dst_nbytes or size > dst_nbytes - dst:
            raise ValueError("Destination range exceeds the staging allocation")
        count += (size + MAX_COPY_BYTES - 1) // MAX_COPY_BYTES
        if count > max_copies:
            raise ValueError(f"Batch needs {count} copies; capacity is {max_copies}")
        normalized.append((src, dst, size))
        destinations.append((dst, dst + size))
    destinations.sort()
    if any(b[0] < a[1] for a, b in zip(destinations, destinations[1:])):
        raise ValueError(
            "Destination ranges overlap; pipelined copies must be independent"
        )
    split: list[tuple[int, int, int]] = []
    for src, dst, size in normalized:
        while size:
            length = min(size, MAX_COPY_BYTES)
            split.append((src, dst, length))
            src, dst, size = src + length, dst + length, size - length
    return split


def _load_pinned_nvk(path: str | Path) -> Any:
    path = Path(path).expanduser().resolve()
    if not (path / "tinygrad/runtime/ops_nv.py").is_file():
        raise CeInteropError(f"Missing pinned tinygrad checkout: {path}")
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--", "tinygrad"],
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CeInteropError("tinygrad must be a verifiable Git checkout") from exc
    if revision != TINYGRAD_COMMIT or dirty:
        raise CeInteropError(
            f"Expected unmodified tinygrad {TINYGRAD_COMMIT}; got {revision}, "
            f"modified={bool(dirty)}"
        )
    loaded = sys.modules.get("tinygrad")
    if loaded is not None:
        actual = Path(loaded.__file__).resolve()
        if not actual.is_relative_to(path):
            raise CeInteropError(f"A different tinygrad is already loaded: {actual}")
    # Never permit the PCI takeover interface as an initialization fallback.
    os.environ["DEV"] = "NVK+NV"
    os.environ["PMA"] = "0"
    os.environ["PROFILE"] = "0"
    sys.path.insert(0, str(path))
    return importlib.import_module("tinygrad.runtime.ops_nv")


def _dedicated_copy_fifo(device: Any) -> tuple[Any, Any]:
    # Standalone interop probes load this file without importing vLLM. Keep the
    # optional adapter lazy too, with one process-wide channel-owner cache.
    name = "_runkv_ce_channel"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("runkv_ce_channel.py")
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].create_copy_fifo(device)


@dataclass
class _HostStorage:
    owner: Any
    base: int
    nbytes: int
    mapping: Any


@dataclass
class HostRegistration:
    """A contiguous tensor view backed by a registered owning storage."""

    _backend: Any
    _storage: _HostStorage
    view_offset: int
    nbytes: int

    @property
    def raw_address(self) -> int:
        return self._storage.mapping.buf + self.view_offset


@dataclass
class SharedStaging:
    """CUDA tensor and raw-channel alias of the same VMM allocation."""

    _backend: Any
    _allocation: Any
    _mapping: Any
    nbytes: int

    @property
    def tensor(self) -> Any:
        return self._allocation.tensor

    @property
    def raw_address(self) -> int:
        return self._mapping.buf


class CePipelineBackend:
    """Synchronous stage-one backend; use in a supervised child process.

    tinygrad's process-wide NVK device/channel initialization remains alive for
    the child process lifetime. close() releases this backend's registrations,
    imported aliases, command buffers, and references to shared CUDA storage.
    """

    def __init__(
        self,
        device: int = 0,
        *,
        tinygrad_path: str | Path,
        max_copies: int = 4096,
        timeout_s: float = 5.0,
        enable_sleep_mode: bool = False,
    ) -> None:
        if enable_sleep_mode:
            raise ValueError("ce_pipeline does not support sleep mode")
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise CeInteropError("The CE prototype requires Linux x86_64")
        if isinstance(device, bool) or not isinstance(device, int) or device < 0:
            raise ValueError("device must be a nonnegative CUDA ordinal")
        if not 0 < _positive_int(max_copies, "max_copies") <= MAX_COPIES:
            raise ValueError(f"max_copies must be <= {MAX_COPIES}")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.device, self.max_copies, self.timeout_s = device, max_copies, timeout_s
        self._thread_id = threading.get_ident()
        self._closed = False
        self._poisoned = False
        self._sequence = 0
        self._hosts: dict[tuple[int, int], _HostStorage] = {}
        self._staging: list[SharedStaging] = []
        self._command = self._signal = self._queue = None
        self._notifier_cpu: tuple[int, int] | None = None
        self.diagnostics: dict[str, Any] = {"stage": "preflight"}
        self._torch = importlib.import_module("torch")
        if not self._torch.cuda.is_available():
            raise CeInteropError("CUDA is not accessible in this process")
        try:
            self._native = importlib.import_module("runkv_ce")
        except ImportError as exc:
            raise CeInteropError("Build the optional runkv_ce extension first") from exc
        self._nv = _load_pinned_nvk(tinygrad_path)
        cuda_uuid = bytes(self._native.cuda_device_uuid(device))
        self._device_key = cuda_uuid
        # The cached COPY FIFO has one producer and shared command state. Keep
        # its lease even after a failure; only successful close permits reuse.
        with _NVK_RESOURCE_LOCK:
            if cuda_uuid in _ACTIVE_BACKENDS:
                raise CeInteropError(
                    "An active CE backend already owns this GPU's FIFO"
                )
            _ACTIVE_BACKENDS[cuda_uuid] = self
            try:
                self._initialize_nvk(cuda_uuid, max_copies)
            except BaseException:
                if not self._poisoned:
                    del _ACTIVE_BACKENDS[cuda_uuid]
                raise

    def _initialize_nvk(self, cuda_uuid: bytes, max_copies: int) -> None:
        interface = self._nv.NVKIface
        if interface not in _PROCESS_NVK_PROBES:
            _PROCESS_NVK_PROBES[interface] = interface(None, 0)
        probe = _PROCESS_NVK_PROBES[interface]
        nv = self._nv.nv_gpu  # Driver-dependent generated bindings selected above.
        matched = None
        for index, info in enumerate(self._nv.NVKIface.gpus_info):
            uuid_info = probe.rm_control(
                probe.root,
                nv.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID,
                nv.NV0000_CTRL_GPU_GET_UUID_FROM_GPU_ID_PARAMS(
                    gpuId=info.gpu_id,
                    flags=nv.NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_FORMAT_BINARY,
                ),
            )
            if bytes(uuid_info.gpuUuid[:16]) == cuda_uuid:
                matched = index
                break
        if matched is None:
            raise CeInteropError(
                "CUDA GPU UUID is not present in NVK's visible devices"
            )
        self._dev = self._nv.Device[f"NV:{matched}"]
        self._iface = self._dev.iface
        if type(self._iface) is not self._nv.NVKIface:
            raise CeInteropError("Only the NVK interface is permitted")
        if bytes(self._iface.gpu_uuid.uuid) != cuda_uuid:
            raise CeInteropError("CUDA and NVK GPU UUIDs do not match")
        self._fifo, self._channel_owner = _dedicated_copy_fifo(self._dev)
        self.diagnostics.update(
            stage="nvk_initialized",
            tinygrad_commit=TINYGRAD_COMMIT,
            cuda_device=self.device,
            gpu_uuid=cuda_uuid.hex(),
            nvk_device=matched,
            route="CUDA VMM POSIX FD -> RM import -> UVM alias",
            max_copies=max_copies,
            copy_channel=self._channel_owner.metadata,
        )
        try:
            notifier = self._fifo.notifier
            notifier_address = self._iface._gpu_map_to_cpu(
                notifier.meta.hMemory, notifier.meta.length, system=True
            )
            self._notifier_cpu = (notifier_address, notifier.meta.length)
            # Reserve the six HOST acquire words used by the async subclass too.
            capacity = (9 * max_copies + 24) * 4 + mmap.PAGESIZE - 1
            capacity = capacity // mmap.PAGESIZE * mmap.PAGESIZE
            self._command = self._iface.alloc(capacity, host=True)
            self._signal = self._iface.alloc(mmap.PAGESIZE, host=True)
            ctypes.memset(self._signal.host.addr, 0, mmap.PAGESIZE)
            self._descriptor = {
                f"{name}_cpu": getattr(self._fifo, attr).host.addr
                for name, attr in (
                    ("ring", "ring"),
                    ("gpput", "gpput"),
                    ("doorbell", "doorbell"),
                    ("put", "put_value"),
                )
            }
            self._descriptor.update(
                gpget_cpu=(
                    self._fifo.gpput.host.addr
                    + nv.AmpereAControlGPFifo.GPGet.offset
                    - nv.AmpereAControlGPFifo.GPPut.offset
                ),
                cmd_cpu=self._command.host.addr,
                cmd_gpu=self._command.buf,
                signal_cpu=self._signal.host.addr,
                signal_gpu=self._signal.buf,
                entries=self._fifo.entries,
                token=self._fifo.token,
                cmd_capacity=capacity,
                # NvNotification index 0 is the channel error record. The
                # driver publishes status (uint16) after writing info32.
                notifier_status_cpu=notifier_address + 14,
                notifier_info32_cpu=notifier_address + 8,
            )
        except BaseException:
            self._quarantine()
            raise

    def _check_open(self) -> None:
        if threading.get_ident() != self._thread_id:
            raise CeInteropError("CE backend must be used by its creating thread")
        if self._closed or self._poisoned:
            raise CeInteropError("CE backend is closed or failed; restart the worker")

    def _quarantine(self) -> None:
        if not self._poisoned:
            self._poisoned = True
            _FAILED_BACKENDS.append(self)

    def _register_host_mapping(self, base: int, size: int) -> Any:
        """Pin existing pages and map them into the channel's UVM VA space.

        NVK's generic allocator also maps the object through ``dev.virtmem``,
        the RM default VA space. Our channel uses ``dev.vaspace`` instead, so
        that second mapping is unnecessary and can exhaust RM mapping resources
        with multi-GiB CPU caches. Keep the OS descriptor and UVM alias only.
        """
        nv = self._nv.nv_gpu
        self._nv.NVKIface.host_object_enumerator += 1
        params = nv.nv_ioctl_nvos02_parameters_with_fd(
            params=nv.NVOS02_PARAMETERS(
                hRoot=self._iface.root,
                hObjectParent=self._dev.nvdevice,
                hObjectNew=self._nv.NVKIface.host_object_enumerator,
                hClass=nv.NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
                flags=(
                    (nv.NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS << 4)
                    | (nv.NVOS02_FLAGS_COHERENCY_CACHED << 12)
                    | (nv.NVOS02_FLAGS_MAPPING_NO_MAP << 30)
                ),
                pMemory=base,
                limit=size - 1,
            ),
            fd=-1,
        )
        self._nv.nv_iowr(self._iface.fd_dev, nv.NV_ESC_RM_ALLOC_MEMORY, params)
        if params.params.status:
            raise CeInteropError(
                "Host OS descriptor allocation failed: "
                f"{self._nv.get_error_str(params.params.status)}"
            )
        self._iface.uvm(
            nv.UVM_CREATE_EXTERNAL_RANGE,
            nv.UVM_CREATE_EXTERNAL_RANGE_PARAMS(base=base, length=size),
        )
        return self._iface._gpu_uvm_map(
            base,
            size,
            params.params.hObjectNew,
            create_range=False,
            has_cpu_mapping=True,
        )

    def register_host_storage(self, tensor: Any) -> HostRegistration:
        self._check_open()
        if tensor.device.type != "cpu" or not tensor.is_pinned():
            raise ValueError("The source must be a pinned CPU tensor")
        if not tensor.is_contiguous() or tensor.numel() == 0:
            raise ValueError("The source view must be nonempty and contiguous")
        owner = tensor.untyped_storage()
        base, size = owner.data_ptr(), owner.nbytes()
        if base % mmap.PAGESIZE or size % mmap.PAGESIZE:
            raise ValueError(
                "Register a page-aligned, whole owning storage with page-multiple "
                f"length; got address={base:#x}, nbytes={size}"
            )
        offset = tensor.data_ptr() - base
        nbytes = tensor.numel() * tensor.element_size()
        if offset < 0 or offset + nbytes > size:
            raise ValueError("Tensor view is outside its owning storage")
        key = (base, size)
        if key not in self._hosts:
            try:
                mapping = self._register_host_mapping(base, size)
            except BaseException as exc:
                # NVK alloc can fail after creating an RM object or UVM range.
                # Keep the source alive until this isolated process exits.
                self._failed_host_owner = owner
                self._quarantine()
                note = (
                    f"CE host registration failed: address={base:#x}, "
                    f"nbytes={size}, registered_storages={len(self._hosts)}, "
                    f"registered_bytes={sum(h.nbytes for h in self._hosts.values())}"
                )
                self.diagnostics["host_registration_error"] = note
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    add_note(note)
                raise
            self._hosts[key] = _HostStorage(owner, base, size, mapping)
        self.diagnostics["stage"] = "host_registered"
        return HostRegistration(self, self._hosts[key], offset, nbytes)

    def allocate_staging(self, nbytes: int) -> SharedStaging:
        self._check_open()
        _positive_int(nbytes, "nbytes")
        allocation = self._native.allocate_staging(nbytes, self.device)
        fd = allocation.export_fd()
        nv = self._nv.nv_gpu
        imported_handle = None
        try:
            self.diagnostics["stage"] = "rm_export_info"
            info = self._iface.rm_control(
                self._iface.root,
                nv.NV0000_CTRL_CMD_OS_UNIX_GET_EXPORT_OBJECT_INFO,
                nv.NV0000_CTRL_OS_UNIX_GET_EXPORT_OBJECT_INFO_PARAMS(fd=fd),
            )
            self.diagnostics["export_object"] = {
                "device_instance": info.deviceInstance,
                "gpu_instance_id": info.gpuInstanceId,
                "max_objects": info.maxObjects,
            }
            if info.deviceInstance != self._iface.gpu_instance or info.maxObjects != 1:
                raise CeInteropError(
                    "Unexpected CUDA FD device/object layout: "
                    f"{self.diagnostics['export_object']}"
                )
            # Reserve a distinct caller-chosen handle under the pinned RM client.
            handle = 0x7E000000 + len(self._staging)
            params = nv.NV0000_CTRL_OS_UNIX_IMPORT_OBJECTS_FROM_FD_PARAMS(
                fd=fd, hParent=self._dev.nvdevice, numObjects=1, index=0
            )
            params.objects[0] = handle
            self.diagnostics["stage"] = "rm_import"
            self._iface.rm_control(
                self._iface.root,
                nv.NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECTS_FROM_FD,
                params,
            )
            if (
                params.objectTypes[0]
                != nv.NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT_TYPE_NONE
            ):
                imported_handle = handle
            if (
                params.objectTypes[0]
                != nv.NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT_TYPE_VIDMEM
            ):
                raise CeInteropError("CUDA FD did not import as a VIDMEM object")
            self.diagnostics["stage"] = "uvm_alias"
            alias = self._iface._alloc_gpu_vaddr(
                allocation.mapped_size, alignment=2 << 20
            )
            mapping = self._iface._gpu_uvm_map(
                alias, allocation.mapped_size, handle, has_cpu_mapping=False
            )
            staging = SharedStaging(self, allocation, mapping, nbytes)
            self._staging.append(staging)
            self.diagnostics["stage"] = "staging_shared"
            return staging
        except BaseException as exc:
            # A partially established alias must retain its backing allocation.
            if imported_handle is not None:
                self._failed_allocation = allocation
                self._quarantine()
            else:
                allocation.close()
            raise CeInteropError(
                f"{self.diagnostics['stage']} failed for CUDA FD interoperability; "
                "no staging-copy fallback is used"
            ) from exc
        finally:
            os.close(fd)

    def _wait_cuda(self) -> None:
        # Stage one intentionally waits for CUDA producers/consumers on the CPU.
        # The independent process supervisor also bounds CUDA API calls themselves.
        event = self._torch.cuda.Event()
        event.record(self._torch.cuda.current_stream(self.device))
        deadline = time.monotonic() + self.timeout_s
        while not event.query():
            if time.monotonic() >= deadline:
                self._quarantine()
                raise TimeoutError(
                    "CUDA interop event did not complete before deadline"
                )
            time.sleep(0.0001)

    def copy_sync(
        self,
        src: HostRegistration,
        dst: SharedStaging,
        ranges: Sequence[tuple[int, int, int]],
    ) -> dict[str, Any]:
        self._check_open()
        if src._backend is not self or dst._backend is not self:
            raise ValueError("Memory handles belong to a different backend")
        copies = validate_copy_ranges(ranges, src.nbytes, dst.nbytes, self.max_copies)
        if not copies:
            return {"copies": 0, "bytes": 0, "doorbells": 0}
        if self._sequence == 0xFFFFFFFF:
            raise CeInteropError("Sequence exhausted; close and create a new backend")
        self._wait_cuda()
        queue = self._native.RawCeQueue(
            self._descriptor,
            [(src.raw_address, src.nbytes)],
            [(dst.raw_address, dst.nbytes)],
            [self, src, dst],
        )
        self._queue = queue
        self._sequence += 1
        try:
            result = self._native.raw_ce_copy(
                queue,
                [src.raw_address + s for s, _, _ in copies],
                [dst.raw_address + d for _, d, _ in copies],
                [n for _, _, n in copies],
                self._sequence,
                self.timeout_s,
            )
        except BaseException:
            if queue.poisoned:
                self._quarantine()
            raise
        finally:
            if not queue.poisoned:
                self._queue = None
        result.update(copies=len(copies), bytes=sum(n for _, _, n in copies))
        self.diagnostics["stage"] = "raw_copy_completed"
        return result

    def _release_mapping(self, mapping: Any, *, owned_host: bool = False) -> None:
        nv = self._nv.nv_gpu
        self._iface.uvm(
            nv.UVM_FREE,
            nv.UVM_FREE_PARAMS(base=mapping.buf, length=mapping.meta.length),
        )
        params = nv.NVOS00_PARAMETERS(
            hRoot=self._iface.root,
            hObjectParent=self._dev.nvdevice,
            hObjectOld=mapping.meta.hMemory,
        )
        self._nv.nv_iowr(self._iface.fd_ctl, nv.NV_ESC_RM_FREE, params)
        if params.status:
            raise CeInteropError(
                f"RM_FREE failed: {self._nv.get_error_str(params.status)}"
            )
        if owned_host:
            self._nv.FileIOInterface.munmap(mapping.buf, mapping.meta.length)

    def _release_notifier_view(self) -> None:
        if self._notifier_cpu is not None:
            self._nv.FileIOInterface.munmap(*self._notifier_cpu)
            self._notifier_cpu = None

    def close(self) -> None:
        """Drain all CUDA streams before removing this backend's mappings.

        Stage one uses a device-wide CPU synchronization, bounded externally by
        the probe supervisor. Callers must stop submitting new CUDA work using
        these resources before close; surviving tensor views retain their CUDA
        allocation and may be used again after close returns.
        """
        if threading.get_ident() != self._thread_id:
            raise CeInteropError(
                "Stage-one backend must be closed by its creating thread"
            )
        if self._closed:
            return
        if self._poisoned:
            raise CeInteropError("Failed backend retains resources until process exit")
        try:
            self._torch.cuda.synchronize(self.device)
            for staging in self._staging:
                self._release_mapping(staging._mapping)
                staging._allocation.close()
            self._staging.clear()
            for source in self._hosts.values():
                # No munmap: these pages belong to PyTorch's pinned allocator.
                self._release_mapping(source.mapping)
            self._hosts.clear()
            for name in ("_command", "_signal"):
                storage = getattr(self, name)
                if storage is not None:
                    self._release_mapping(storage, owned_host=True)
                    setattr(self, name, None)
            self._release_notifier_view()
        except BaseException:
            self._quarantine()
            raise
        self._closed = True
        self.diagnostics["stage"] = "closed"
        with _NVK_RESOURCE_LOCK:
            if _ACTIVE_BACKENDS.get(self._device_key) is self:
                del _ACTIVE_BACKENDS[self._device_key]


@dataclass
class _AsyncSlot:
    command: Any
    signal: Any
    cuda_mapping: Any
    descriptor: dict[str, int]
    ticket: Any = None
    queue: Any = None


class CeTicket:
    """A batch whose signal storage is retired after CUDA passes its wait."""

    def __init__(
        self,
        backend: Any,
        slot: int,
        native: Any,
        queue: Any,
        generation: int,
        deadline: float,
        layer_idx: int | None,
    ) -> None:
        self._backend = backend
        self._slot = slot
        self._native = native
        self._queue = queue
        self.generation = generation
        self.deadline = deadline
        self.layer_idx = layer_idx
        self.metrics: dict[str, Any] = {}
        self._retired = False

    def query(self) -> bool:
        if self._retired:
            return True
        self._backend._check_open()
        try:
            state = self._native.query()
        except BaseException as error:
            self._backend._fail_async(f"Completion query failed: {error}")
            raise
        if state["retired"]:
            self.metrics = dict(state.get("metrics", {}))
            self._retired = True
            # A ticket may outlive the backend; never read freed signal memory.
            self._native = self._queue = None
            self._backend._update_watchdog()
            return True
        if time.monotonic() >= self.deadline:
            message = (
                f"CE deadline exceeded: generation={self.generation}, "
                f"layer={self.layer_idx}, slot={self._slot}, "
                f"gate={state.get('gate')}, done={state.get('done')}, "
                f"raw_done={state['raw_done']}, retired={state['retired']}"
            )
            self._backend._fail_async(message)
            raise TimeoutError(message)
        return False


class CePipelineAsyncBackend(CePipelineBackend):
    """Stage-two fixed-slot CE submission with CUDA stream memory operations.

    Callers must order source writes and destination reuse on ``load_stream``;
    recording a ready event after enqueue makes completion visible to CUDA
    consumers. close() requires the caller's final consumer/D2H events. Like the
    interop backend, this owns one producer thread and requires process-level
    supervision for CUDA/driver calls that can themselves stop responding.
    """

    def __init__(
        self,
        *args: Any,
        pool_depth: int = 3,
        close_timeout_s: float = 5.0,
        **kwargs: Any,
    ) -> None:
        if not 1 <= _positive_int(pool_depth, "pool_depth") < 65536:
            raise ValueError("pool_depth must be smaller than the GPFIFO ring")
        self._slots: list[_AsyncSlot] = []
        self._streams: dict[int, Any] = {}
        self._closing = False
        self._operation_deadline: float | None = None
        self._operation_detail = ""
        self._execution_deadline: float | None = None
        self._watchdog_state: tuple[float | None, str] | None = None
        name = "_runkv_ce_watchdog"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, Path(__file__).with_name("runkv_ce_watchdog.py")
            )
            if spec is None or spec.loader is None:
                raise CeInteropError("Cannot load CE worker watchdog")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        self._watchdog = sys.modules[name].CeWorkerWatchdog(close_timeout_s)
        self.close_timeout_s = close_timeout_s
        # Cold CUDA/NVK initialization is distinct from a per-batch deadline.
        # A deliberately short batch timeout must still permit initialization.
        init_timeout = max(30.0, kwargs.get("timeout_s", 5.0))
        try:
            self._watchdog.update(time.monotonic() + init_timeout, "CE initialization")
            super().__init__(*args, **kwargs)
        except BaseException:
            self._watchdog.close()
            raise
        try:
            if pool_depth >= self._fifo.entries:
                raise ValueError("The slot pool must leave one GPFIFO entry unused")
            for index in range(pool_depth):
                command = (
                    self._command
                    if index == 0
                    else self._iface.alloc(self._descriptor["cmd_capacity"], host=True)
                )
                signal = (
                    self._signal
                    if index == 0
                    else self._iface.alloc(mmap.PAGESIZE, host=True)
                )
                # Keep partially initialized resources alive on failure too.
                self._initializing_slot = (command, signal)
                ctypes.memset(signal.host.addr, 0, mmap.PAGESIZE)
                mapping = self._native.register_cuda_host(
                    signal.host.addr, mmap.PAGESIZE, self.device, [signal]
                )
                descriptor = dict(self._descriptor)
                descriptor.update(
                    cmd_cpu=command.host.addr,
                    cmd_gpu=command.buf,
                    signal_cpu=signal.host.addr,
                    signal_gpu=signal.buf,
                )
                self._slots.append(_AsyncSlot(command, signal, mapping, descriptor))
                self._initializing_slot = None
        except BaseException:
            self._quarantine()
            raise
        self.diagnostics.update(
            stage="async_initialized",
            pool_depth=pool_depth,
            watchdog="independent_process",
            close_timeout_s=close_timeout_s,
        )
        self._update_watchdog()

    def _update_watchdog(self) -> None:
        deadlines = [
            (
                s.ticket.deadline,
                f"generation={s.ticket.generation}, slot={i}, "
                f"layer={s.ticket.layer_idx}",
            )
            for i, s in enumerate(self._slots)
            if s.ticket is not None and not s.ticket._retired
        ]
        if self._operation_deadline is not None:
            deadlines.append((self._operation_deadline, self._operation_detail))
        if getattr(self, "_execution_deadline", None) is not None:
            deadlines.append((self._execution_deadline, "CE model execution"))
        deadline, detail = min(deadlines) if deadlines else (None, "idle")
        state = (deadline, detail)
        if state != self._watchdog_state:
            self._watchdog.update(deadline, detail)
            self._watchdog_state = state
        else:
            self._watchdog.check()

    def _arm_operation(self, detail: str, timeout_s: float | None = None) -> None:
        self._operation_deadline = time.monotonic() + (
            self.timeout_s if timeout_s is None else timeout_s
        )
        self._operation_detail = detail
        self._update_watchdog()

    def _finish_operation(self) -> None:
        self._operation_deadline = None
        self._update_watchdog()

    @contextlib.contextmanager
    def execution_scope(self):
        """Supervise forward calls even when every H2D batch is empty."""
        self._check_open()
        self._execution_deadline = time.monotonic() + self.timeout_s
        self._update_watchdog()
        yield
        # Exceptions leave supervision armed until the runner drains/closes.
        self._execution_deadline = None
        self._update_watchdog()

    def register_host_storage(self, tensor: Any) -> HostRegistration:
        self._check_open()
        self._arm_operation("register host storage")
        try:
            return super().register_host_storage(tensor)
        finally:
            if not self._poisoned:
                self._finish_operation()

    def allocate_staging(self, nbytes: int) -> SharedStaging:
        self._check_open()
        self._arm_operation("allocate shared staging")
        try:
            return super().allocate_staging(nbytes)
        finally:
            if not self._poisoned:
                self._finish_operation()

    def copy_sync(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise CeInteropError("Use enqueue() with the async backend")

    def _fail_async(self, message: str) -> None:
        self.diagnostics["failure"] = message
        for slot in self._slots:
            if slot.queue is not None:
                slot.queue.poison(message)
        self._quarantine()
        self._operation_deadline = time.monotonic()
        self._operation_detail = message
        self._update_watchdog()

    def reap_completed(self) -> int:
        self._check_open()
        reaped = 0
        for slot in self._slots:
            if slot.ticket is not None and slot.ticket.query():
                slot.ticket = slot.queue = None
                reaped += 1
        self._update_watchdog()
        return reaped

    def wait_event(self, event: Any, *, timeout_s: float | None = None) -> None:
        self._check_open()
        timeout = self.timeout_s if timeout_s is None else timeout_s
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")
        deadline = time.monotonic() + timeout
        # Per-layer feedback often observes already completed events. The
        # enclosing forward deadline already supervises their CUDA queries if
        # it expires no later than this wait. Avoid rebuilding/publishing the
        # same watchdog state twice for every such event. Shorter waits and
        # calls outside execution_scope still arm their own operation.
        execution_deadline = getattr(self, "_execution_deadline", None)
        own_deadline = execution_deadline is None or execution_deadline > deadline
        if own_deadline:
            self._arm_operation("CUDA feedback/last-use event", timeout)
        while True:
            self.reap_completed()
            try:
                if event.query():
                    if own_deadline:
                        self._finish_operation()
                    return
            except BaseException as error:
                self._fail_async(f"CUDA event query failed: {error}")
                raise
            if time.monotonic() >= deadline:
                message = "CUDA last-use/feedback event exceeded the CE wait deadline"
                self._fail_async(message)
                raise TimeoutError(message)
            time.sleep(0.0001)

    def enqueue(
        self,
        src: HostRegistration,
        dst: SharedStaging,
        ranges: Sequence[tuple[int, int, int]],
        load_stream: Any,
        *,
        layer_idx: int | None = None,
    ) -> CeTicket | None:
        self._check_open()
        if self._closing:
            raise CeInteropError("The CE backend is closing")
        if src._backend is not self or dst._backend is not self:
            raise ValueError("Memory handles belong to a different backend")
        if load_stream.device.index != self.device:
            raise ValueError("load_stream belongs to a different CUDA device")
        copies = validate_copy_ranges(ranges, src.nbytes, dst.nbytes, self.max_copies)
        if not copies:
            return None
        self.reap_completed()
        free = next((i for i, s in enumerate(self._slots) if s.ticket is None), None)
        if free is None:
            oldest = min((s.ticket for s in self._slots), key=lambda t: t.generation)
            while not oldest.query():
                time.sleep(0.0001)
            self.reap_completed()
            free = next(i for i, s in enumerate(self._slots) if s.ticket is None)
        # Both CUDA and HOST waits use cyclic >=. Reset only after full drain,
        # before leaving the unambiguous half of the 32-bit sequence space.
        if self._sequence >= 0x7FFFFFFE:
            for entry in self._slots:
                if entry.ticket is not None:
                    while not entry.ticket.query():
                        time.sleep(0.0001)
            self.reap_completed()
            for entry in self._slots:
                ctypes.memset(entry.signal.host.addr, 0, mmap.PAGESIZE)
            self._sequence = 0
        slot = self._slots[free]
        self._arm_operation(
            f"enqueue generation={self._sequence + 1}, layer={layer_idx}"
        )
        try:
            queue = self._native.AsyncCeQueue(
                slot.descriptor,
                [(src.raw_address, src.nbytes)],
                [(dst.raw_address, dst.nbytes)],
                [self, src, dst, dst._allocation, slot.cuda_mapping],
                self.device,
            )
        except BaseException:
            # Constructor validation has not scheduled any CUDA/raw work.
            self._finish_operation()
            raise
        slot.queue = queue
        generation = self._sequence + 1
        submitted = time.monotonic()
        try:
            native_ticket = self._native.enqueue_async(
                queue,
                [src.raw_address + s for s, _, _ in copies],
                [dst.raw_address + d for _, d, _ in copies],
                [n for _, _, n in copies],
                load_stream.cuda_stream,
                generation,
                slot.cuda_mapping.device_address + 48,
                slot.cuda_mapping.device_address + 32,
            )
        except BaseException:
            if queue.poisoned:
                self._fail_async(
                    f"Partial submission failed for generation {generation}"
                )
            else:
                slot.queue = None
                self._finish_operation()
            raise
        self._sequence = generation
        ticket = CeTicket(
            self,
            free,
            native_ticket,
            queue,
            generation,
            submitted + self.timeout_s,
            layer_idx,
        )
        slot.ticket = ticket
        self._streams[load_stream.cuda_stream] = load_stream
        self.diagnostics.update(stage="async_submitted", generation=generation)
        self._finish_operation()
        return ticket

    def close(
        self,
        *,
        last_use_events: Sequence[Any],
        last_use_streams: Sequence[Any] = (),
        timeout_s: float | None = None,
        release_views: Any = None,
        worker_failed: bool = False,
    ) -> None:
        if self._closed:
            return
        self._check_open()
        timeout = self.close_timeout_s if timeout_s is None else timeout_s
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self._closing = True
        self._execution_deadline = None
        deadline = time.monotonic() + timeout
        self._arm_operation("CE close", timeout)
        try:
            tails = list(last_use_events)
            # Also cover events/throttle enqueued after our stream-memory wait.
            streams = dict(self._streams)
            streams.update((stream.cuda_stream, stream) for stream in last_use_streams)
            for stream in streams.values():
                event = self._torch.cuda.Event()
                event.record(stream)
                tails.append(event)
            while True:
                self.reap_completed()
                if all(s.ticket is None for s in self._slots) and all(
                    e.query() for e in tails
                ):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("CE close exceeded its drain deadline")
                time.sleep(0.0001)
            for slot in self._slots:
                slot.cuda_mapping.close()
            for staging in self._staging:
                self._release_mapping(staging._mapping)
                staging._allocation.close()
            self._staging.clear()
            for source in self._hosts.values():
                self._release_mapping(source.mapping)
            self._hosts.clear()
            for slot in self._slots:
                self._release_mapping(slot.command, owned_host=True)
                self._release_mapping(slot.signal, owned_host=True)
            self._slots.clear()
            self._command = self._signal = None
            self._release_notifier_view()
            if release_views is not None:
                # Dropping the runner's final CUDA tensor views can invoke VMM
                # owner destruction and driver calls. Keep supervision active.
                release_views()
        except BaseException as error:
            self._fail_async(f"Close failed: {error}")
            raise
        self._closed = True
        if worker_failed:
            # An exception traceback may still own tensor views after the
            # runner drops its bindings. Keep their eventual driver cleanup
            # bounded, and prevent this failed worker from acquiring the FIFO
            # again. The enclosing worker must exit after reporting the error.
            self.diagnostics["stage"] = "failed_worker_drained"
            self._watchdog.update(
                time.monotonic() + timeout, "CE worker failed; awaiting process exit"
            )
            _FAILED_BACKENDS.append(self)
            return
        self.diagnostics["stage"] = "closed"
        self._watchdog.close()
        with _NVK_RESOURCE_LOCK:
            if _ACTIVE_BACKENDS.get(self._device_key) is self:
                del _ACTIVE_BACKENDS[self._device_key]
