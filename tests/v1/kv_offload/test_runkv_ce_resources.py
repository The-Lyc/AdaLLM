# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only lifecycle regressions for the stage-one CE interop backend.

Run directly, or use pytest --noconftest, without loading GPU-dependent conftest.
These mocks do not establish CUDA/NVK interoperability; use the GPU probe for it.
"""

import ctypes
import gc
import importlib.util
import os
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_PATH = Path(__file__).resolve().parents[3] / "vllm/v1/worker/runkv_ce_pipeline.py"
_SPEC = importlib.util.spec_from_file_location("_ce_resource_test_backend", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
backend_module = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = backend_module
_SPEC.loader.exec_module(backend_module)


class FakeAllocation:
    def __init__(self):
        self.closed = False
        self.fd = None

    def export_fd(self):
        self.fd = os.open(os.devnull, os.O_RDONLY)
        return self.fd

    def close(self):
        self.closed = True


class FakeHostStorage:
    def __init__(self, base=0x7B18D2000000, size=1_071_382_528):
        self.base = base
        self.size = size

    def data_ptr(self):
        return self.base

    def nbytes(self):
        return self.size


class FakeHostTensor:
    device = SimpleNamespace(type="cpu")

    def __init__(self, owner, offset=0, nbytes=4096):
        self.owner = owner
        self.offset = offset
        self.size = nbytes

    def is_pinned(self):
        return True

    def is_contiguous(self):
        return True

    def untyped_storage(self):
        return self.owner

    def data_ptr(self):
        return self.owner.base + self.offset

    def numel(self):
        return self.size

    def element_size(self):
        return 1


class LegacyDriverError(RuntimeError):
    # Model Python 3.10, where BaseException does not implement add_note.
    add_note = None


class TestCeResources(unittest.TestCase):
    def setUp(self):
        self.uuid = bytes(range(16))
        self.trace = []
        self.allocations = []
        self.import_type = 1
        self.probe_count = 0
        self.notifier_mappings = []
        self.host_operations = []
        self.host_failure = None
        case = self

        class FakeIface:
            gpus_info = [SimpleNamespace(gpu_id=256)]
            host_object_enumerator = 1024

            def __init__(self, device, index):
                case.probe_count += 1
                self.root = 1

            def rm_control(self, root, command, params):
                if command == 10:
                    return SimpleNamespace(gpuUuid=case.uuid)
                if command == 20:
                    return SimpleNamespace(
                        deviceInstance=1, gpuInstanceId=0xFFFFFFFF, maxObjects=1
                    )
                if command == 30:
                    params.objectTypes[0] = case.import_type
                    return params
                raise AssertionError(f"unexpected RM command {command}")

            def alloc(self, size, **kwargs):
                memory = ctypes.create_string_buffer(size)
                address = ctypes.addressof(memory)
                return SimpleNamespace(
                    buf=address,
                    host=SimpleNamespace(addr=address),
                    meta=SimpleNamespace(length=size, hMemory=123),
                    owner=memory,
                )

            def _gpu_map_to_cpu(self, handle, length, **kwargs):
                case.notifier_mappings.append((handle, length, kwargs))
                return 0x2000 if handle == 456 else 0x1000

            def uvm(self, command, params):
                case.host_operations.append(("uvm", command, params))
                if command == 41 and case.host_failure == "range":
                    raise RuntimeError("external range failed")

            def _gpu_uvm_map(self, base, size, handle, **kwargs):
                case.host_operations.append(("map", base, size, handle, kwargs))
                if case.host_failure == "map":
                    raise RuntimeError("external mapping failed")
                if case.host_failure == "legacy":
                    raise LegacyDriverError("legacy external mapping failed")
                return SimpleNamespace(
                    buf=base,
                    host=SimpleNamespace(addr=base),
                    meta=SimpleNamespace(length=size, hMemory=handle),
                )

        iface = object.__new__(FakeIface)
        iface.root = 1
        iface.fd_dev = 11
        iface.fd_ctl = 12
        iface.gpu_instance = 1
        iface.gpu_uuid = SimpleNamespace(uuid=self.uuid)
        fifo_memory = iface.alloc(4096)
        fifo = SimpleNamespace(
            ring=fifo_memory,
            gpput=fifo_memory,
            doorbell=fifo_memory,
            put_value=fifo_memory,
            entries=65536,
            token=1,
            notifier=fifo_memory,
        )
        dedicated_memory = iface.alloc(4096)
        dedicated_memory.meta.hMemory = 456
        self.legacy_fifo = fifo
        self.dedicated_fifo = SimpleNamespace(
            ring=dedicated_memory,
            gpput=dedicated_memory,
            doorbell=dedicated_memory,
            put_value=dedicated_memory,
            entries=32768,
            token=77,
            notifier=dedicated_memory,
        )
        nv = SimpleNamespace(
            AmpereAControlGPFifo=SimpleNamespace(
                GPGet=SimpleNamespace(offset=0x88),
                GPPut=SimpleNamespace(offset=0x8C),
            ),
            NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID=10,
            NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID_FLAGS_FORMAT_BINARY=2,
            NV0000_CTRL_GPU_GET_UUID_FROM_GPU_ID_PARAMS=SimpleNamespace,
            NV0000_CTRL_CMD_OS_UNIX_GET_EXPORT_OBJECT_INFO=20,
            NV0000_CTRL_OS_UNIX_GET_EXPORT_OBJECT_INFO_PARAMS=SimpleNamespace,
            NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECTS_FROM_FD=30,
            NV0000_CTRL_OS_UNIX_IMPORT_OBJECTS_FROM_FD_PARAMS=(
                lambda **kwargs: SimpleNamespace(objects=[0], objectTypes=[0], **kwargs)
            ),
            NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT_TYPE_NONE=0,
            NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT_TYPE_VIDMEM=1,
            nv_ioctl_nvos02_parameters_with_fd=SimpleNamespace,
            NVOS02_PARAMETERS=lambda **kwargs: SimpleNamespace(status=0, **kwargs),
            NV01_MEMORY_SYSTEM_OS_DESCRIPTOR=0x71,
            NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS=1,
            NVOS02_FLAGS_COHERENCY_CACHED=2,
            NVOS02_FLAGS_MAPPING_NO_MAP=1,
            NV_ESC_RM_ALLOC_MEMORY=40,
            UVM_CREATE_EXTERNAL_RANGE=41,
            UVM_CREATE_EXTERNAL_RANGE_PARAMS=SimpleNamespace,
            UVM_FREE=42,
            UVM_FREE_PARAMS=SimpleNamespace,
            NV_ESC_RM_FREE=43,
            NVOS00_PARAMETERS=lambda **kwargs: SimpleNamespace(status=0, **kwargs),
        )

        def ioctl(fd, command, params):
            self.host_operations.append(("ioctl", fd, command, params))
            if command == nv.NV_ESC_RM_ALLOC_MEMORY:
                if self.host_failure == "ioctl":
                    raise OSError("descriptor ioctl failed")
                if self.host_failure == "status":
                    params.params.status = 81
            elif command != nv.NV_ESC_RM_FREE:
                raise AssertionError(f"unexpected ioctl command {command}")

        self.nvk = SimpleNamespace(
            FileIOInterface=SimpleNamespace(munmap=Mock()),
            NVKIface=FakeIface,
            nv_gpu=nv,
            nv_iowr=ioctl,
            get_error_str=lambda status: f"NV_ERR_NO_MEMORY ({status})",
            Device={
                "NV:0": SimpleNamespace(iface=iface, nvdevice=2, fifos={"COPY:0": fifo})
            },
        )

        def allocate(*args):
            allocation = FakeAllocation()
            self.allocations.append(allocation)
            return allocation

        self.native = SimpleNamespace(
            cuda_device_uuid=lambda device: self.uuid, allocate_staging=allocate
        )
        self.torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                synchronize=Mock(side_effect=lambda device: self.trace.append("drain")),
            )
        )
        self.patches = [
            patch.dict(backend_module._PROCESS_NVK_PROBES, clear=True),
            patch.dict(backend_module._ACTIVE_BACKENDS, clear=True),
            patch.object(backend_module, "_FAILED_BACKENDS", []),
            patch.object(backend_module, "_load_pinned_nvk", return_value=self.nvk),
            patch.object(
                backend_module,
                "_dedicated_copy_fifo",
                return_value=(
                    self.dedicated_fifo,
                    SimpleNamespace(metadata={"engine_type": 11}),
                ),
            ),
            patch.object(
                backend_module.importlib,
                "import_module",
                side_effect=lambda name: {"torch": self.torch, "runkv_ce": self.native}[
                    name
                ],
            ),
            patch.object(backend_module.platform, "system", return_value="Linux"),
            patch.object(backend_module.platform, "machine", return_value="x86_64"),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def make_backend(self, device=0):
        backend = backend_module.CePipelineBackend(
            device, tinygrad_path="unused", max_copies=4
        )
        backend._release_mapping = Mock(
            side_effect=lambda *args, **kwargs: self.trace.append("release")
        )
        return backend

    def test_first_probe_survives_closed_backend_collection(self):
        first = self.make_backend()
        probe = backend_module._PROCESS_NVK_PROBES[self.nvk.NVKIface]
        probe_ref = weakref.ref(probe)
        del probe
        first.close()
        del first
        gc.collect()
        self.assertIsNotNone(probe_ref())
        second = self.make_backend()
        self.assertEqual(self.probe_count, 1)
        self.assertIs(
            backend_module._PROCESS_NVK_PROBES[self.nvk.NVKIface], probe_ref()
        )
        second.close()

    def test_descriptors_and_error_notifier_use_dedicated_copy_channel(self):
        backend = self.make_backend()
        fifo = self.dedicated_fifo
        self.assertIs(backend._fifo, fifo)
        self.assertIsNot(backend._fifo, self.legacy_fifo)
        for field, member in (
            ("ring_cpu", "ring"),
            ("gpput_cpu", "gpput"),
            ("doorbell_cpu", "doorbell"),
            ("put_cpu", "put_value"),
        ):
            self.assertEqual(
                backend._descriptor[field], getattr(fifo, member).host.addr
            )
            self.assertNotEqual(
                backend._descriptor[field], getattr(self.legacy_fifo, member).host.addr
            )
        self.assertEqual(backend._descriptor["gpget_cpu"], fifo.gpput.host.addr - 4)
        self.assertEqual(backend._descriptor["entries"], 32768)
        self.assertEqual(backend._descriptor["token"], 77)
        self.assertEqual(self.notifier_mappings, [(456, 4096, {"system": True})])
        self.assertEqual(backend._notifier_cpu, (0x2000, 4096))
        self.assertEqual(backend._descriptor["notifier_status_cpu"], 0x2000 + 14)
        self.assertEqual(backend._descriptor["notifier_info32_cpu"], 0x2000 + 8)
        backend.close()

    def test_same_gpu_rejected_until_successful_close(self):
        first = self.make_backend()
        # UUID ownership also covers different ordinals resolving to one GPU.
        with self.assertRaisesRegex(backend_module.CeInteropError, "already owns"):
            self.make_backend(device=1)
        self.assertIs(backend_module._ACTIVE_BACKENDS[self.uuid], first)
        first.close()
        second = self.make_backend()
        second.close()
        self.assertNotIn(self.uuid, backend_module._ACTIVE_BACKENDS)

    def test_close_drains_all_streams_before_unmapping(self):
        backend = self.make_backend()
        backend.close()
        self.torch.cuda.synchronize.assert_called_once_with(0)
        self.assertEqual(self.trace, ["drain", "release", "release"])
        backend.close()
        self.torch.cuda.synchronize.assert_called_once()

    def test_failed_drain_keeps_fifo_lease_and_resources(self):
        backend = self.make_backend()
        self.torch.cuda.synchronize.side_effect = RuntimeError("context drain failed")
        with self.assertRaisesRegex(RuntimeError, "context drain failed"):
            backend.close()
        backend._release_mapping.assert_not_called()
        self.assertTrue(backend._poisoned)
        self.assertIs(backend_module._ACTIVE_BACKENDS[self.uuid], backend)
        with self.assertRaisesRegex(backend_module.CeInteropError, "already owns"):
            self.make_backend()

    def test_non_vidmem_import_retains_allocation_and_poisoned_backend(self):
        backend = self.make_backend()
        self.import_type = 2  # A successful SYSMEM import owns an RM handle too.
        with self.assertRaisesRegex(backend_module.CeInteropError, "rm_import failed"):
            backend.allocate_staging(4096)
        allocation = self.allocations[0]
        self.assertFalse(allocation.closed)
        self.assertIs(backend._failed_allocation, allocation)
        self.assertTrue(backend._poisoned)
        with self.assertRaises(OSError):
            os.fstat(allocation.fd)
        with self.assertRaisesRegex(backend_module.CeInteropError, "retains resources"):
            backend.close()

    def test_missing_import_object_closes_unshared_allocation(self):
        backend = self.make_backend()
        self.import_type = 0
        with self.assertRaises(backend_module.CeInteropError):
            backend.allocate_staging(4096)
        self.assertTrue(self.allocations[0].closed)
        self.assertFalse(backend._poisoned)
        backend.close()

    def test_large_host_storage_uses_only_descriptor_and_uvm_mapping(self):
        backend = self.make_backend()
        owner = FakeHostStorage()
        with patch.object(
            backend._iface, "alloc", side_effect=AssertionError("generic RM map")
        ):
            registration = backend.register_host_storage(
                FakeHostTensor(owner, offset=4096)
            )
        ioctl, create_range, mapping = self.host_operations
        self.assertEqual(ioctl[:3], ("ioctl", 11, 40))
        self.assertEqual(ioctl[3].fd, -1)
        self.assertEqual(
            vars(ioctl[3].params),
            {
                "status": 0,
                "hRoot": 1,
                "hObjectParent": 2,
                "hObjectNew": 1025,
                "hClass": 0x71,
                "flags": (1 << 4) | (2 << 12) | (1 << 30),
                "pMemory": owner.base,
                "limit": owner.size - 1,
            },
        )
        self.assertEqual(create_range[:2], ("uvm", 41))
        self.assertEqual(
            vars(create_range[2]), {"base": owner.base, "length": owner.size}
        )
        self.assertEqual(
            mapping,
            (
                "map",
                owner.base,
                owner.size,
                1025,
                {"create_range": False, "has_cpu_mapping": True},
            ),
        )
        self.assertEqual(registration.raw_address, owner.base + 4096)
        self.assertEqual(registration.nbytes, 4096)
        self.assertIs(registration._storage.owner, owner)

        # Exercise real release as well: unmap the UVM alias before freeing its
        # descriptor, and never munmap pages owned by the pinned allocator.
        release_mapping = backend_module.CePipelineBackend._release_mapping
        backend._release_mapping = release_mapping.__get__(backend)
        backend.close()
        free_range, free_object = self.host_operations[3:5]
        self.assertEqual(free_range[:2], ("uvm", 42))
        self.assertEqual(
            vars(free_range[2]), {"base": owner.base, "length": owner.size}
        )
        self.assertEqual(free_object[:3], ("ioctl", 12, 43))
        self.assertEqual(free_object[3].hObjectOld, 1025)
        self.assertNotIn(
            owner.base,
            [call.args[0] for call in self.nvk.FileIOInterface.munmap.call_args_list],
        )

    def test_host_views_reuse_mapping_and_retain_owner_until_close(self):
        backend = self.make_backend()
        owner = FakeHostStorage()
        owner_ref = weakref.ref(owner)
        first = backend.register_host_storage(FakeHostTensor(owner))
        second = backend.register_host_storage(
            FakeHostTensor(owner, offset=8192, nbytes=16384)
        )
        self.assertIs(first._storage, second._storage)
        self.assertEqual(len(self.host_operations), 3)
        self.assertEqual(second.raw_address, owner.base + 8192)
        self.assertEqual(second.nbytes, 16384)
        del owner, first, second
        gc.collect()
        self.assertIsNotNone(owner_ref())
        backend.close()
        gc.collect()
        self.assertIsNone(owner_ref())

    def check_failed_host_registration(self, stage, error_type, message):
        backend = self.make_backend()
        # An earlier successful registration must also remain pinned when a
        # later registration has an uncertain, partially created mapping.
        previous = FakeHostStorage(base=0x700000000000)
        previous_ref = weakref.ref(previous)
        backend.register_host_storage(FakeHostTensor(previous))
        previous_mapping = backend._hosts[(previous.base, previous.size)].mapping
        owner = FakeHostStorage()
        owner_ref = weakref.ref(owner)
        self.host_failure = stage
        with self.assertRaisesRegex(error_type, message) as raised:
            backend.register_host_storage(FakeHostTensor(owner))
        self.assertTrue(backend._poisoned)
        self.assertIs(backend._failed_host_owner, owner)
        self.assertEqual(len(backend._hosts), 1)
        self.assertIs(next(iter(backend._hosts.values())).mapping, previous_mapping)
        self.assertIn(backend, backend_module._FAILED_BACKENDS)
        self.assertIs(backend_module._ACTIVE_BACKENDS[self.uuid], backend)
        diagnostic = backend.diagnostics["host_registration_error"]
        self.assertIn("address=0x7b18d2000000, nbytes=1071382528", diagnostic)
        self.assertIn("registered_storages=1, registered_bytes=1071382528", diagnostic)
        if callable(getattr(raised.exception, "add_note", None)):
            self.assertEqual(raised.exception.__notes__, [diagnostic])
        operation_count = len(self.host_operations)
        with self.assertRaisesRegex(backend_module.CeInteropError, "closed or failed"):
            backend.register_host_storage(FakeHostTensor(owner))
        with self.assertRaisesRegex(backend_module.CeInteropError, "retains resources"):
            backend.close()
        self.assertEqual(len(self.host_operations), operation_count)
        backend._release_mapping.assert_not_called()
        del owner, previous, backend, raised
        gc.collect()
        self.assertIsNotNone(owner_ref())
        self.assertIsNotNone(previous_ref())

    def test_host_descriptor_ioctl_failure_quarantines_resources(self):
        self.check_failed_host_registration("ioctl", OSError, "descriptor ioctl")

    def test_host_descriptor_status_failure_quarantines_resources(self):
        self.check_failed_host_registration(
            "status", backend_module.CeInteropError, "NV_ERR_NO_MEMORY"
        )

    def test_host_external_range_failure_quarantines_resources(self):
        self.check_failed_host_registration("range", RuntimeError, "external range")

    def test_host_uvm_map_failure_quarantines_resources(self):
        self.check_failed_host_registration("map", RuntimeError, "external mapping")

    def test_host_failure_without_exception_notes_preserves_driver_error(self):
        self.check_failed_host_registration("legacy", LegacyDriverError, "legacy")


if __name__ == "__main__":
    unittest.main()
