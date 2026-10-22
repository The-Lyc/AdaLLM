# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for COPY-engine selection and process-owned channel lifetime."""

import ctypes
import gc
import importlib.util
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_PATH = Path(__file__).resolve().parents[3] / "vllm/v1/worker/runkv_ce_channel.py"
_SPEC = importlib.util.spec_from_file_location("_ce_channel_test_adapter", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
channel_module = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = channel_module
_SPEC.loader.exec_module(channel_module)


class FakeIface:
    def __init__(self, caps=None, engines=None):
        self.caps = caps or {}
        self.engines = list(self.caps) if engines is None else engines
        self.queried = []
        self.engine_count = len(self.engines)

    def rm_control(self, subdevice, command, params):
        if command == 1:
            return SimpleNamespace(
                engineCount=self.engine_count, engineList=self.engines
            )
        if command == 2:
            self.queried.append(params.ceEngineType)
            return SimpleNamespace(capsTbl=self.caps[params.ceEngineType])
        raise AssertionError(f"Unexpected control command {command}")


def fake_nv():
    return SimpleNamespace(
        NV2080_CTRL_CMD_GPU_GET_ENGINES_V2=1,
        NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS=SimpleNamespace,
        NV2080_CTRL_CMD_CE_GET_CAPS_V2=2,
        NV2080_CTRL_CE_GET_CAPS_V2_PARAMS=SimpleNamespace,
        NV2080_ENGINE_TYPE_IS_COPY=lambda engine: 9 <= engine <= 18,
    )


def fake_device(iface=None):
    return SimpleNamespace(iface=iface or FakeIface(), subdevice=100, fifos={})


class TestCopyEngineSelection(unittest.TestCase):
    def test_excludes_graphics_and_engines_without_async_sysmem_support(self):
        # Enhanced-read alone does not imply SYSMEM support. A decompression
        # engine cannot be used for these ordinary asynchronous copies.
        iface = FakeIface(
            {9: (0x25, 0), 10: (0x04, 0), 11: (0x24, 0x08), 12: (0x20, 0)},
            engines=[0, 9, 10, 11, 12],
        )
        engine, caps = channel_module._select_copy_engine(fake_device(iface), fake_nv())
        self.assertEqual(engine, 12)
        self.assertEqual(iface.queried, [9, 10, 11, 12])
        self.assertEqual([item["eligible"] for item in caps], [False] * 3 + [True])

    def test_prefers_enhanced_sysmem_reads_over_lower_engine_ordinal(self):
        iface = FakeIface({9: (0x20, 0), 11: (0x24, 0), 12: (0x20, 0)})
        engine, _ = channel_module._select_copy_engine(fake_device(iface), fake_nv())
        self.assertEqual(engine, 11)

    def test_selects_stable_lowest_ordinal_when_capabilities_match(self):
        iface = FakeIface({12: (0x20, 0), 11: (0x20, 0)})
        engine, _ = channel_module._select_copy_engine(fake_device(iface), fake_nv())
        self.assertEqual(engine, 11)

    def test_rejects_when_only_grce_or_unsupported_engines_exist(self):
        for caps in ({}, {9: (0x21, 0)}, {9: (0x04, 0)}, {9: (0x20, 0x08)}):
            with (
                self.subTest(caps=caps),
                self.assertRaisesRegex(RuntimeError, "No asynchronous COPY engine"),
            ):
                channel_module._select_copy_engine(
                    fake_device(FakeIface(caps)), fake_nv()
                )

    def test_rejects_invalid_engine_count_before_capability_queries(self):
        for count in (-1, 2):
            iface = FakeIface({9: (0x20, 0)})
            iface.engine_count = count
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(RuntimeError, "invalid engine count"),
            ):
                channel_module._select_copy_engine(fake_device(iface), fake_nv())
            self.assertEqual(iface.queried, [])

    def test_capability_query_failure_does_not_silently_fall_back(self):
        iface = FakeIface({9: (0x20, 0)}, engines=[9, 11])
        with self.assertRaises(KeyError):
            channel_module._select_copy_engine(fake_device(iface), fake_nv())

    def test_explicit_copy_object_engine_abi_is_two_u32_words(self):
        params = channel_module._CopyAllocationParameters(version=1, engineType=11)
        self.assertEqual(ctypes.sizeof(params), 8)
        self.assertEqual(bytes(params), b"\x01\x00\x00\x00\x0b\x00\x00\x00")


class TestCopyChannelOwnership(unittest.TestCase):
    def setUp(self):
        self.cache = patch.dict(channel_module._CHANNELS, clear=True)
        self.cache.start()
        self.addCleanup(self.cache.stop)
        self.ops = SimpleNamespace(NVKIface=FakeIface)
        self.importer = patch.object(
            channel_module.importlib, "import_module", return_value=self.ops
        )
        self.importer.start()
        self.addCleanup(self.importer.stop)

    def test_reuses_fifo_and_owner_without_reinitializing(self):
        device = fake_device()
        fifo = object()

        def initialize(ops, owner, fifos):
            self.assertIs(ops, self.ops)
            owner.fifo = fifo

        with patch.object(
            channel_module, "_initialize_copy_fifo", side_effect=initialize
        ) as init:
            first = channel_module.create_copy_fifo(device)
            second = channel_module.create_copy_fifo(device)
        self.assertIs(first[0], fifo)
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])
        self.assertIs(first[1].device, device)
        self.assertEqual(init.call_count, 1)

    def test_separate_devices_have_separate_process_owned_channels(self):
        def initialize(ops, owner, fifos):
            owner.fifo = object()

        with patch.object(
            channel_module, "_initialize_copy_fifo", side_effect=initialize
        ):
            first = channel_module.create_copy_fifo(fake_device())
            second = channel_module.create_copy_fifo(fake_device())
        self.assertIsNot(first[0], second[0])
        self.assertIsNot(first[1], second[1])
        self.assertEqual(len(channel_module._CHANNELS), 2)

    def test_failure_retains_partial_owner_and_temporary_submission_traceback(self):
        class Resource:
            pass

        device = fake_device()
        references = []

        def initialize(ops, owner, fifos):
            owner.channel_group = 71
            owner.resources.append(Resource())
            # Model tinygrad's local command storage during _submit_cmds wait.
            temporary_command = Resource()
            references.append(weakref.ref(temporary_command))
            raise RuntimeError("initialization wait failed")

        with patch.object(
            channel_module, "_initialize_copy_fifo", side_effect=initialize
        ) as init:
            try:
                channel_module.create_copy_fifo(device)
            except RuntimeError as error:
                self.assertEqual(str(error), "initialization wait failed")
            else:
                self.fail("Initialization failure was not propagated")
            gc.collect()
            owner = channel_module._CHANNELS[id(device)]
            self.assertEqual(owner.channel_group, 71)
            self.assertEqual(len(owner.resources), 1)
            self.assertIsInstance(owner.failure, RuntimeError)
            self.assertIsNotNone(owner.failure.__traceback__)
            self.assertIsNotNone(references[0]())
            with self.assertRaisesRegex(RuntimeError, "resources are retained"):
                channel_module.create_copy_fifo(device)
        self.assertEqual(init.call_count, 1)
        self.assertIs(channel_module._CHANNELS[id(device)], owner)

    def test_rejects_non_nvk_before_caching_any_resources(self):
        with self.assertRaisesRegex(ValueError, "requires the NVK interface"):
            channel_module.create_copy_fifo(fake_device(object()))
        self.assertEqual(channel_module._CHANNELS, {})

    def test_rejects_queue_name_collision_without_replacing_fifo(self):
        device = fake_device()
        existing = object()
        device.fifos[channel_module._QUEUE_NAME] = existing
        with self.assertRaisesRegex(RuntimeError, "already in use"):
            channel_module.create_copy_fifo(device)
        self.assertIs(device.fifos[channel_module._QUEUE_NAME], existing)
        self.assertEqual(channel_module._CHANNELS, {})


class TestCopyChannelInitialization(unittest.TestCase):
    def test_tsg_fifo_and_copy_object_all_use_the_selected_engine(self):
        class Buffer:
            def __init__(self, device, size, dtype, *, opaque=None, **kwargs):
                self._buf = opaque.buf if opaque is not None else 0x1000
                self.meta = opaque.meta if opaque is not None else None

            def view(self, count, dtype, offset):
                return self

            def ensure_allocated(self):
                return self

        iface = FakeIface({9: (0x21, 0), 11: (0x20, 0)})
        iface.gpfifo_class, iface.dma_class = 200, 201
        allocations = []
        trace = []

        def rm_alloc(parent, cls, params=None):
            handle = 1000 + len(allocations)
            allocations.append((parent, cls, params, handle))
            trace.append(("allocate", cls))
            return handle

        def alloc(size, **kwargs):
            return SimpleNamespace(
                buf=0x100000, meta=SimpleNamespace(hMemory=300, length=size)
            )

        original_control = iface.rm_control

        def control(obj, command, params):
            trace.append(("control", command))
            if command == 3:
                return SimpleNamespace(workSubmitToken=85)
            if command == 4:
                self.assertEqual(obj, allocations[0][3])
                self.assertEqual(params.bEnable, 1)
                return params
            return original_control(obj, command, params)

        iface.rm_alloc, iface.alloc, iface.rm_control = rm_alloc, alloc, control
        iface.setup_gpfifo_vm = lambda channel: trace.append(("register", channel))
        device = fake_device(iface)
        device.nvdevice, device.vaspace, device.device = 500, 600, "NV:0"
        device.gpu_mmio = SimpleNamespace(addr=0x200000)
        device.pm_bufferize = []
        device._submit_cmds = Mock(side_effect=lambda *args: trace.append(("submit",)))
        nv = fake_nv()
        nv.KEPLER_CHANNEL_GROUP_A = 100
        nv.NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS = SimpleNamespace
        nv.NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS = SimpleNamespace
        nv.NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED = 0
        nv.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN = 3
        nv.NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS = SimpleNamespace
        nv.NVA06C_CTRL_CMD_GPFIFO_SCHEDULE = 4
        nv.NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS = SimpleNamespace
        nv.AmpereAControlGPFifo = SimpleNamespace(GPPut=SimpleNamespace(offset=0x8C))
        nv.NVC6C0_SET_OBJECT = 0
        ops = SimpleNamespace(
            nv_gpu=nv,
            Buffer=Buffer,
            BufferSpec=SimpleNamespace,
            GPFifo=SimpleNamespace,
            dtypes=SimpleNamespace(uint8=1, uint32=4, uint64=8),
            PatternMatcher=lambda bindings: bindings,
            UPat=lambda *args, **kwargs: object(),
            Ops=SimpleNamespace(PARAM=1),
            to_name=lambda *args: ":".join(args),
            nvm=lambda *args: args,
        )
        owner = channel_module.CopyChannelOwner(device)
        channel_module._initialize_copy_fifo(ops, owner, device.fifos)

        self.assertEqual([item[1] for item in allocations], [100, 200, 201])
        group, fifo, copy_object = allocations
        self.assertEqual([item[2].engineType for item in allocations], [11, 11, 11])
        self.assertEqual(group[0], device.nvdevice)
        self.assertEqual(group[2].hVASpace, device.vaspace)
        self.assertEqual(fifo[0], group[3])
        self.assertEqual(fifo[2].hContextShare, 0)
        self.assertEqual(copy_object[0], fifo[3])
        self.assertIsInstance(copy_object[2], channel_module._CopyAllocationParameters)
        self.assertEqual(copy_object[2].version, 1)
        self.assertEqual(owner.channel, fifo[3])
        self.assertIs(device.fifos[channel_module._QUEUE_NAME], owner.fifo)
        self.assertLess(trace.index(("register", fifo[3])), trace.index(("submit",)))
        self.assertLess(trace.index(("control", 4)), trace.index(("submit",)))
        device._submit_cmds.assert_called_once_with(
            channel_module._QUEUE_NAME, 4, nv.NVC6C0_SET_OBJECT, iface.dma_class
        )


if __name__ == "__main__":
    unittest.main()
