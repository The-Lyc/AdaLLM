"""CPU-only checks for the stage-one native component.

Run after RUNKV_BUILD_TARGET=ce build_ext --inplace:
    .venv/bin/python -m unittest discover -s csrc/runkv_ce/tests -v

The fake queue uses ordinary host memory; it does not exercise GPU hardware.
The separate interop probe is required to establish CUDA/raw CE correctness.
"""

import ctypes
import gc
import threading
import time
import unittest
import weakref

import runkv_ce


class Owner:
    pass


class Notification(ctypes.Structure):
    _fields_ = [
        ("timestamp", ctypes.c_uint64),
        ("info32", ctypes.c_uint32),
        ("info16", ctypes.c_uint16),
        ("status", ctypes.c_uint16),
    ]


class FakeQueue:
    def __init__(self, capacity=4096, extra_owners=(), notifier=None):
        self.ring = (ctypes.c_uint64 * 8)()
        self.put = ctypes.c_uint64(0)
        self.gpput = ctypes.c_uint32(0)
        self.gpget = ctypes.c_uint32(0)
        self.doorbell = ctypes.c_uint32(0)
        self.command = (ctypes.c_uint32 * (capacity // 4))()
        self.signal_storage = ctypes.create_string_buffer(64 + 15)
        self.signal = (ctypes.addressof(self.signal_storage) + 15) & ~15
        self.descriptor = {
            "ring_cpu": ctypes.addressof(self.ring),
            "gpput_cpu": ctypes.addressof(self.gpput),
            "gpget_cpu": ctypes.addressof(self.gpget),
            "doorbell_cpu": ctypes.addressof(self.doorbell),
            "put_cpu": ctypes.addressof(self.put),
            "cmd_cpu": ctypes.addressof(self.command),
            "cmd_gpu": 0x100000,
            "signal_cpu": self.signal,
            "signal_gpu": 0x180000,
            "entries": len(self.ring),
            "token": 73,
            "cmd_capacity": capacity,
        }
        owners = [
            self.ring,
            self.put,
            self.gpput,
            self.gpget,
            self.doorbell,
            self.command,
            self.signal_storage,
            *extra_owners,
        ]
        if notifier is not None:
            owners.append(notifier)
            self.descriptor.update(
                notifier_status_cpu=ctypes.addressof(notifier) + 14,
                notifier_info32_cpu=ctypes.addressof(notifier) + 8,
            )
        self.native = runkv_ce.RawCeQueue(
            self.descriptor, [(0x200000, 4096)], [(0x400000, 4096)], owners
        )

    def complete_on_publication(self, sequence):
        expected_put = self.put.value + 1

        def complete():
            deadline = time.monotonic() + 2
            while self.put.value < expected_put:
                if time.monotonic() >= deadline:
                    return
                time.sleep(0.0001)
            ctypes.c_uint64.from_address(self.signal + 8).value = 1000
            ctypes.c_uint64.from_address(self.signal + 24).value = 9000
            self.gpget.value = expected_put % len(self.ring)
            ctypes.c_uint32.from_address(self.signal + 32).value = sequence

        thread = threading.Thread(target=complete, daemon=True)
        thread.start()
        return thread


class EncodingTests(unittest.TestCase):
    def encode(self, srcs, dsts, sizes, capacity=4096):
        return runkv_ce.encode_copy_batch(srcs, dsts, sizes, 0x180000, 1, capacity)

    def test_prototype_commands_and_independent_pipeline(self):
        words = self.encode([0x200000, 0x200100], [0x400000, 0x400200], [16, 32])
        self.assertEqual(len(words), 9 * 2 + 18)
        self.assertEqual(words[0], (2 << 28) | (3 << 16) | (4 << 13) | (0x240 >> 2))
        self.assertEqual(words[5], 4 | (2 << 3))
        self.assertEqual(words[14], (1 << 7) | (1 << 8) | 2)
        self.assertEqual(words[23], (1 << 7) | (1 << 8) | 1)
        self.assertEqual(words[-1], 4 | (1 << 3))
        self.assertEqual(words[12], 16)
        self.assertEqual(words[21], 32)

    def test_split_long_copy_without_truncation(self):
        src, dst = 0x100000000, 0x100000000000
        words = self.encode([src], [dst], [0x100000001])
        self.assertEqual(len(words), 36)
        self.assertEqual(words[12], 0xFFFFFFFF)
        self.assertEqual(words[21], 2)
        self.assertEqual((words[16] << 32) | words[17], src + 0xFFFFFFFF)
        self.assertEqual((words[18] << 32) | words[19], dst + 0xFFFFFFFF)

    def test_capacity_exact_fit_and_limit(self):
        self.assertEqual(len(self.encode([0x200000], [0x400000], [16], 108)), 27)
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.encode([0x200000], [0x400000], [16], 107)
        count = 65500
        srcs = [0x200000 + i * 4 for i in range(count)]
        dsts = [0x400000 + i * 4 for i in range(count)]
        words = self.encode(srcs, dsts, [4] * count, 4 * (9 * count + 18))
        self.assertEqual(len(words), 9 * count + 18)
        with self.assertRaisesRegex(ValueError, "copy count"):
            self.encode(srcs + [0x300000], dsts + [0x500000], [4] * (count + 1))

    def test_reject_invalid_ranges_and_dependencies(self):
        cases = [
            ([], [], []),
            ([0x200000], [], [16]),
            ([0x200000], [0x400000], [0]),
            ([(1 << 49) - 1], [0x400000], [2]),
            ([0x200000, 0x200100], [0x400000, 0x400008], [16, 16]),
            ([0x200000, 0x400008], [0x400000, 0x500000], [16, 16]),
            ([0x200000], [0x180000], [16]),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.encode(*args)

    def test_host_acquire_encoding_and_40_bit_limit(self):
        def encode(signal=0x2006001000, capacity=132):
            return runkv_ce.encode_async_copy_batch(
                [0x200000], [0x400000], [16], signal, 7, capacity
            )

        words = encode()
        self.assertEqual(len(words), 33)
        self.assertEqual(
            words[:6],
            [(2 << 28) | (5 << 16) | (0x5C >> 2), 0x6001030, 0x20, 7, 0, 0x1003],
        )
        self.assertEqual(words[20], (1 << 7) | (1 << 8) | 2)
        with self.assertRaisesRegex(ValueError, "capacity"):
            encode(capacity=131)
        with self.assertRaisesRegex(ValueError, "address space"):
            encode(signal=1 << 40)


class QueueTests(unittest.TestCase):
    def test_ring_full_rejection_preserves_all_publish_memory(self):
        for producer, consumer in [(6, 7), (7, 0), (8, 1)]:
            with self.subTest(producer=producer, consumer=consumer):
                queue = FakeQueue()
                queue.put.value = producer
                queue.gpput.value = producer % len(queue.ring)
                queue.gpget.value = consumer
                before = (
                    list(queue.command),
                    list(queue.ring),
                    queue.gpput.value,
                    queue.doorbell.value,
                )
                with self.assertRaisesRegex(ValueError, "ring is full"):
                    runkv_ce.raw_ce_copy(
                        queue.native, [0x200000], [0x400000], [16], 1, 1
                    )
                self.assertEqual(queue.put.value, producer)
                self.assertEqual(
                    before,
                    (
                        list(queue.command),
                        list(queue.ring),
                        queue.gpput.value,
                        queue.doorbell.value,
                    ),
                )
                self.assertFalse(queue.native.poisoned)
                self.assertEqual(queue.native.last_sequence, 0)
                # Consumer progress makes the identical generation retryable.
                queue.gpget.value = producer % len(queue.ring)
                thread = queue.complete_on_publication(1)
                runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 1, 1)
                thread.join()
                self.assertEqual(queue.put.value, producer + 1)
                self.assertEqual(queue.gpput.value, (producer + 1) % len(queue.ring))

    def test_ring_invalid_consumer_rejected_before_publication(self):
        queue = FakeQueue()
        queue.gpget.value = len(queue.ring)
        with self.assertRaisesRegex(ValueError, "consumer offset"):
            runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 1, 1)
        self.assertEqual(queue.put.value, 0)
        self.assertEqual(list(queue.command), [0] * len(queue.command))
        self.assertEqual(queue.doorbell.value, 0)
        self.assertFalse(queue.native.poisoned)

    def test_notifier_uses_16_bit_status_not_adjacent_info16(self):
        notifier = Notification(0, 0x12345678, 0xFFFF, 0)
        queue = FakeQueue(notifier=notifier)
        snapshot = runkv_ce.channel_error_snapshot(queue.descriptor)
        self.assertFalse(snapshot["failed"])
        thread = queue.complete_on_publication(1)
        runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 1, 1)
        thread.join()
        self.assertFalse(queue.native.poisoned)

    def test_notifier_error_prevents_publication_and_preserves_payload(self):
        notifier = Notification(0, 0xDEADBEEF, 9, 0xFFFF)
        queue = FakeQueue(notifier=notifier)
        snapshot = runkv_ce.channel_error_snapshot(queue.descriptor)
        self.assertTrue(snapshot["failed"])
        self.assertEqual(snapshot["notifier_status"], 0xFFFF)
        self.assertEqual(snapshot["notifier_info32"], 0xDEADBEEF)
        with self.assertRaisesRegex(RuntimeError, "notifier_info32=0xdeadbeef"):
            runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 1, 1)
        self.assertTrue(queue.native.poisoned)
        self.assertEqual(queue.put.value, 0)
        self.assertEqual(queue.doorbell.value, 0)
        self.assertEqual(list(queue.command), [0] * len(queue.command))

    def test_notifier_error_during_wait_poison_without_waiting_for_timeout(self):
        notifier = Notification()
        queue = FakeQueue(notifier=notifier)

        def fail():
            deadline = time.monotonic() + 1
            while queue.put.value == 0 and time.monotonic() < deadline:
                time.sleep(0.0001)
            notifier.info32 = 31
            notifier.status = 0xFFFF

        thread = threading.Thread(target=fail, daemon=True)
        thread.start()
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "notifier_info32=0x1f"):
            runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 1, 2)
        thread.join()
        self.assertLess(time.monotonic() - start, 1)
        self.assertTrue(queue.native.poisoned)
        self.assertEqual(queue.put.value, 1)

    def test_reject_malformed_notifier_field_pair(self):
        notifier = Notification()
        pointer = ctypes.addressof(notifier)
        for descriptor in [
            {"notifier_status_cpu": pointer + 14},
            {"notifier_info32_cpu": pointer + 8},
            {"notifier_status_cpu": pointer + 12, "notifier_info32_cpu": pointer + 8},
        ]:
            with self.assertRaises(ValueError):
                runkv_ce.channel_error_snapshot(descriptor)

    def test_validation_does_not_publish_and_queue_remains_usable(self):
        queue = FakeQueue(capacity=108)
        for srcs, dsts, sizes in [
            ([0x200FF0], [0x400000], [32]),
            ([0x200000], [0x400FF0], [32]),
            ([0x200000, 0x200010], [0x400000, 0x400010], [16, 16]),
        ]:
            with self.assertRaises(ValueError):
                runkv_ce.raw_ce_copy(queue.native, srcs, dsts, sizes, 1, 1)
            self.assertEqual(queue.put.value, 0)
            self.assertEqual(queue.doorbell.value, 0)
            self.assertEqual(list(queue.command), [0] * len(queue.command))
            self.assertFalse(queue.native.poisoned)
        thread = queue.complete_on_publication(1)
        metrics = runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 1, 1)
        thread.join()
        self.assertEqual(metrics["command_bytes"], 108)
        self.assertEqual(metrics["gpu_us"], 8)
        self.assertEqual(metrics["doorbells"], 1)
        self.assertEqual(queue.native.last_sequence, 1)

    def test_synchronous_ring_reuse(self):
        queue = FakeQueue()
        for sequence in range(1, 20):
            thread = queue.complete_on_publication(sequence)
            runkv_ce.raw_ce_copy(
                queue.native, [0x200000], [0x400000], [16], sequence, 1
            )
            thread.join()
        self.assertEqual(queue.put.value, 19)
        self.assertEqual(queue.gpput.value, 19 % len(queue.ring))
        with self.assertRaisesRegex(ValueError, "increase"):
            runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 19, 1)

    def test_timeout_poison_and_retain_owners(self):
        owner = Owner()
        reference = weakref.ref(owner)
        queue = FakeQueue(extra_owners=[owner])
        del owner
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 1, 0.005)
        self.assertLess(time.monotonic() - start, 1)
        self.assertTrue(queue.native.poisoned)
        with self.assertRaisesRegex(RuntimeError, "poisoned"):
            runkv_ce.raw_ce_copy(queue.native, [0x200000], [0x400000], [16], 2, 1)
        self.assertEqual(queue.put.value, 1)
        del queue
        gc.collect()
        self.assertIsNotNone(reference())

    def test_successful_idle_queue_releases_owners(self):
        owner = Owner()
        reference = weakref.ref(owner)
        queue = FakeQueue(extra_owners=[owner])
        del owner, queue
        gc.collect()
        self.assertIsNone(reference())


if __name__ == "__main__":
    unittest.main()
