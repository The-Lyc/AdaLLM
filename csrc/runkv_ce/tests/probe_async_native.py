# SPDX-License-Identifier: Apache-2.0
"""Native CUDA/CE gate, completion and retirement probe on NVK-owned buffers.

Run in a supervised child process, for example:
    timeout 30 .venv/bin/python -m csrc.runkv_ce.tests.probe_async_native \
        --tinygrad /tmp/runkv-ce-tinygrad

This isolates the stream bridge. The application's separate interop probe
validates CUDA VMM aliases, real tensor layouts and the Python slot pool.
"""

import argparse
import ctypes as C
import json
import os
import sys
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tinygrad", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    sys.path.insert(0, str(args.tinygrad.resolve()))
    os.environ["DEV"] = "NVK+NV"
    os.environ["PMA"] = "0"
    os.environ["PROFILE"] = "0"
    import runkv_ce
    import torch
    from tinygrad.device import Device
    from tinygrad.runtime.ops_nv import NVKIface, nv_gpu

    dev = Device["NV"]
    assert type(dev.iface) is NVKIface
    fifo = dev.fifos["COPY:0"]
    command = dev.iface.alloc(4096, host=True)
    signal = dev.iface.alloc(4096, host=True)
    C.memset(signal.host.addr, 0, 4096)
    source = dev.iface.alloc(4096, host=True)
    destination = dev.iface.alloc(4096, cpu_access=True)
    descriptor = dict(
        ring_cpu=fifo.ring.host.addr,
        gpput_cpu=fifo.gpput.host.addr,
        gpget_cpu=(
            fifo.gpput.host.addr
            + nv_gpu.AmpereAControlGPFifo.GPGet.offset
            - nv_gpu.AmpereAControlGPFifo.GPPut.offset
        ),
        doorbell_cpu=fifo.doorbell.host.addr,
        put_cpu=fifo.put_value.host.addr,
        cmd_cpu=command.host.addr,
        cmd_gpu=command.buf,
        signal_cpu=signal.host.addr,
        signal_gpu=signal.buf,
        entries=fifo.entries,
        token=fifo.token,
        cmd_capacity=4096,
    )
    mapped = runkv_ce.register_cuda_host(signal.host.addr, 4096, 0, [dev, signal])
    queue = runkv_ce.AsyncCeQueue(
        descriptor,
        [(source.buf, 4096)],
        [(destination.buf, 4096)],
        [dev, command, signal, source, destination, mapped],
        0,
    )
    stream = torch.cuda.Stream()
    consumer = torch.empty(1, device="cuda", dtype=torch.int32)
    consumer.zero_()
    torch.cuda.synchronize()
    driver = C.CDLL("libcuda.so.1")
    wait = driver.cuStreamWaitValue32_v2
    wait.argtypes = [C.c_void_p, C.c_uint64, C.c_uint32, C.c_uint32]
    wait.restype = C.c_int
    tickets = []
    for generation in range(1, 9):
        C.memset(source.host.addr, 90 + generation, 4096)
        C.memset(destination.host.addr, 3, 4096)
        C.c_uint32.from_address(signal.host.addr + 128).value = 0
        previous_put = C.c_uint64.from_address(fifo.put_value.host.addr).value
        # Invalid input must fail before writing either CUDA gate or GPFIFO.
        for src, dst, size, gate_cuda in [
            (source.buf + 4090, destination.buf, 16, mapped.device_address + 48),
            (source.buf, destination.buf + 4090, 16, mapped.device_address + 48),
            (source.buf, destination.buf, 16, mapped.device_address + 52),
        ]:
            try:
                runkv_ce.enqueue_async(
                    queue,
                    [src],
                    [dst],
                    [size],
                    stream.cuda_stream,
                    generation,
                    gate_cuda,
                    mapped.device_address + 32,
                )
            except ValueError:
                pass
            else:
                raise AssertionError("Malformed async submission was accepted")
            assert not queue.poisoned
            assert (
                C.c_uint64.from_address(fifo.put_value.host.addr).value == previous_put
            )
            assert (
                C.c_uint32.from_address(signal.host.addr + 48).value == generation - 1
            )
        assert wait(stream.cuda_stream, mapped.device_address + 128, 1, 1) == 0
        start = time.monotonic()
        ticket = runkv_ce.enqueue_async(
            queue,
            [source.buf],
            [destination.buf],
            [4096],
            stream.cuda_stream,
            generation,
            mapped.device_address + 48,
            mapped.device_address + 32,
        )
        submit_s = time.monotonic() - start
        event = torch.cuda.Event()
        with torch.cuda.stream(stream):
            consumer.fill_(generation)
            event.record()
        time.sleep(0.05)
        before = ticket.query()
        assert not before["raw_done"] and not before["retired"], before
        assert before["gate"] == generation - 1, before
        assert not event.query()
        assert C.string_at(destination.host.addr, 4096) == bytes([3]) * 4096
        try:
            runkv_ce.enqueue_async(
                queue,
                [source.buf],
                [destination.buf],
                [4096],
                stream.cuda_stream,
                generation + 1,
                mapped.device_address + 48,
                mapped.device_address + 32,
            )
        except ValueError as error:
            assert "busy" in str(error)
        else:
            raise AssertionError("Pending slot was reused before retirement")
        assert (
            C.c_uint64.from_address(fifo.put_value.host.addr).value == previous_put + 1
        )
        C.c_uint32.from_address(signal.host.addr + 128).value = 1
        deadline = time.monotonic() + 5
        while not (state := ticket.query())["retired"]:
            if time.monotonic() >= deadline:
                raise TimeoutError(str(state))
            time.sleep(0.001)
        while not event.query():
            if time.monotonic() >= deadline:
                raise TimeoutError("consumer event")
            time.sleep(0.001)
        assert (
            C.string_at(destination.host.addr, 4096) == bytes([90 + generation]) * 4096
        )
        assert consumer.item() == generation
        for old in tickets:
            assert old.query()["retired"]
        tickets.append(ticket)
        print(
            json.dumps(
                {
                    "generation": generation,
                    "submit_s": submit_s,
                    "before": before,
                    "after": state,
                }
            ),
            flush=True,
        )
    try:
        mapped.close()
    except RuntimeError as error:
        assert "async queue" in str(error), error
    else:
        raise AssertionError("CUDA mapping closed while its queue still owned it")
    tickets.clear()
    del ticket, old, queue
    mapped.close()
    mapped.close()
    print("async validation/gate/wait/retirement/reuse checks passed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Never execute normal allocator teardown after a failed GPU wait.
        os._exit(1)
