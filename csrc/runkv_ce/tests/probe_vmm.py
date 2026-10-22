"""Standalone CUDA VMM owner check; run under a host process timeout."""

import gc
import json
import os

import runkv_ce
import torch


def main():
    device = 0
    torch.cuda.set_device(device)
    allocation = runkv_ce.allocate_staging(65537, device)
    assert allocation.nbytes == 65537
    assert allocation.mapped_size >= allocation.nbytes
    tensor = allocation.tensor
    assert tensor.dtype == torch.uint8 and tuple(tensor.shape) == (65537,)
    fd1, fd2 = allocation.export_fd(), allocation.export_fd()
    assert fd1 != fd2
    os.close(fd1)
    os.close(fd2)
    tensor.fill_(93)
    view = tensor[17:]
    allocation.close()
    allocation.close()
    assert allocation.closed
    del allocation, tensor
    gc.collect()
    assert torch.all(view.cpu() == 93).item()
    view.fill_(121)
    assert torch.all(view.cpu() == 121).item()
    del view
    gc.collect()
    # Exercise the final owner drain without an explicit preceding synchronize.
    for _ in range(3):
        allocation = runkv_ce.allocate_staging(4096, device)
        allocation.tensor.fill_(17)
        allocation.close()
    uuid = runkv_ce.cuda_device_uuid(device)
    assert isinstance(uuid, bytes) and len(uuid) == 16
    print(json.dumps({"vmm_owner_check": "passed", "cuda_uuid": uuid.hex()}))


if __name__ == "__main__":
    main()
