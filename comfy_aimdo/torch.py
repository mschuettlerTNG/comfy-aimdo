import ctypes
import logging

import torch

from . import control


def _get_cuda_tensor_from_raw_ptr(ptr, size, device):
    container = {
        "shape": (size,),
        "typestr": "|u1",
        "data": (ptr, False),
        "version": 3,
    }

    class Holder:
        pass

    holder = Holder()
    holder.__cuda_array_interface__ = container

    return torch.as_tensor(holder, device=device)


def _get_xpu_tensor_from_raw_ptr(ptr, size, device):
    raise NotImplementedError(
        "Intel XPU raw-pointer tensor import is not implemented yet. "
        "The Level Zero VMM pointer compatibility with PyTorch XPU/SYCL still "
        "needs validation on real Intel Arc hardware."
    )


def get_tensor_from_raw_ptr(ptr, size, device):
    if control.is_cuda_backend():
        return _get_cuda_tensor_from_raw_ptr(ptr, size, device)
    if control.is_xpu_backend():
        return _get_xpu_tensor_from_raw_ptr(ptr, size, device)
    raise RuntimeError(f"Unsupported comfy-aimdo backend: {control.backend_name}")

def aimdo_to_tensor(alloc, device):
    _, ptr, size = alloc
    return get_tensor_from_raw_ptr(ptr, size, device)

def hostbuf_to_tensor(hostbuf):
    byte_view = (ctypes.c_uint8 * hostbuf.size).from_address(hostbuf.get_raw_address())
    return torch.frombuffer(byte_view, dtype=torch.uint8)

# pytorch doesnt have an API for a CUDAPluggableAllocator from an already loaded
# library. Rather than force a second load that pytorch owns, construct these
# pytorch internals outselves as sperate CDLL loads is far too risky.

class CUDAPluggableAllocator(torch.cuda.memory.CUDAPluggableAllocator):
    def __init__(self):
        alloc_fn = ctypes.cast(getattr(control.lib, "alloc_fn"), ctypes.c_void_p).value
        free_fn = ctypes.cast(getattr(control.lib, "free_fn"), ctypes.c_void_p).value
        assert alloc_fn is not None
        assert free_fn is not None
        self._allocator = torch._C._cuda_customAllocator(alloc_fn, free_fn)


class XPUPluggableAllocator:
    def __init__(self):
        if not hasattr(torch, "xpu") or not hasattr(torch.xpu, "memory"):
            raise RuntimeError("This PyTorch build does not expose torch.xpu.memory")
        if not hasattr(torch.xpu.memory, "XPUPluggableAllocator"):
            raise RuntimeError("This PyTorch build does not expose XPUPluggableAllocator")

        allocator_cls = torch.xpu.memory.XPUPluggableAllocator
        path = control.lib_path
        if not path:
            raise RuntimeError("comfy-aimdo native library path is not available")

        self._allocator = allocator_cls(path, "alloc_fn", "free_fn")

def get_torch_allocator():
    # As of this writing, PyTorch MemPools + pluggable allocators can retain hard
    # references to tensors, which makes pool cleanup under VRAM pressure tricky.
    if control.lib is None:
        return None
    if control.is_cuda_backend():
        logging.warning("WARNING: Aimdo+CUDAPluggableAllocator is experimental and unsupported.")
        return CUDAPluggableAllocator()
    if control.is_xpu_backend():
        logging.warning("WARNING: Aimdo+XPUPluggableAllocator is experimental and depends on PyTorch 2.11+.")
        return XPUPluggableAllocator()
    return None
