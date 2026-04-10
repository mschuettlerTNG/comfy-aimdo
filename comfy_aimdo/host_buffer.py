import ctypes

from . import control

def _lib():
    lib = control.lib
    if lib is None:
        return None

    lib.hostbuf_allocate.argtypes = [ctypes.c_uint64]
    lib.hostbuf_allocate.restype = ctypes.c_void_p
    lib.hostbuf_free.argtypes = [ctypes.c_void_p]
    return lib


class HostBuffer:
    def __init__(self, size):
        lib = _lib()
        if lib is None:
            raise RuntimeError("comfy-aimdo is not initialized")

        self.size = int(size)
        self._ptr = lib.hostbuf_allocate(self.size)
        if not self._ptr:
            raise RuntimeError(f"{control.backend_name} host buffer allocation failed")

    def get_raw_address(self):
        return int(self._ptr)

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        lib = _lib()
        if ptr and lib is not None:
            lib.hostbuf_free(ptr)
            self._ptr = None
