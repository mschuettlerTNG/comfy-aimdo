import ctypes
import os

from . import control


def _lib():
    lib = control.lib
    if lib is None:
        return None

    lib.model_mmap_allocate.argtypes = [ctypes.c_char_p]
    lib.model_mmap_allocate.restype = ctypes.c_void_p

    lib.model_mmap_get.argtypes = [ctypes.c_void_p]
    lib.model_mmap_get.restype = ctypes.c_void_p

    lib.model_mmap_bounce.argtypes = [ctypes.c_void_p]
    lib.model_mmap_bounce.restype = ctypes.c_bool

    lib.model_mmap_deallocate.argtypes = [ctypes.c_void_p]
    return lib


class ModelMMAP:
    def __init__(self, filepath):
        lib = _lib()
        if lib is None:
            raise RuntimeError("comfy-aimdo is not initialized")

        normalized_path = os.fspath(filepath)
        if isinstance(normalized_path, bytes):
            filepath_bytes = normalized_path
        elif os.name == "nt":
            filepath_bytes = normalized_path.encode("utf-8")
        else:
            filepath_bytes = os.fsencode(normalized_path)

        self.state = lib.model_mmap_allocate(filepath_bytes)
        if not self.state:
            raise RuntimeError(f"ModelMMAP allocation failed for {filepath}")

    def get(self):
        return _lib().model_mmap_get(self.state)

    def bounce(self):
        return bool(_lib().model_mmap_bounce(self.state))

    def __del__(self):
        state = getattr(self, "state", None)
        lib = _lib()
        if state and lib is not None:
            lib.model_mmap_deallocate(state)
