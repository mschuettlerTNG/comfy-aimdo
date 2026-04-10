import ctypes
import logging
import os
import platform
from pathlib import Path

BACKEND_UNKNOWN = 0
BACKEND_CUDA = 1
BACKEND_INTEL_XPU = 2

lib = None
lib_path = None
backend_kind = BACKEND_UNKNOWN
backend_name = "uninitialized"
vmm_page_size = 0
supports_direct_tensor_import = False


def _candidate_library_names(system: str):
    if system == "Windows":
        ext = ".dll"
    elif system == "Linux":
        ext = ".so"
    else:
        ext = None

    if ext is None:
        return []

    preferred = os.environ.get("AIMDO_BACKEND", "").strip().lower()
    candidates = {
        "cuda": [f"aimdo{ext}"],
        "xpu": [f"aimdo_xpu{ext}", f"aimdo{ext}"],
        "intel-xpu": [f"aimdo_xpu{ext}", f"aimdo{ext}"],
        "intel_xpu": [f"aimdo_xpu{ext}", f"aimdo{ext}"],
    }
    if preferred in candidates:
        return candidates[preferred]
    return [f"aimdo{ext}", f"aimdo_xpu{ext}"]


def _load_cdll(path: Path):
    if platform.system() == "Linux":
        return ctypes.CDLL(str(path), mode=258)
    return ctypes.CDLL(str(path))


def _bind_common_symbols():
    global backend_kind
    global backend_name
    global vmm_page_size
    global supports_direct_tensor_import

    lib.get_total_vram_usage.argtypes = []
    lib.get_total_vram_usage.restype = ctypes.c_uint64

    lib.init.argtypes = [ctypes.c_int]
    lib.init.restype = ctypes.c_bool

    lib.cleanup.argtypes = []
    lib.cleanup.restype = None

    lib.get_backend_name.argtypes = []
    lib.get_backend_name.restype = ctypes.c_char_p

    lib.get_backend_kind.argtypes = []
    lib.get_backend_kind.restype = ctypes.c_int

    lib.get_vmm_page_size.argtypes = []
    lib.get_vmm_page_size.restype = ctypes.c_uint64

    lib.backend_supports_direct_tensor_import.argtypes = []
    lib.backend_supports_direct_tensor_import.restype = ctypes.c_bool

    backend_kind = int(lib.get_backend_kind())
    backend_name = lib.get_backend_name().decode("utf-8")
    vmm_page_size = int(lib.get_vmm_page_size())
    supports_direct_tensor_import = bool(lib.backend_supports_direct_tensor_import())


def init():
    global lib
    global lib_path

    if lib is not None:
        return True

    base_path = Path(__file__).parent.resolve()
    system = platform.system()
    if system not in {"Windows", "Linux"}:
        logging.info(f"comfy-aimdo os not supported {system}")
        logging.info("NOTE: comfy-aimdo is currently only supported on Windows and Linux")
        return False

    load_errors = []
    for name in _candidate_library_names(system):
        candidate = base_path / name
        if not candidate.exists():
            continue
        try:
            lib = _load_cdll(candidate)
            lib_path = str(candidate)
            _bind_common_symbols()
            return True
        except Exception as exc:
            load_errors.append(f"{name}: {exc}")
            lib = None
            lib_path = None

    if load_errors:
        logging.info("comfy-aimdo failed to load: %s", "; ".join(load_errors))
    else:
        logging.info("comfy-aimdo native library not found in package")
    logging.info("NOTE: comfy-aimdo currently ships CUDA support and an experimental Intel XPU backend")
    return False

def init_device(device_id: int):
    if lib is None:
        return False

    return lib.init(device_id)

def deinit():
    global lib
    global lib_path
    global backend_kind
    global backend_name
    global vmm_page_size
    global supports_direct_tensor_import
    if lib is not None:
        lib.cleanup()
    lib = None
    lib_path = None
    backend_kind = BACKEND_UNKNOWN
    backend_name = "uninitialized"
    vmm_page_size = 0
    supports_direct_tensor_import = False


def set_log_none(): lib.set_log_level_none()
def set_log_critical(): lib.set_log_level_critical()
def set_log_error(): lib.set_log_level_error()
def set_log_warning(): lib.set_log_level_warning()
def set_log_info(): lib.set_log_level_info()
def set_log_debug(): lib.set_log_level_debug()
def set_log_verbose(): lib.set_log_level_verbose()
def set_log_vverbose(): lib.set_log_level_vverbose()

def analyze():
    if lib is None:
        return
    lib.aimdo_analyze()

def get_total_vram_usage():
    return 0 if lib is None else lib.get_total_vram_usage()


def is_cuda_backend():
    return backend_kind == BACKEND_CUDA


def is_xpu_backend():
    return backend_kind == BACKEND_INTEL_XPU
