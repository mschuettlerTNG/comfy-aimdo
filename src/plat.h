#pragma once

#include <string.h>
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <assert.h>

#if defined(AIMDO_INTEL_XPU)
#include <level_zero/ze_api.h>
#if defined(__has_include)
#if __has_include(<level_zero/zes_api.h>)
#include <level_zero/zes_api.h>
#define AIMDO_HAVE_LEVEL_ZERO_SYSMAN 1
#else
#define AIMDO_HAVE_LEVEL_ZERO_SYSMAN 0
#endif
#else
#define AIMDO_HAVE_LEVEL_ZERO_SYSMAN 0
#endif

typedef ze_result_t CUresult;
typedef uintptr_t CUdeviceptr;
typedef ze_physical_mem_handle_t CUmemGenericAllocationHandle;
typedef ze_device_handle_t CUdevice;
typedef ze_context_handle_t CUcontext;
typedef void *CUstream;
typedef int cudaError_t;
typedef void *cudaStream_t;

#define CUDA_SUCCESS ZE_RESULT_SUCCESS
#define CUDA_ERROR_OUT_OF_MEMORY ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY
#define AIMDO_BACKEND_KIND 2
#define AIMDO_BACKEND_NAME "intel-xpu"
#else
#include <cuda.h>

/* NOTE: cuda_runtime.h is banned here. Always use the driver APIs.
 * Add duck-types here.
 */
typedef int cudaError_t;
typedef struct CUstream_st *cudaStream_t;

#define AIMDO_BACKEND_KIND 1
#define AIMDO_BACKEND_NAME "cuda"
#endif

typedef unsigned long long ull;
#define K 1024
#define M (K * K)
#define G (M * K)

/* control.c */
bool cuda_budget_deficit();
extern uint64_t vram_capacity;
extern uint64_t total_vram_usage;
extern uint64_t total_vram_last_check;
extern size_t aimdo_vmm_page_size;
extern int aimdo_active_device_id;
extern CUdevice aimdo_active_device;

#if defined(AIMDO_INTEL_XPU)
extern ze_driver_handle_t aimdo_xpu_driver;
extern bool aimdo_allow_unsafe_xpu_evict;
#endif

#if defined(_WIN32) || defined(_WIN64)

#define SHARED_EXPORT __declspec(dllexport)

#include <BaseTsd.h>

typedef SSIZE_T ssize_t;

#if !defined(AIMDO_INTEL_XPU)
/* shmem-detect.c */
bool aimdo_wddm_init(CUdevice dev);
void aimdo_wddm_cleanup();
bool poll_budget_deficit();
/* cuda-detour.c */
bool aimdo_setup_hooks();
void aimdo_teardown_hooks();
#else
static inline bool aimdo_wddm_init(CUdevice dev) { (void)dev; return true; }
static inline void aimdo_wddm_cleanup() {}
static inline bool aimdo_setup_hooks() { return true; }
static inline void aimdo_teardown_hooks() {}
static inline bool poll_budget_deficit() { return cuda_budget_deficit(); }
#endif

#else

#define SHARED_EXPORT

static inline bool aimdo_wddm_init(CUdevice dev) { (void)dev; return true; }
static inline void aimdo_wddm_cleanup() {}
static inline bool aimdo_setup_hooks() { return true; }
static inline void aimdo_teardown_hooks() {}

static inline bool poll_budget_deficit() {
    return cuda_budget_deficit();
}

#endif

static inline bool plat_init(CUdevice dev) {
    return aimdo_wddm_init(dev) &&
           aimdo_setup_hooks();
}
static inline void plat_cleanup() {
    aimdo_wddm_cleanup();
    aimdo_teardown_hooks();
}

#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define MIN(a, b) (((a) < (b)) ? (a) : (b))

/* NOTE: align_to must be power of 2 */
#define ALIGN_UP(x, align_to) (((x) + (align_to) - 1) & ~((align_to) - 1))

#define CUDA_PAGE_SIZE   (aimdo_vmm_page_size)
#define CUDA_ALIGN_UP(s) ALIGN_UP(s, CUDA_PAGE_SIZE)

enum DebugLevels {
    __NONE__ = -1,
    /* Default to everything so if python itegration is hosed, we see prints. */
    ALL = 0,
    CRITICAL,
    ERROR,
    WARNING,
    INFO,
    DEBUG,
    VERBOSE,
    VVERBOSE,
};

/* debug.c */
extern int log_level;
extern uint64_t log_shot_counter;
const char *get_level_str(int level);
void log_reset_shots();

#define do_log(do_shot_counter, level, ...) {                                                   \
    static uint64_t _sc_;                                                                       \
    if ((!log_level || log_level >= (level)) && _sc_ < log_shot_counter) {                      \
        _sc_ = (do_shot_counter) ? log_shot_counter : 0;                                        \
        fprintf(stderr, "aimdo: %s:%d:%s:", __FILE__, __LINE__, get_level_str(level));          \
        fprintf(stderr, __VA_ARGS__);                                                           \
        fflush(stderr);                                                                         \
    }                                                                                           \
}

#define log(level, ...) do_log(false, level, __VA_ARGS__)
#define log_shot(level, ...) do_log(true, level, __VA_ARGS__)

/* The default VRAM headroom. Different deficit methods with BYO headroom */
#define VRAM_HEADROOM (256 * 1024 * 1024)

/* control.c */
extern ssize_t deficit_sync;
extern const char *prevailing_deficit_method;
extern CUcontext aimdo_cuda_ctx;

static inline const char *aimdo_backend_name(void) {
    return AIMDO_BACKEND_NAME;
}

static inline int aimdo_result_is_success(CUresult res) {
#if defined(AIMDO_INTEL_XPU)
    return res == ZE_RESULT_SUCCESS;
#else
    return res == CUDA_SUCCESS;
#endif
}

static inline int aimdo_result_is_oom(CUresult res) {
#if defined(AIMDO_INTEL_XPU)
    return res == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY ||
           res == ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
#else
    return res == CUDA_ERROR_OUT_OF_MEMORY;
#endif
}

static inline const char *aimdo_result_string(CUresult res) {
#if defined(AIMDO_INTEL_XPU)
    switch (res) {
    case ZE_RESULT_SUCCESS:
        return "ZE_RESULT_SUCCESS";
    case ZE_RESULT_NOT_READY:
        return "ZE_RESULT_NOT_READY";
    case ZE_RESULT_ERROR_DEVICE_LOST:
        return "ZE_RESULT_ERROR_DEVICE_LOST";
    case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY:
        return "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY";
    case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY:
        return "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY";
    case ZE_RESULT_ERROR_INVALID_ARGUMENT:
        return "ZE_RESULT_ERROR_INVALID_ARGUMENT";
    case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE:
        return "ZE_RESULT_ERROR_UNSUPPORTED_FEATURE";
    case ZE_RESULT_ERROR_INVALID_NULL_POINTER:
        return "ZE_RESULT_ERROR_INVALID_NULL_POINTER";
    case ZE_RESULT_ERROR_UNINITIALIZED:
        return "ZE_RESULT_ERROR_UNINITIALIZED";
    default:
        return "<UNKNOWN LEVEL ZERO ERROR>";
    }
#else
    const char *desc = NULL;
    if (cuGetErrorString(res, &desc) != CUDA_SUCCESS || !desc) {
        return "<FATAL - CANNOT PARSE CUDA ERROR CODE>";
    }
    return desc;
#endif
}

#if defined(AIMDO_INTEL_XPU)
static inline uint64_t aimdo_xpu_total_mem(CUdevice dev) {
    uint32_t count = 0;
    ze_result_t err = zeDeviceGetMemoryProperties(dev, &count, NULL);
    uint64_t total = 0;

    if (err != ZE_RESULT_SUCCESS || !count) {
        return 0;
    }

    ze_device_memory_properties_t *props =
        (ze_device_memory_properties_t *)calloc(count, sizeof(*props));
    if (!props) {
        return 0;
    }

    for (uint32_t i = 0; i < count; i++) {
        props[i].stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
    }

    err = zeDeviceGetMemoryProperties(dev, &count, props);
    if (err == ZE_RESULT_SUCCESS) {
        for (uint32_t i = 0; i < count; i++) {
            total += props[i].totalSize;
        }
    }

    free(props);
    return err == ZE_RESULT_SUCCESS ? total : 0;
}

#if AIMDO_HAVE_LEVEL_ZERO_SYSMAN
static inline CUresult aimdo_xpu_sysman_mem_info(CUdevice dev, size_t *free_bytes, size_t *total_bytes) {
    uint32_t count = 0;
    ze_result_t err = zesDeviceEnumMemoryModules(dev, &count, NULL);
    size_t total = 0;
    size_t free_mem = 0;

    if (err != ZE_RESULT_SUCCESS || !count) {
        return err;
    }

    zes_mem_handle_t *modules = (zes_mem_handle_t *)calloc(count, sizeof(*modules));
    if (!modules) {
        return ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    }

    err = zesDeviceEnumMemoryModules(dev, &count, modules);
    if (err == ZE_RESULT_SUCCESS) {
        for (uint32_t i = 0; i < count; i++) {
            zes_mem_properties_t props = { .stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES };
            zes_mem_state_t state = { .stype = ZES_STRUCTURE_TYPE_MEM_STATE };

            if (zesMemoryGetProperties(modules[i], &props) != ZE_RESULT_SUCCESS ||
                props.location != ZES_MEM_LOC_DEVICE) {
                continue;
            }
            if (zesMemoryGetState(modules[i], &state) != ZE_RESULT_SUCCESS) {
                continue;
            }

            total += state.size;
            free_mem += state.free;
        }
    }

    free(modules);
    if (err != ZE_RESULT_SUCCESS || !total) {
        return err == ZE_RESULT_SUCCESS ? ZE_RESULT_ERROR_UNKNOWN : err;
    }

    *free_bytes = free_mem;
    *total_bytes = total;
    return ZE_RESULT_SUCCESS;
}
#endif
#endif

static inline size_t budget_deficit(size_t size) {
    ssize_t deficit_simple, deficit_delta;
    size_t deficit;

    poll_budget_deficit();
    deficit_simple = (ssize_t)(total_vram_usage + VRAM_HEADROOM + size) - (ssize_t)vram_capacity;
    deficit_delta = deficit_sync + (ssize_t)total_vram_usage - (ssize_t)total_vram_last_check + size;
    deficit = (size_t)MAX(MAX(deficit_simple, deficit_delta), (ssize_t)0);
    if (deficit) {
        log(DEBUG, "%s: Prevailing Method: %s Deficit: %zu Alloc Size %zu\n", __func__,
            deficit_simple > deficit_delta ? "simple" : prevailing_deficit_method,
            deficit / M, size / M);
    }
    return deficit;
}

static inline int check_cu_impl(CUresult res, const char *label) {
    if (!aimdo_result_is_success(res) && !aimdo_result_is_oom(res)) {
        log(DEBUG, "%s API FAILED : %s : %s\n", aimdo_backend_name(), label, aimdo_result_string(res));
    }
    return aimdo_result_is_success(res);
}
#define CHECK_CU(x) check_cu_impl((x), #x)

static inline CUresult aimdo_device_total_mem(uint64_t *total, CUdevice dev) {
#if defined(AIMDO_INTEL_XPU)
    uint64_t mem_total = aimdo_xpu_total_mem(dev);
    if (!mem_total) {
        return ZE_RESULT_ERROR_UNKNOWN;
    }
    *total = mem_total;
    return ZE_RESULT_SUCCESS;
#else
    return cuDeviceTotalMem(total, dev);
#endif
}

static inline CUresult aimdo_device_get_name(char *name, size_t name_size, CUdevice dev) {
#if defined(AIMDO_INTEL_XPU)
    ze_device_properties_t props = { .stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES };
    CUresult err = zeDeviceGetProperties(dev, &props);
    if (err != ZE_RESULT_SUCCESS) {
        return err;
    }
    snprintf(name, name_size, "%s", props.name);
    return ZE_RESULT_SUCCESS;
#else
    return cuDeviceGetName(name, (int)name_size, dev);
#endif
}

static inline CUresult aimdo_mem_get_info(size_t *free_bytes, size_t *total_bytes) {
#if defined(AIMDO_INTEL_XPU)
    prevailing_deficit_method = "tracked_usage";
    *total_bytes = (size_t)aimdo_xpu_total_mem(aimdo_active_device);
    if (!*total_bytes) {
        return ZE_RESULT_ERROR_UNKNOWN;
    }
#if AIMDO_HAVE_LEVEL_ZERO_SYSMAN
    if (aimdo_xpu_sysman_mem_info(aimdo_active_device, free_bytes, total_bytes) == ZE_RESULT_SUCCESS) {
        prevailing_deficit_method = "zesMemoryGetState";
        return ZE_RESULT_SUCCESS;
    }
#endif
    *free_bytes = *total_bytes > total_vram_usage ? *total_bytes - total_vram_usage : 0;
    return ZE_RESULT_SUCCESS;
#else
    prevailing_deficit_method = "cuMemGetInfo";
    return cuMemGetInfo(free_bytes, total_bytes);
#endif
}

static inline CUresult aimdo_mem_address_reserve(CUdeviceptr *ptr, size_t size) {
#if defined(AIMDO_INTEL_XPU)
    void *reserved = NULL;
    CUresult err = zeVirtualMemReserve(aimdo_cuda_ctx, NULL, size, &reserved);
    if (err == ZE_RESULT_SUCCESS) {
        *ptr = (CUdeviceptr)reserved;
    }
    return err;
#else
    return cuMemAddressReserve(ptr, size, 0, 0, 0);
#endif
}

static inline CUresult aimdo_mem_address_free(CUdeviceptr ptr, size_t size) {
#if defined(AIMDO_INTEL_XPU)
    return zeVirtualMemFree(aimdo_cuda_ctx, (void *)ptr, size);
#else
    return cuMemAddressFree(ptr, size);
#endif
}

static inline CUresult aimdo_mem_unmap(CUdeviceptr ptr, size_t size) {
#if defined(AIMDO_INTEL_XPU)
    return zeVirtualMemUnmap(aimdo_cuda_ctx, (void *)ptr, size);
#else
    return cuMemUnmap(ptr, size);
#endif
}

static inline CUresult aimdo_mem_release(CUmemGenericAllocationHandle handle) {
#if defined(AIMDO_INTEL_XPU)
    return zePhysicalMemDestroy(aimdo_cuda_ctx, handle);
#else
    return cuMemRelease(handle);
#endif
}

static inline CUresult aimdo_context_synchronize(void) {
#if defined(AIMDO_INTEL_XPU)
    if (aimdo_allow_unsafe_xpu_evict) {
        return ZE_RESULT_SUCCESS;
    }
    return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
#else
    return cuCtxSynchronize();
#endif
}

static inline CUresult aimdo_host_alloc(void **ptr, size_t size) {
#if defined(AIMDO_INTEL_XPU)
    ze_host_mem_alloc_desc_t desc = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC };
    return zeMemAllocHost(aimdo_cuda_ctx, &desc, size, 0, ptr);
#else
    return cuMemAllocHost(ptr, size);
#endif
}

static inline CUresult aimdo_host_free(void *ptr) {
#if defined(AIMDO_INTEL_XPU)
    return zeMemFree(aimdo_cuda_ctx, ptr);
#else
    return cuMemFreeHost(ptr);
#endif
}

static inline CUresult three_stooges(CUdeviceptr vaddr, size_t size, int device,
                                     CUmemGenericAllocationHandle *handle) {
    CUmemGenericAllocationHandle h = 0;
    CUresult err;

    (void)device;

#if defined(AIMDO_INTEL_XPU)
    ze_physical_mem_desc_t desc = {
        .stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC,
        .size = size,
    };

    if (!CHECK_CU(err = zePhysicalMemCreate(aimdo_cuda_ctx, aimdo_active_device, &desc, &h))) {
        goto fail;
    }
    if (!CHECK_CU(err = zeVirtualMemMap(
            aimdo_cuda_ctx, (void *)vaddr, size, h, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE))) {
        goto fail_mmap;
    }
    if (!CHECK_CU(err = zeVirtualMemSetAccessAttribute(
            aimdo_cuda_ctx, (void *)vaddr, size, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE))) {
        goto fail_access;
    }
#else
    CUmemAllocationProp prop = {
        .type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location.type = CU_MEM_LOCATION_TYPE_DEVICE,
        .location.id = device,
    };

    CUmemAccessDesc accessDesc = {
        .location.type = CU_MEM_LOCATION_TYPE_DEVICE,
        .location.id = device,
        .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };

    if (!CHECK_CU(err = cuMemCreate(&h, size, &prop, 0))) {
        goto fail;
    }
    if (!CHECK_CU(err = cuMemMap(vaddr, size, 0, h, 0))) {
        goto fail_mmap;
    }
    if (!CHECK_CU(err = cuMemSetAccess(vaddr, size, &accessDesc, 1))) {
        goto fail_access;
    }
#endif
    total_vram_usage += size;

    *handle = h;
    return CUDA_SUCCESS;

fail_access:
    CHECK_CU(aimdo_mem_unmap(vaddr, size));
fail_mmap:
    CHECK_CU(aimdo_mem_release(h));
fail:
    return err;
}

/* model_vbar.c */
size_t vbars_free(size_t size);
SHARED_EXPORT
uint64_t vbars_analyze(bool only_dirty);

/* pyt-cu-alloc.c */
int aimdo_cuda_malloc(CUdeviceptr *dptr, size_t size,
                      CUresult (*true_cuMemAlloc_v2)(CUdeviceptr*, size_t));
int aimdo_cuda_free(CUdeviceptr dptr,
                    CUresult (*true_cuMemFree_v2)(CUdeviceptr));

int aimdo_cuda_malloc_async(CUdeviceptr *devPtr, size_t size, CUstream hStream,
                            CUresult (*true_cuMemAllocAsync)(CUdeviceptr*, size_t, CUstream));
int aimdo_cuda_free_async(CUdeviceptr devPtr, CUstream hStream,
                          CUresult (*true_cuMemFreeAsync)(CUdeviceptr, CUstream));

void allocations_analyze();

SHARED_EXPORT
void aimdo_analyze();
