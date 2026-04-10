#include "plat.h"
#include "aimdo-time.h"

uint64_t vram_capacity;
uint64_t total_vram_usage;
uint64_t total_vram_last_check;
ssize_t deficit_sync;
const char *prevailing_deficit_method;
CUcontext aimdo_cuda_ctx;
size_t aimdo_vmm_page_size = (2 << 20);
int aimdo_active_device_id = -1;
CUdevice aimdo_active_device;

#if defined(AIMDO_INTEL_XPU)
ze_driver_handle_t aimdo_xpu_driver;
bool aimdo_allow_unsafe_xpu_evict;

static bool env_flag_enabled(const char *name) {
    const char *value = getenv(name);

    if (!value || !*value) {
        return false;
    }
    return strcmp(value, "0") != 0 &&
           strcmp(value, "false") != 0 &&
           strcmp(value, "False") != 0 &&
           strcmp(value, "FALSE") != 0;
}

static bool init_xpu_device(int device_id, char *dev_name, size_t dev_name_size) {
    uint32_t driver_count = 0;
    ze_driver_handle_t *drivers = NULL;
    bool allow_integrated = env_flag_enabled("AIMDO_XPU_ALLOW_INTEGRATED");
    int seen = 0;
    bool ok = false;

    aimdo_allow_unsafe_xpu_evict = env_flag_enabled("AIMDO_XPU_ALLOW_UNSAFE_EVICT");

    if (!CHECK_CU(zeInit(ZE_INIT_FLAG_GPU_ONLY))) {
        return false;
    }
#if AIMDO_HAVE_LEVEL_ZERO_SYSMAN
    zesInit(0);
#endif
    if (!CHECK_CU(zeDriverGet(&driver_count, NULL)) || !driver_count) {
        log(ERROR, "Level Zero did not report any drivers\n");
        return false;
    }

    drivers = (ze_driver_handle_t *)calloc(driver_count, sizeof(*drivers));
    if (!drivers) {
        log(CRITICAL, "Host OOM while enumerating Level Zero drivers\n");
        return false;
    }

    if (!CHECK_CU(zeDriverGet(&driver_count, drivers))) {
        goto cleanup;
    }

    for (uint32_t driver_idx = 0; driver_idx < driver_count && !ok; driver_idx++) {
        uint32_t device_count = 0;
        ze_device_handle_t *devices = NULL;

        if (!CHECK_CU(zeDeviceGet(drivers[driver_idx], &device_count, NULL)) || !device_count) {
            continue;
        }

        devices = (ze_device_handle_t *)calloc(device_count, sizeof(*devices));
        if (!devices) {
            log(CRITICAL, "Host OOM while enumerating Level Zero devices\n");
            goto cleanup;
        }
        if (!CHECK_CU(zeDeviceGet(drivers[driver_idx], &device_count, devices))) {
            free(devices);
            goto cleanup;
        }

        for (uint32_t i = 0; i < device_count && !ok; i++) {
            ze_device_properties_t props = { .stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES };
            ze_context_desc_t ctx_desc = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC };
            size_t page_size = 0;

            if (!CHECK_CU(zeDeviceGetProperties(devices[i], &props))) {
                continue;
            }
            if (props.type != ZE_DEVICE_TYPE_GPU) {
                continue;
            }
            if (!allow_integrated && (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)) {
                continue;
            }
            if (seen++ != device_id) {
                continue;
            }

            aimdo_xpu_driver = drivers[driver_idx];
            aimdo_active_device = devices[i];
            aimdo_active_device_id = device_id;

            if (!CHECK_CU(zeContextCreate(aimdo_xpu_driver, &ctx_desc, &aimdo_cuda_ctx))) {
                goto selected_cleanup;
            }
            if (!CHECK_CU(aimdo_device_total_mem(&vram_capacity, aimdo_active_device))) {
                goto selected_cleanup;
            }
            if (CHECK_CU(zeVirtualMemQueryPageSize(
                    aimdo_cuda_ctx, aimdo_active_device, (2 << 20), &page_size)) && page_size) {
                aimdo_vmm_page_size = page_size;
            }
            if (!CHECK_CU(aimdo_device_get_name(dev_name, dev_name_size, aimdo_active_device))) {
                snprintf(dev_name, dev_name_size, "<unknown>");
            }
            ok = true;
            continue;

selected_cleanup:
            if (aimdo_cuda_ctx) {
                zeContextDestroy(aimdo_cuda_ctx);
                aimdo_cuda_ctx = NULL;
            }
            aimdo_active_device = NULL;
            aimdo_active_device_id = -1;
        }

        free(devices);
    }

    if (!ok) {
        log(ERROR, "No supported Intel XPU device matched index %d%s\n", device_id,
            allow_integrated ? "" : " (discrete GPUs only)");
    }

cleanup:
    free(drivers);
    return ok;
}
#endif

bool cuda_budget_deficit() {
    uint64_t now = GET_TICK();
    static uint64_t last_check = 0;
    size_t free_vram = 0;
    size_t total_vram = 0;

    if (now - last_check < 2000) {
        return true;
    }
    last_check = now;
    total_vram_last_check = total_vram_usage;
    if (!CHECK_CU(aimdo_mem_get_info(&free_vram, &total_vram))) {
        return false;
    }
    deficit_sync = (ssize_t)VRAM_HEADROOM - (ssize_t)free_vram;
    return true;
}

SHARED_EXPORT
void aimdo_analyze() {
    size_t free_bytes = 0, total_bytes = 0;

    log(DEBUG, "--- VRAM Stats ---\n");

    CHECK_CU(aimdo_mem_get_info(&free_bytes, &total_bytes));
    log(DEBUG, "  Aimdo Recorded Usage:  %7zu MB\n", total_vram_usage / M);
    log(DEBUG, "  %s:  %7zu MB / %7zu MB Free\n",
        aimdo_backend_name(), free_bytes / M, total_bytes / M);

    vbars_analyze(true);
    allocations_analyze();
}

SHARED_EXPORT
uint64_t get_total_vram_usage() {
    return total_vram_usage;
}

SHARED_EXPORT
bool init(int cuda_device_id) {
    char dev_name[256];

    log_reset_shots();

#if defined(AIMDO_INTEL_XPU)
    if (!init_xpu_device(cuda_device_id, dev_name, sizeof(dev_name)) ||
        !plat_init(aimdo_active_device)) {
        return false;
    }
#else
    CUdevice dev;

    if (!CHECK_CU(cuDeviceGet(&dev, cuda_device_id)) ||
        !CHECK_CU(aimdo_device_total_mem(&vram_capacity, dev)) ||
        !CHECK_CU(cuDevicePrimaryCtxRetain(&aimdo_cuda_ctx, dev)) ||
        !CHECK_CU(cuCtxSetCurrent(aimdo_cuda_ctx)) ||
        !plat_init(dev)) {
        return false;
    }
    aimdo_active_device = dev;
    aimdo_active_device_id = cuda_device_id;

    if (!CHECK_CU(aimdo_device_get_name(dev_name, sizeof(dev_name), dev))) {
        sprintf(dev_name, "<unknown>");
    }
#endif

    log(INFO, "comfy-aimdo inited for %s GPU: %s (VRAM: %zu MB, VMM page: %zu KB)\n",
        aimdo_backend_name(), dev_name, (size_t)(vram_capacity / M), aimdo_vmm_page_size / K);
    if (
#if defined(AIMDO_INTEL_XPU)
        !aimdo_allow_unsafe_xpu_evict
#else
        false
#endif
    ) {
        log(WARNING, "Intel XPU eviction/free paths require explicit validation. "
                     "Set AIMDO_XPU_ALLOW_UNSAFE_EVICT=1 only for controlled testing.\n");
    }
    return true;
}

SHARED_EXPORT
void cleanup() {
    plat_cleanup();
#if defined(AIMDO_INTEL_XPU)
    if (aimdo_cuda_ctx) {
        zeContextDestroy(aimdo_cuda_ctx);
        aimdo_cuda_ctx = NULL;
    }
    aimdo_active_device = NULL;
    aimdo_active_device_id = -1;
    aimdo_xpu_driver = NULL;
#endif
}

SHARED_EXPORT
const char *get_backend_name(void) {
    return aimdo_backend_name();
}

SHARED_EXPORT
int get_backend_kind(void) {
    return AIMDO_BACKEND_KIND;
}

SHARED_EXPORT
uint64_t get_vmm_page_size(void) {
    return aimdo_vmm_page_size;
}

SHARED_EXPORT
bool backend_supports_direct_tensor_import(void) {
#if defined(AIMDO_INTEL_XPU)
    return false;
#else
    return true;
#endif
}
