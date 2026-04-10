#include "plat.h"

SHARED_EXPORT
void *hostbuf_allocate(uint64_t size) {
    void *ptr = NULL;
    size_t alloc_size = (size_t)size;

    if (!size) {
        return NULL;
    }

    if (!CHECK_CU(aimdo_host_alloc(&ptr, alloc_size))) {
        log(DEBUG, "%s: %s host allocation failed (%zuk)\n",
            __func__, aimdo_backend_name(), alloc_size / K);
        return NULL;
    }

    return ptr;
}

SHARED_EXPORT
void hostbuf_free(void *arg) {
    if (!arg) {
        return;
    }
    CHECK_CU(aimdo_host_free(arg));
}
