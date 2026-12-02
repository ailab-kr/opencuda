/*
 * ocu_copy_provider.h -- optional strided-copy table a backend can offer.
 *
 * A backend returns a pointer to this table from get_provider(OCU_COPY_PROVIDER)
 * or NULL. The backend ABI (OCU_BACKEND_ABI) does not change; the table has its
 * own version and size, and entries are only appended.
 *
 * copy_2d copies `height` rows of `width` bytes; row r starts at
 * src + r * spitch and goes to dst + r * dpitch, as cudaMemcpy2D does. It is
 * one queue command: the runtime uses it instead of `height` mem_copy calls.
 * Version 1 takes OCU_COPY_DEVICE_TO_DEVICE only (others: OCU_ERR_NOT_SUPPORTED,
 * and the runtime falls back to one mem_copy per row). The same range rules as
 * mem_copy apply to every byte touched; overlapping source and destination give
 * an unspecified result, as for cudaMemcpy2D. queue == NULL means synchronous.
 */
#ifndef OCU_COPY_PROVIDER_H
#define OCU_COPY_PROVIDER_H

#include "ocu_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OCU_COPY_PROVIDER         "copy"
#define OCU_COPY_PROVIDER_VERSION 1u

typedef struct ocu_copy_provider {
    uint32_t version;     /* OCU_COPY_PROVIDER_VERSION */
    uint32_t struct_size; /* sizeof(ocu_copy_provider) of the backend */
    ocu_status (*copy_2d)(ocu_device *dev, ocu_queue *queue, void *dst, size_t dpitch,
                          const void *src, size_t spitch, size_t width, size_t height,
                          ocu_copy_dir dir);
} ocu_copy_provider;

/* The backend's table, or NULL when it has none or an unusable version. */
static inline const ocu_copy_provider *ocu_copy_provider_of(const ocu_backend *b)
{
    if (b == NULL || b->get_provider == NULL) return NULL;
    const ocu_copy_provider *t = (const ocu_copy_provider *)b->get_provider(OCU_COPY_PROVIDER);
    if (t == NULL || t->version < 1 || t->struct_size < sizeof(ocu_copy_provider) || t->copy_2d == NULL)
        return NULL;
    return t;
}

#ifdef __cplusplus
}
#endif

#endif /* OCU_COPY_PROVIDER_H */
