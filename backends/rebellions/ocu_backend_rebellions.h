/*
 * ocu_backend_rebellions.h -- the Rebellions NPU backend's entry point.
 * No kernels: the backend offers the operator table (ocu_ops.h) through
 * get_provider("ops"); each plan is compiled by the RBLN compiler.
 */
#ifndef OCU_BACKEND_REBELLIONS_H
#define OCU_BACKEND_REBELLIONS_H

#include "ocu_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

const ocu_backend *ocu_backend_rebellions(void);

#ifdef __cplusplus
}
#endif

#endif /* OCU_BACKEND_REBELLIONS_H */
