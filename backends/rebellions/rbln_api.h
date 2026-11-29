/*
 * rbln_api.h -- the part of the RBLN runtime C API (Rebellions NPUs) the
 * Rebellions backend calls, resolved at run time from librbln_runtime.so
 * (package rbln-sdk), so building needs nothing from Rebellions.
 *
 * Written for this project from the public RBLN SDK documentation
 * (docs.rbln.ai, "C API" and "C/C++ installation"): function names,
 * parameters and the layout struct as documented. Not derived from the
 * vendor header (rbln/rbln.h). Numeric enum values the documentation does
 * not give are marked; they are only used for checks that can be relaxed.
 */
#ifndef OCU_RBLN_API_H
#define OCU_RBLN_API_H

#include <stddef.h>
#include <stdint.h>

typedef struct RBLNModel RBLNModel;
typedef struct RBLNRuntime RBLNRuntime;

/* RBLNRetCode: SUCCESS = 0 is documented; the others are "not zero". */
typedef int RBLNRetCode;
#define RBLN_SUCCESS 0

/* RBLNDType: NONE = -1, INT8 = 0, then FLOAT16, FLOAT32, INT16, INT32,
   INT64 in this order (documented order; values after INT8 assumed
   consecutive -- to confirm on an installed SDK). No bfloat16 entry. */
typedef int RBLNDType;
#define RBLN_DT_INT8    0
#define RBLN_DT_FLOAT16 1
#define RBLN_DT_FLOAT32 2
#define RBLN_DT_INT16   3
#define RBLN_DT_INT32   4
#define RBLN_DT_INT64   5

typedef struct RBLNTensorLayout {
    RBLNDType dtype;
    size_t    elemsize;
    int       ndim;
    int32_t   shape[256];
    char      name[256];
} RBLNTensorLayout;

typedef struct rbln_api {
    RBLNModel *(*create_model)(const char *path);
    void (*destroy_model)(RBLNModel *m);
    RBLNRuntime *(*create_runtime)(RBLNModel *m, const char *name, int device_id, int input_info_index);
    void (*destroy_runtime)(RBLNRuntime *rt);
    uint32_t (*get_num_inputs)(RBLNRuntime *rt);
    uint32_t (*get_num_outputs)(RBLNRuntime *rt);
    const RBLNTensorLayout *(*get_input_layout)(RBLNRuntime *rt, uint64_t idx);
    const RBLNTensorLayout *(*get_output_layout)(RBLNRuntime *rt, uint64_t idx);
    uint64_t (*get_layout_nbytes)(const RBLNTensorLayout *layout);
    void *(*get_input)(RBLNRuntime *rt, uint64_t idx);
    void *(*get_output)(RBLNRuntime *rt, uint64_t idx);
    RBLNRetCode (*run)(RBLNRuntime *rt);
    const char *(*get_last_error_msg)(void);
} rbln_api;

/* The runtime's entry points, or NULL when the RBLN SDK is not installed
   (the backend then reports no devices). OCU_RBLN_LIBRARY names the file. */
const rbln_api *rbln_load(void);

#endif /* OCU_RBLN_API_H */
