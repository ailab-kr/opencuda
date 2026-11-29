/*
 * rbln_load.c -- find the RBLN runtime library (librbln_runtime.so, from the
 * rbln-sdk package) at run time and resolve the entry points of rbln_api.h.
 * The RBLN SDK is published for Debian/Ubuntu only; elsewhere the library
 * is not found and the backend reports no devices.
 */
#define _GNU_SOURCE
#include "rbln_api.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define RBLN_LIB_DEFAULT "rbln_runtime.dll" /* no Windows SDK is published; kept for symmetry */
static void *lib_open(const char *p) { return (void *)LoadLibraryA(p); }
static void *lib_sym(void *lib, const char *n) { return (void *)(uintptr_t)GetProcAddress((HMODULE)lib, n); }
static void lib_close(void *lib) { FreeLibrary((HMODULE)lib); }
#else
#include <dlfcn.h>
#define RBLN_LIB_DEFAULT "librbln_runtime.so"
static void *lib_open(const char *p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static void *lib_sym(void *lib, const char *n) { return dlsym(lib, n); }
static void lib_close(void *lib) { dlclose(lib); }
#endif

static rbln_api g_api;
static const rbln_api *g_loaded;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static int resolve(void *lib, void **slot, const char *name)
{
    *slot = lib_sym(lib, name);
    return *slot != NULL;
}

static void load_once(void)
{
    const char *path = getenv("OCU_RBLN_LIBRARY");
    void *lib = lib_open(path != NULL && path[0] != '\0' ? path : RBLN_LIB_DEFAULT);
#if !defined(_WIN32)
    if (lib == NULL && (path == NULL || path[0] == '\0')) lib = lib_open("/usr/local/lib/librbln_runtime.so");
#endif
    if (lib == NULL) return;
    rbln_api a;
    memset(&a, 0, sizeof(a));
    int ok = 1;
#define RB_SYM(field, name) ok &= resolve(lib, (void **)&a.field, name)
    RB_SYM(create_model, "rbln_create_model");
    RB_SYM(destroy_model, "rbln_destroy_model");
    RB_SYM(create_runtime, "rbln_create_runtime");
    RB_SYM(destroy_runtime, "rbln_destroy_runtime");
    RB_SYM(get_num_inputs, "rbln_get_num_inputs");
    RB_SYM(get_num_outputs, "rbln_get_num_outputs");
    RB_SYM(get_input_layout, "rbln_get_input_layout");
    RB_SYM(get_output_layout, "rbln_get_output_layout");
    RB_SYM(get_layout_nbytes, "rbln_get_layout_nbytes");
    RB_SYM(get_input, "rbln_get_input");
    RB_SYM(get_output, "rbln_get_output");
    RB_SYM(run, "rbln_run");
    RB_SYM(get_last_error_msg, "rbln_get_last_error_msg");
#undef RB_SYM
    if (!ok) {
        lib_close(lib);
        return;
    }
    g_api = a;
    g_loaded = &g_api; /* stays loaded for the process */
}

const rbln_api *rbln_load(void)
{
    pthread_once(&g_once, load_once);
    return g_loaded;
}
