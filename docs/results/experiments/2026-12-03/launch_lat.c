// Back-to-back launch cost of small dependent kernels on an in-order OpenCL queue (the shape of LLM token
// generation: hundreds of short kernels per token). Variants: queue profiling on/off, an event per launch or none,
// kernel length (work per kernel). Prints wall time per launch after warm-up.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static const char *src =
    "kernel void k(global float *x, int n, int it) {\n"
    "    const int i = get_global_id(0);\n"
    "    if (i >= n) return;\n"
    "    float v = x[i];\n"
    "    for (int j = 0; j < it; ++j) v = v * 0.999f + 0.001f;\n"
    "    x[i] = v;\n"
    "}\n";

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }

int main(void)
{
    cl_platform_id plats[8]; cl_uint np; clGetPlatformIDs(8, plats, &np);
    cl_device_id dev = 0;
    for (cl_uint i = 0; i < np && !dev; ++i) clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_int err; cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    clBuildProgram(p, 1, &dev, "", NULL, NULL);
    cl_kernel k = clCreateKernel(p, "k", &err);
    const int n = 1 << 16;
    cl_mem x = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n * 4, NULL, &err);
    for (int prof = 0; prof < 2; ++prof) {
        cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, prof ? CL_QUEUE_PROFILING_ENABLE : 0, 0};
        cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
        for (int withev = 0; withev < 2; ++withev)
            for (int it = 0; it <= 400; it += 200) {
                clSetKernelArg(k, 0, sizeof x, &x); clSetKernelArg(k, 1, 4, &n); clSetKernelArg(k, 2, 4, &it);
                size_t g = n, l = 256;
                const int N = 3000;
                double best = 1e30, gpu = 0;
                for (int rep = 0; rep < 3; ++rep) {
                    clFinish(q);
                    const double t0 = now();
                    for (int i = 0; i < N; ++i) {
                        cl_event ev = NULL;
                        clEnqueueNDRangeKernel(q, k, 1, NULL, &g, &l, 0, NULL, withev ? &ev : NULL);
                        if (ev) {
                            if (prof && i == N - 1) {
                                clWaitForEvents(1, &ev);
                                cl_ulong s, e; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &s, NULL);
                                clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &e, NULL); gpu = (e - s) / 1e3;
                            }
                            clReleaseEvent(ev);
                        }
                    }
                    clFinish(q);
                    const double t = (now() - t0) / N;
                    if (t < best) best = t;
                }
                printf("profiling %d, event per launch %d, loop %3d: %.2f us per launch%s", prof, withev, it, best, prof && withev ? "" : "\n");
                if (prof && withev) printf(" (one kernel alone on the GPU clock: %.2f us)\n", gpu);
            }
        clReleaseCommandQueue(q);
    }
    return 0;
}
