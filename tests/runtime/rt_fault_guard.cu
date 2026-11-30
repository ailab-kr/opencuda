// The OpenCL backend's GPU fault guard refuses to use the GPU while a fault is
// recorded: a marker file (OCU_OPENCL_FAULT_MARKER) or a kernel GPU fault
// dump of an Intel device (OCU_OPENCL_FAULT_DUMPS stands in for
// /sys/class/devcoredump here). Refused means no device is listed and the
// GPU driver is never reached: device count, device properties (which run a
// probe kernel when a device is listed) and allocation all fail, and the
// process never opens a GPU device node (/dev/dri). Only refusing cases are
// checked, so no work reaches the GPU: safe on a GPU that is in a bad state.
//   ocu-nvcc --ocu-target=spirv tests/runtime/rt_fault_guard.cu -o rt_fault_guard
//   OCU_BACKEND=opencl ./rt_fault_guard
#include <cuda_runtime.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

// a file descriptor of this process open on a GPU device node
static bool gpu_node_open()
{
    DIR *d = opendir("/proc/self/fd");
    if (d == nullptr) return false;
    bool open = false;
    while (dirent *e = readdir(d)) {
        char p[64], target[PATH_MAX];
        snprintf(p, sizeof p, "/proc/self/fd/%s", e->d_name);
        ssize_t n = readlink(p, target, sizeof target - 1);
        if (n <= 0) continue;
        target[n] = '\0';
        if (strncmp(target, "/dev/dri/", 9) == 0) open = true;
    }
    closedir(d);
    return open;
}

// 0: the GPU was used; 1: refused, driver untouched; 2: refused but a GPU node was opened
static int child(const char *mode)
{
    int n = -1;
    cudaError_t ec = cudaGetDeviceCount(&n);
    cudaDeviceProp prop;
    cudaError_t ep = cudaGetDeviceProperties(&prop, 0);
    void *p = nullptr;
    cudaError_t em = cudaMalloc(&p, 1 << 20);
    bool node = gpu_node_open();
    std::printf("  %s: cudaGetDeviceCount -> %s (%d), cudaGetDeviceProperties -> %s, cudaMalloc -> %s, GPU node open: %s\n",
                mode, cudaGetErrorName(ec), n, cudaGetErrorName(ep), cudaGetErrorName(em), node ? "yes" : "no");
    if (em == cudaSuccess || ep == cudaSuccess) return 0;
    return node ? 2 : 1;
}

static int run(const char *mode, const std::string &marker, const std::string &dumps)
{
    std::fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        setenv("OCU_OPENCL_FAULT_MARKER", marker.c_str(), 1);
        setenv("OCU_OPENCL_FAULT_DUMPS", dumps.c_str(), 1);
        int r = child(mode);
        std::fflush(stdout);
        _exit(r);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

int main()
{
    char tmpl[] = "/tmp/ocu_fault_guard_XXXXXX";
    const char *root = mkdtemp(tmpl);
    if (root == nullptr) return 2;
    std::string dir = root, marker = dir + "/gpu-fault", empty = dir + "/no-dumps", dumps = dir + "/dumps";
    mkdir(empty.c_str(), 0700);
    int checks = 0, failed = 0;
    auto check = [&](bool ok, const char *what) { ++checks; if (!ok) { ++failed; std::printf("FAIL: %s\n", what); } };

    // a marker file: refused, before the driver is reached
    FILE *f = std::fopen(marker.c_str(), "w");
    std::fprintf(f, "2026-11-30 04:44:46 UTC pid 1 device \"test\": a queued command ended with an error\n");
    std::fclose(f);
    check(run("marker", marker, empty) == 1, "refused, without reaching the driver, while a fault marker exists");
    std::remove(marker.c_str());

    // a GPU fault dump of an Intel device: refused, before the driver is reached
    std::string dev = dumps + "/devcd7/failing_device";
    mkdir(dumps.c_str(), 0700);
    mkdir((dumps + "/devcd7").c_str(), 0700);
    mkdir(dev.c_str(), 0700);
    f = std::fopen((dev + "/vendor").c_str(), "w");
    std::fprintf(f, "0x8086\n");
    std::fclose(f);
    check(run("intel dump", marker, dumps) == 1, "refused, without reaching the driver, while an Intel GPU fault dump is listed");

    std::system(("rm -rf " + dir).c_str());
    std::printf("%s: %d checks, %d failed\n", failed ? "FAIL" : "PASS", checks, failed);
    return failed ? 1 : 0;
}
