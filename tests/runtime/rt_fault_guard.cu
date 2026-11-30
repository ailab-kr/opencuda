// The OpenCL backend's GPU fault guard refuses to use the GPU while a fault is
// recorded: a marker file (OCU_OPENCL_FAULT_MARKER) or a kernel GPU fault
// dump of an Intel device (OCU_OPENCL_FAULT_DUMPS stands in for
// /sys/class/devcoredump here). Only the refusing cases are checked, so no
// work reaches the GPU: safe to run on a GPU that is in a bad state.
//   ocu-nvcc --ocu-target=spirv tests/runtime/rt_fault_guard.cu -o rt_fault_guard
//   OCU_BACKEND=opencl ./rt_fault_guard
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int child(const char *mode)
{
    void *p = nullptr;
    cudaError_t e = cudaMalloc(&p, 1 << 20);
    std::printf("  %s: cudaMalloc -> %s\n", mode, cudaGetErrorName(e));
    return e == cudaSuccess ? 0 : 1;  // 1 = refused
}

static int run(const char *mode, const std::string &marker, const std::string &dumps)
{
    pid_t pid = fork();
    if (pid == 0) {
        setenv("OCU_OPENCL_FAULT_MARKER", marker.c_str(), 1);
        setenv("OCU_OPENCL_FAULT_DUMPS", dumps.c_str(), 1);
        _exit(child(mode));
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

    // a marker file: refused
    FILE *f = std::fopen(marker.c_str(), "w");
    std::fprintf(f, "2026-11-30 04:44:46 UTC pid 1 device \"test\": a queued command ended with an error\n");
    std::fclose(f);
    check(run("marker", marker, empty) == 1, "refused while a fault marker exists");
    std::remove(marker.c_str());

    // a GPU fault dump of an Intel device: refused
    std::string dev = dumps + "/devcd7/failing_device";
    mkdir(dumps.c_str(), 0700);
    mkdir((dumps + "/devcd7").c_str(), 0700);
    mkdir(dev.c_str(), 0700);
    f = std::fopen((dev + "/vendor").c_str(), "w");
    std::fprintf(f, "0x8086\n");
    std::fclose(f);
    check(run("intel dump", marker, dumps) == 1, "refused while an Intel GPU fault dump is listed");

    std::system(("rm -rf " + dir).c_str());
    std::printf("%s: %d checks, %d failed\n", failed ? "FAIL" : "PASS", checks, failed);
    return failed ? 1 : 0;
}
