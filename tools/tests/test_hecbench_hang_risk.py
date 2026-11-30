"""hecbench_hang_risk.py: loops that can wait for another thread are found,
the lock-free atomicCAS update loop and ordinary loops are not."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import hecbench_hang_risk as h  # noqa: E402


def kinds(src):
    return [k for k, _, _ in h.scan_text(src)]


class HangRiskTests(unittest.TestCase):
    def test_lock_in_condition(self):
        self.assertEqual(kinds("__device__ void f(int *l) { while (atomicCAS(l, 0, 1) != 0); }"), ["lock_spin"])
        self.assertEqual(kinds("__device__ void f(int *l) { while (atomicExch(l, 1) == 1) {} }"), ["lock_spin"])

    def test_lock_result_in_a_variable(self):  # GpuBTree's acquire_lock (btree-cuda)
        src = """__device__ void acquire_lock(uint32_t* nodeAddress) {
          bool isLocked = true;
          while (isLocked) {
            if (lane_id() == 1) {
              isLocked = (atomicOr(nodeAddress + 1, 0x80000000) & 0x80000000) != 0;
            }
            isLocked = __shfl_sync(WARP_MASK, isLocked, 1);
          }
          __threadfence();
        }"""
        self.assertEqual(kinds(src), ["lock_spin"])

    def test_endless_loop_with_lock(self):
        src = "__device__ void f(int *m) { for (;;) { if (atomicCAS(m, 0, 1) == 0) { work(); atomicExch(m, 0); break; } } }"
        self.assertEqual(kinds(src), ["lock_spin"])

    def test_poll(self):
        self.assertEqual(kinds("__device__ void f(int *c, int n) { while (atomicAdd(c, 0) < n); }"), ["atomic_poll"])
        self.assertEqual(kinds("__device__ void f(int *c, int n) { int v; do { v = atomicOr(c, 0); } while (v < n); }"), ["atomic_poll"])
        self.assertEqual(kinds("__device__ void f(cuda::atomic_ref<int> a) { while (a.load() == 0) {} }"), ["atomic_poll"])

    def test_volatile_flag(self):
        self.assertEqual(kinds("__device__ void f(int *p) { while (*(volatile int *)p == 0); }"), ["flag_wait"])
        self.assertEqual(kinds("__device__ volatile int ready;\n__device__ void f() { while (!ready) {} }"), ["flag_wait"])

    def test_grid_sync(self):
        self.assertEqual(kinds("__global__ void k() { cg::grid_group g = cg::this_grid(); g.sync(); grid.sync(); }"), ["grid_sync"])

    def test_not_counted(self):
        cas_update = """__device__ double add(double* a, double v) {
          unsigned long long* p = (unsigned long long*)a, old = *p, assumed;
          do { assumed = old; old = atomicCAS(p, assumed, __double_as_longlong(v + __longlong_as_double(assumed))); }
          while (assumed != old);
          return __longlong_as_double(old);
        }"""
        self.assertEqual(kinds(cas_update), [])
        self.assertEqual(kinds("__global__ void k(int *c, int n) { for (int i = 0; i < n; i++) atomicAdd(c, 1); while (n > 0) n--; }"), [])
        self.assertEqual(kinds("// while (atomicCAS(l, 0, 1));\n/* for (;;) atomicExch(l, 1); */"), [])
        # walking a volatile array with a counter waits for no one
        self.assertEqual(kinds("__device__ void f(volatile int *nstat, int n) { int i = 0; while (i < n && nstat[i] > 0) i++; "
                               "for (int j = 0; j < n && nstat[j]; j++) {} }"), [])
        # BlockReduce is not a lock
        self.assertEqual(kinds("__global__ void k() { while (1) { BlockReduce(t).Sum(x); if (done) break; } }"), [])


if __name__ == "__main__":
    unittest.main()
