#!/usr/bin/env python3
"""Host-side tests of compiler/spirv/cu2spv.py's IR rewrites (no device needed).

legalize_intrinsics: intrinsics LLVM's SPIR-V back end does not legalize are
written with ones it does, keeping their LangRef meaning:
  llvm.lrint / llvm.llrint   -> llvm.rint then fptosi
  llvm.lround / llvm.llround -> llvm.round then fptosi
  llvm.{u,s}{min,max}.i1     -> and / or
With OCU_SPV_LLC (and OCU_SPV_LLVM_AS) set, the rewritten IR also goes
through llc for spirv64, which refused the original.

    [OCU_SPV_LLC=<llc> OCU_SPV_LLVM_AS=<llvm-as>] python3 -m unittest test_cu2spv
"""
import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
spec = importlib.util.spec_from_file_location("cu2spv", REPO / "compiler" / "spirv" / "cu2spv.py")
cu2spv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cu2spv)
LLC = os.environ.get("OCU_SPV_LLC")
LLVM_AS = os.environ.get("OCU_SPV_LLVM_AS")

MODULE = """target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64"

define spir_kernel void @k(ptr addrspace(1) %o64, ptr addrspace(1) %o32, ptr addrspace(1) %ob, float %x, double %y, i32 %a, i32 %b) {
  %r1 = call i64 @llvm.llrint.i64.f32(float %x)
  %r2 = tail call i32 @llvm.lrint.i32.f64(double %y)
  %r3 = call i64 @llvm.llround.i64.f64(double noundef %y)
  %r4 = call i32 @llvm.lround.i32.f32(float %x) #0
  %p = icmp slt i32 %a, %b
  %q = icmp ugt i32 %a, 7
  %m1 = call i1 @llvm.umin.i1(i1 %p, i1 %q)
  %m2 = call i1 @llvm.umax.i1(i1 %p, i1 %q)
  %m3 = tail call i1 @llvm.smin.i1(i1 %p, i1 %q)
  %m4 = call i1 @llvm.smax.i1(i1 noundef %p, i1 noundef %q)
  %s1 = add i64 %r1, %r3
  %w2 = sext i32 %r2 to i64
  %w4 = sext i32 %r4 to i64
  %s2 = add i64 %w2, %w4
  %s = add i64 %s1, %s2
  store i64 %s, ptr addrspace(1) %o64
  %b1 = and i1 %m1, %m2
  %b2 = or i1 %m3, %m4
  %bb = xor i1 %b1, %b2
  %z = zext i1 %bb to i32
  store i32 %z, ptr addrspace(1) %ob
  ret void
}

declare i64 @llvm.llrint.i64.f32(float)
declare i32 @llvm.lrint.i32.f64(double)
declare i64 @llvm.llround.i64.f64(double)
declare i32 @llvm.lround.i32.f32(float)
declare i1 @llvm.umin.i1(i1, i1)
declare i1 @llvm.umax.i1(i1, i1)
declare i1 @llvm.smin.i1(i1, i1)
declare i1 @llvm.smax.i1(i1, i1)
attributes #0 = { nounwind }
"""


class Legalize(unittest.TestCase):
    def setUp(self):
        self.out = cu2spv.legalize_intrinsics(MODULE)

    def test_rint_round_to_int(self):
        o = self.out
        self.assertIn("%ocu_rint.1 = call float @llvm.rint.f32(float %x)", o)
        self.assertIn("%r1 = fptosi float %ocu_rint.1 to i64", o)
        self.assertIn("%ocu_rint.2 = call double @llvm.rint.f64(double %y)", o)
        self.assertIn("%r2 = fptosi double %ocu_rint.2 to i32", o)
        self.assertIn("%ocu_round.3 = call double @llvm.round.f64(double %y)", o)
        self.assertIn("%r3 = fptosi double %ocu_round.3 to i64", o)
        self.assertIn("%ocu_round.4 = call float @llvm.round.f32(float %x)", o)
        self.assertIn("%r4 = fptosi float %ocu_round.4 to i32", o)
        for d in ("declare float @llvm.rint.f32(float)", "declare double @llvm.rint.f64(double)",
                  "declare double @llvm.round.f64(double)", "declare float @llvm.round.f32(float)"):
            self.assertEqual(o.count(d), 1, d)
        for name in ("llrint", "lround", "llround"):
            self.assertNotIn(f"call i64 @llvm.{name}.", o)
            self.assertNotIn(f"call i32 @llvm.{name}.", o)
        self.assertNotIn("call i32 @llvm.lrint.", o)

    def test_i1_min_max(self):
        o = self.out
        # unsigned: true (1) > false (0); signed: true (-1) < false (0)
        self.assertIn("%m1 = and i1 %p, %q", o)
        self.assertIn("%m2 = or i1 %p, %q", o)
        self.assertIn("%m3 = or i1 %p, %q", o)
        self.assertIn("%m4 = and i1 %p, %q", o)
        self.assertNotRegex(o, r"call i1 @llvm\.[us](min|max)\.i1\(")

    def test_numbered_values(self):
        # clang's output numbers its values: the new value must be a named one
        src = "  %24 = call i64 @llvm.llrint.i64.f32(float %23)\n"
        o = cu2spv.legalize_intrinsics(src)
        self.assertIn("%ocu_rint.1 = call float @llvm.rint.f32(float %23)", o)
        self.assertIn("%24 = fptosi float %ocu_rint.1 to i64", o)

    def test_second_run_new_names(self):
        src = "  %ocu_rint.4 = call float @llvm.rint.f32(float %a)\n  %v = call i64 @llvm.llrint.i64.f32(float %b)\n"
        self.assertIn("%ocu_rint.5 = call float @llvm.rint.f32(float %b)", cu2spv.legalize_intrinsics(src))

    def test_logical_and_or(self):
        src = ("  %a = select i1 %p, i1 %q, i1 false\n"
               "  %o = select i1 %p, i1 true, i1 %q\n"
               "  %s = select i1 %p, i1 %q, i1 %r\n"
               "  %w = select i1 %p, i32 %x, i32 0\n")
        o = cu2spv.legalize_intrinsics(src)
        self.assertIn("%a = and i1 %p, %q", o)
        self.assertIn("%o = or i1 %p, %q", o)
        self.assertIn("%s = select i1 %p, i1 %q, i1 %r", o)   # not a logical and / or
        self.assertIn("%w = select i1 %p, i32 %x, i32 0", o)  # not i1

    @unittest.skipUnless(LLC and LLVM_AS, "OCU_SPV_LLC / OCU_SPV_LLVM_AS not set")
    def test_llc_logical_or(self):
        # llc -O2 for spirv64 made G_UMIN/G_UMAX on s1 from such selects and stopped
        # (HeCBench unfold-cuda); with plain or it compiles
        # (llvm-reduce of that program's kernel; llc 23.1.6 stops on the original)
        mod = MODULE.split("define spir_kernel")[0] + """
define spir_kernel void @l(i1 %a, i1 %b) {
entry:
  %x = select i1 %a, i1 true, i1 %b
  %w = zext i1 %x to i64
  br label %loop

loop:
  %i = phi i64 [ %w, %entry ], [ %n, %loop ]
  %n = add i64 %i, 1
  %e = icmp eq i64 %i, 1
  br label %loop
}
"""
        def llc(text, tmp, name):
            ll, bc, spv = (Path(tmp) / f"{name}{e}" for e in (".ll", ".bc", ".spv"))
            ll.write_text(text)
            r = subprocess.run([LLVM_AS, str(ll), "-o", str(bc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            return subprocess.run([LLC, "-mtriple=spirv64-unknown-unknown", "-O2", "-filetype=obj", str(bc), "-o", str(spv)],
                                  capture_output=True, text=True)
        with tempfile.TemporaryDirectory() as tmp:
            before = llc(mod, tmp, "before")
            after = llc(cu2spv.legalize_intrinsics(mod), tmp, "after")
            self.assertEqual(after.returncode, 0, after.stderr[-2000:])
            if before.returncode == 0:
                self.skipTest("this llc compiles the logical or as it is (the rewrite is not needed there)")

    def test_wider_min_max_untouched(self):
        src = "  %v = call i32 @llvm.umin.i32(i32 %a, i32 %b)\n"
        self.assertEqual(cu2spv.legalize_intrinsics(src), src)

    def test_existing_declaration_kept_once(self):
        src = MODULE + "declare float @llvm.rint.f32(float)\n"
        self.assertEqual(cu2spv.legalize_intrinsics(src).count("declare float @llvm.rint.f32(float)"), 1)

    @unittest.skipUnless(LLC and LLVM_AS, "OCU_SPV_LLC / OCU_SPV_LLVM_AS not set")
    def test_llc_takes_the_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("orig", MODULE), ("new", self.out)):
                ll, bc, spv = (Path(tmp) / f"{name}{e}" for e in (".ll", ".bc", ".spv"))
                ll.write_text(text)
                r = subprocess.run([LLVM_AS, str(ll), "-o", str(bc)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                r = subprocess.run([LLC, "-mtriple=spirv64-unknown-unknown", "-O2", "-filetype=obj", str(bc), "-o", str(spv)],
                                   capture_output=True, text=True)
                if name == "new":
                    self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                    self.assertGreater(spv.stat().st_size, 0)


SPIN = """define spir_kernel void @wait(ptr addrspace(1) %f, ptr addrspace(4) %g, ptr addrspace(3) %s, ptr addrspace(1) %o) {
entry:
  br label %loop
loop:
  %v = load volatile i32, ptr addrspace(1) %f, align 4, !tbaa !5
  %c = icmp eq i32 %v, 0
  br i1 %c, label %loop, label %next
next:
  %w = load volatile i64, ptr addrspace(4) %g, align 8
  %d = icmp ne i64 0, %w
  br i1 %d, label %done, label %next
done:
  %a = load volatile i32, ptr addrspace(1) %f, align 4
  %b = load volatile i32, ptr addrspace(3) %s, align 4
  %e = icmp eq i32 %b, 3
  %sum = add i32 %a, %b
  store i32 %sum, ptr addrspace(1) %o, align 4
  br i1 %e, label %done, label %out
out:
  %x = load volatile float, ptr addrspace(1) %f, align 4
  ret void
}
"""


class SpinLoads(unittest.TestCase):
    """volatile loads that decide a branch (wait loops) on global or generic
    memory become seq_cst atomic loads: the only load an Arc Pro B70 kernel
    saw a host write to page-locked memory with"""

    def test_wait_loops(self):
        o = cu2spv.spin_loads(SPIN)
        self.assertIn("%v = load atomic volatile i32, ptr addrspace(1) %f seq_cst, align 4", o)
        self.assertIn("%w = load atomic volatile i64, ptr addrspace(4) %g seq_cst, align 8", o)
        self.assertNotIn("!tbaa", o.split("%c = icmp")[0])  # atomic loads take no tbaa here

    def test_others_untouched(self):
        o = cu2spv.spin_loads(SPIN)
        self.assertIn("%a = load volatile i32, ptr addrspace(1) %f, align 4", o)  # feeds arithmetic
        self.assertIn("%b = load volatile i32, ptr addrspace(3) %s, align 4", o)  # shared memory
        self.assertIn("%x = load volatile float, ptr addrspace(1) %f, align 4", o)  # not an integer

    def test_narrow_untouched(self):
        # 16-bit atomics need SPV_INTEL_16bit_atomics (llc stops: HeCBench logan-cuda)
        src = SPIN.replace("load volatile i32, ptr addrspace(1) %f, align 4, !tbaa !5\n  %c = icmp eq i32",
                           "load volatile i16, ptr addrspace(1) %f, align 2, !tbaa !5\n  %c = icmp eq i16")
        self.assertIn("%v = load volatile i16, ptr addrspace(1) %f, align 2", cu2spv.spin_loads(src))

    def test_off_switch(self):
        os.environ["OCU_SPV_SPIN_LOADS"] = "0"
        try:
            self.assertEqual(cu2spv.spin_loads(SPIN), SPIN)
        finally:
            del os.environ["OCU_SPV_SPIN_LOADS"]

    def test_per_function_names(self):
        # %1 is a branch condition in the second function only: the first one's load stays
        src = ("define void @a(ptr addrspace(1) %p) {\n  %1 = load volatile i32, ptr addrspace(1) %p, align 4\n  ret void\n}\n"
               "define void @b(ptr addrspace(1) %p, i32 %1) {\n  %2 = icmp eq i32 %1, 0\n  br i1 %2, label %x, label %x\nx:\n  ret void\n}\n")
        self.assertEqual(cu2spv.spin_loads(src), src)

    @unittest.skipUnless(LLC and LLVM_AS, "OCU_SPV_LLC / OCU_SPV_LLVM_AS not set")
    def test_llc_takes_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            ll, bc, spv = (Path(tmp) / f"s{e}" for e in (".ll", ".bc", ".spv"))
            ll.write_text(MODULE.split("define spir_kernel")[0] + cu2spv.spin_loads(SPIN) + "!5 = !{}\n")
            r = subprocess.run([LLVM_AS, str(ll), "-o", str(bc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([LLC, "-mtriple=spirv64-unknown-unknown", "-O2", "-filetype=obj", str(bc), "-o", str(spv)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])


GLOBALS = MODULE.split("define spir_kernel")[0] + """%struct.P = type { i32, [3 x float] }

@c_coeff = protected addrspace(1) externally_initialized constant [16 x float] zeroinitializer, align 4
@d_table = protected addrspace(1) externally_initialized global [4 x float] [float 1.000000e+00, float 2.000000e+00, float 3.000000e+00, float 4.000000e+00], align 4
@c_p = protected addrspace(1) externally_initialized constant %struct.P zeroinitializer, align 4
@tab = internal addrspace(1) constant [2 x i32] [i32 5, i32 6], align 4
@__hip_cuid_1 = addrspace(1) global i8 0

define spir_func float @helper(i32 %i) {
  %p = getelementptr inbounds [4 x i8], ptr addrspace(1) @c_coeff, i32 %i
  %a = load float, ptr addrspace(1) %p, align 4
  %b = load float, ptr addrspace(1) getelementptr inbounds nuw (i8, ptr addrspace(1) @c_p, i64 8), align 4
  %s = fadd float %a, %b
  ret float %s
}

define spir_kernel void @k(ptr addrspace(1) %o, i32 %i) {
entry:
  %h = call spir_func float @helper(i32 %i)
  %t = getelementptr inbounds [4 x i8], ptr addrspace(1) @d_table, i32 %i
  %x = load float, ptr addrspace(1) %t, align 4
  %y = load i32, ptr addrspace(4) addrspacecast (ptr addrspace(1) @c_p to ptr addrspace(4)), align 4
  %z = getelementptr inbounds [4 x i8], ptr addrspace(1) @tab, i32 %i
  %s = fadd float %h, %x
  store float %s, ptr addrspace(1) %o, align 4
  ret void
}

define spir_kernel void @plain(ptr addrspace(1) %o) {
  store float 0.0, ptr addrspace(1) %o, align 4
  ret void
}
"""


class GlobalsBlock(unittest.TestCase):
    """__device__ / __constant__ variables move into one block the backend
    allocates; host code finds them by "global" lines (cudaMemcpyToSymbol)"""

    def setUp(self):
        self.ll, self.meta = cu2spv.globals_to_block(GLOBALS, ["sparam k p8 v4", "sparam plain p8"])

    def test_meta(self):
        m = self.meta
        self.assertIn("sparam k p8 v4 glob", m)  # uses them (also through helper)
        self.assertIn("sparam plain p8", m)       # does not
        self.assertIn("global c_coeff 0 64", m)
        self.assertIn("global d_table 64 16", m)
        self.assertIn("global c_p 80 16", m)
        self.assertIn("ginit __ocu_ginit_1 64 16", m)
        self.assertFalse(any(l.startswith("global tab ") or "__hip_cuid" in l for l in m))  # constant table, marker

    def test_parameters_and_uses(self):
        o = self.ll
        self.assertIn("define spir_func float @helper(i32 %i, ptr addrspace(1) noundef %ocu_glob)", o)
        self.assertIn("define spir_kernel void @k(ptr addrspace(1) %o, i32 %i, ptr addrspace(1) noundef %ocu_glob)", o)
        self.assertIn("call spir_func float @helper(i32 %i, ptr addrspace(1) %ocu_glob)", o)
        self.assertIn("define spir_kernel void @plain(ptr addrspace(1) %o) {", o)
        body = o.split("define spir_kernel void @k")[1].split("\n}")[0]
        self.assertNotIn("@d_table", body)
        self.assertNotIn("@c_p", body)
        self.assertIn("@tab", body)  # stays a SPIR-V constant

    @unittest.skipUnless(LLVM_AS, "OCU_SPV_LLVM_AS not set")
    def test_valid_ir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ll = Path(tmp) / "g.ll"
            ll.write_text(self.ll)
            r = subprocess.run([LLVM_AS, str(ll), "-o", os.devnull], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])

    def test_address_taken_left_alone(self):
        src = GLOBALS + "@fp = addrspace(1) global ptr @helper\n"
        ll, meta = cu2spv.globals_to_block(src, ["sparam k p8 v4"])
        self.assertIs(ll, src)


BYVAL = MODULE.split("define spir_kernel")[0] + """%struct.Big = type { [3 x [48 x ptr]], [48 x i64], [320 x i8], [320 x i32], i32 }
%struct.Small = type { i32, i32 }

define protected spir_kernel void @k(i32 noundef %0, ptr nofree noundef readonly byval(%struct.Big) align 8 captures(none) %1, ptr addrspace(1) noundef %2) {
  %4 = getelementptr inbounds nuw i8, ptr %1, i64 1536
  %5 = load i8, ptr %4, align 1
  %6 = zext i8 %5 to i32
  %7 = add i32 %6, %0
  %8 = sitofp i32 %7 to float
  store float %8, ptr addrspace(1) %2, align 4
  ret void
}

define protected spir_kernel void @small(ptr noundef byval(%struct.Small) align 4 %0, ptr addrspace(1) noundef %1) {
  %3 = load i32, ptr %0, align 4
  store i32 %3, ptr addrspace(1) %1, align 4
  ret void
}
"""


class ByvalBuffers(unittest.TestCase):
    """kernel arguments over ARG_LIMIT bytes: the largest byval parameters
    come through a global pointer ("b<size>") and are copied at entry"""

    def setUp(self):
        self.ll, self.meta = cu2spv.byval_buffers(BYVAL, ["sparam k v4 v3144 p8", "sparam small v8 p8"])

    def test_meta(self):
        self.assertEqual(self.meta, ["sparam k v4 b3144 p8", "sparam small v8 p8"])

    def test_kernel(self):
        o = self.ll
        self.assertIn("define protected spir_kernel void @k(i32 noundef %0, ptr addrspace(1) noalias noundef readonly align 8 %1, ptr addrspace(1) noundef %2) {", o)
        self.assertIn("  %ocu_bv.1 = alloca [3144 x i8], align 8", o)
        self.assertIn("call void @llvm.memcpy.p0.p1.i64(ptr align 8 %ocu_bv.1, ptr addrspace(1) align 8 %1, i64 3144, i1 false)", o)
        self.assertIn("%4 = getelementptr inbounds nuw i8, ptr %ocu_bv.1, i64 1536", o)
        self.assertEqual(o.count("declare void @llvm.memcpy.p0.p1.i64("), 1)
        self.assertIn("define protected spir_kernel void @small(ptr noundef byval(%struct.Small) align 4 %0", o)  # fits: untouched

    def test_limit(self):
        ll, meta = cu2spv.byval_buffers(BYVAL, ["sparam k v4 v1000 p8"])  # 1012 bytes: fits
        self.assertEqual(ll, BYVAL)
        self.assertEqual(meta, ["sparam k v4 v1000 p8"])

    def test_direct_reads(self):
        # after opt: only addressed and read, so the buffer is read in place
        o = cu2spv.byval_direct(self.ll)
        self.assertNotIn("alloca", o)
        self.assertNotIn("call void @llvm.memcpy", o)
        self.assertIn("%4 = getelementptr inbounds nuw i8, ptr addrspace(1) %1, i64 1536", o)
        self.assertIn("%5 = load i8, ptr addrspace(1) %4, align 1", o)

    def test_direct_keeps_copy_for_other_uses(self):
        src = self.ll.replace("  %5 = load i8, ptr %4, align 1",
                              "  call void @sink(ptr %4)\n  %5 = load i8, ptr %4, align 1") + "declare void @sink(ptr)\n"
        o = cu2spv.byval_direct(src)
        self.assertIn("%ocu_bv.1 = alloca [3144 x i8], align 8", o)
        self.assertIn("call void @sink(ptr %4)", o)

    @unittest.skipUnless(LLC and LLVM_AS, "OCU_SPV_LLC / OCU_SPV_LLVM_AS not set")
    def test_llc_takes_direct(self):
        with tempfile.TemporaryDirectory() as tmp:
            ll, bc, spv = (Path(tmp) / f"d{e}" for e in (".ll", ".bc", ".spv"))
            ll.write_text(cu2spv.byval_direct(self.ll))
            r = subprocess.run([LLVM_AS, str(ll), "-o", str(bc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([LLC, "-mtriple=spirv64-unknown-unknown", "-O2", "-filetype=obj", str(bc), "-o", str(spv)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])

    @unittest.skipUnless(LLC and LLVM_AS, "OCU_SPV_LLC / OCU_SPV_LLVM_AS not set")
    def test_llc_takes_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            ll, bc, spv = (Path(tmp) / f"b{e}" for e in (".ll", ".bc", ".spv"))
            ll.write_text(self.ll)
            r = subprocess.run([LLVM_AS, str(ll), "-o", str(bc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([LLC, "-mtriple=spirv64-unknown-unknown", "-O2", "-filetype=obj", str(bc), "-o", str(spv)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])


DIV = """define spir_kernel void @k(ptr addrspace(1) %o, i64 %a, i64 %b) {
  %q = sdiv i64 %a, %b
  %r = urem i64 %a, %b
  store i64 %q, ptr addrspace(1) %o, align 8
  store i64 %r, ptr addrspace(1) %o, align 8
  ret void
}
"""


class Div64(unittest.TestCase):
    """64-bit / and % take a 32-bit division when both operands are small
    (non-negative and < 2^31 for the signed ones, < 2^32 unsigned); the test
    is one unsigned compare (a 64-bit shift right there was miscompiled by
    IGC 2.41 in HeCBench lrn-cuda)"""

    def setUp(self):
        self.o = cu2spv.bypass_div64(DIV)

    def test_calls_and_helpers(self):
        o = self.o
        self.assertIn("%q = call i64 @__ocu_sdiv64(i64 %a, i64 %b)", o)
        self.assertIn("%r = call i64 @__ocu_urem64(i64 %a, i64 %b)", o)
        self.assertIn("%s = icmp ult i64 %o, 2147483648", o.split("@__ocu_sdiv64(i64 %a, i64 %b) alwaysinline")[1])
        self.assertIn("%s = icmp ult i64 %o, 4294967296", o.split("@__ocu_urem64(i64 %a, i64 %b) alwaysinline")[1])
        self.assertNotIn("lshr i64 %o", o)

    @unittest.skipUnless(LLVM_AS, "OCU_SPV_LLVM_AS not set")
    def test_valid_ir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ll, bc = Path(tmp) / "d.ll", Path(tmp) / "d.bc"
            ll.write_text(self.o)
            r = subprocess.run([LLVM_AS, str(ll), "-o", str(bc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


LOCALGEP = """@h = internal addrspace(3) global [14 x i32] undef, align 4
@g = internal addrspace(3) global [4 x i64] undef, align 8

define spir_kernel void @k(ptr addrspace(1) %o, i32 %s, i1 %c) {
entry:
  %a = atomicrmw add ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @h, i64 52), i32 1 syncscope("device") monotonic, align 4
  %b = load i32, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @h, i64 8), align 4
  store i64 7, ptr addrspace(3) getelementptr inbounds nuw ([8 x i8], ptr addrspace(3) @g, i64 2), align 8
  call void @f(ptr addrspace(4) addrspacecast (ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @h, i64 4) to ptr addrspace(4)))
  call void @f3(ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @h, i64 12))
  %x = atomicrmw add ptr addrspace(3) @h, i32 1 syncscope("device") monotonic, align 4
  br i1 %c, label %t, label %e
t:
  br label %e
e:
  %p = phi ptr addrspace(3) [ getelementptr inbounds nuw (i8, ptr addrspace(3) @h, i64 16), %t ], [ @h, %entry ]
  %v = load i32, ptr addrspace(3) %p, align 4
  %r = add i32 %a, %b
  store i32 %r, ptr addrspace(1) %o, align 4
  ret void
}
declare void @f(ptr addrspace(4))
declare void @f3(ptr addrspace(3))
"""


class LocalConstGeps(unittest.TestCase):
    """constant getelementptrs on shared-memory variables used as operands:
    LLVM 23's SPIR-V back end scaled their byte offsets by the use's element
    size (HeCBench segsort), so they become instructions before the use"""

    def setUp(self):
        self.o = cu2spv.local_const_geps(LOCALGEP)

    def test_operands_become_instructions(self):
        o = self.o
        self.assertIn("  %__ocu_lgep1 = getelementptr inbounds i8, ptr addrspace(3) @h, i64 52\n"
                      "  %a = atomicrmw add ptr addrspace(3) %__ocu_lgep1, i32 1", o)
        self.assertIn("  %__ocu_lgep2 = getelementptr inbounds i8, ptr addrspace(3) @h, i64 8\n"
                      "  %b = load i32, ptr addrspace(3) %__ocu_lgep2, align 4", o)
        self.assertIn("  %__ocu_lgep3 = getelementptr inbounds [8 x i8], ptr addrspace(3) @g, i64 2\n"
                      "  store i64 7, ptr addrspace(3) %__ocu_lgep3, align 8", o)
        self.assertIn("call void @f3(ptr addrspace(3) %__ocu_lgep4)", o)  # a call argument

    def test_left_alone(self):
        o = self.o
        # inside another constant expression, a phi operand, a plain variable
        self.assertIn("addrspacecast (ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @h, i64 4) to", o)
        self.assertIn("[ getelementptr inbounds nuw (i8, ptr addrspace(3) @h, i64 16), %t ]", o)
        self.assertIn("%x = atomicrmw add ptr addrspace(3) @h, i32 1", o)
        self.assertEqual(o.count("__ocu_lgep") , 8)  # 4 definitions, 4 uses

    def test_off(self):
        os.environ["OCU_SPV_LOCAL_GEP"] = "0"
        try:
            self.assertEqual(cu2spv.local_const_geps(LOCALGEP), LOCALGEP)
        finally:
            del os.environ["OCU_SPV_LOCAL_GEP"]

    def test_global_and_generic(self):
        # the same operand form on a global (1) or generic (4) variable: a
        # misplaced index there is an access outside the variable (a GPU page
        # fault), so these become instructions too, keeping their address space
        src = ("@t = internal addrspace(1) constant [16 x i32] zeroinitializer, align 4\n"
               "define spir_kernel void @k(ptr addrspace(1) %o) {\n"
               "entry:\n"
               "  %a = load i32, ptr addrspace(1) getelementptr inbounds nuw (i8, ptr addrspace(1) @t, i64 52), align 4\n"
               "  %b = atomicrmw add ptr addrspace(4) getelementptr (i8, ptr addrspace(4) @u, i64 8), i32 1 seq_cst, align 4\n"
               "  %c = load i32, ptr addrspace(1) getelementptr inbounds (i8, ptr addrspace(3) @h, i64 4), align 4\n"
               "  ret void\n"
               "}\n")
        o = cu2spv.local_const_geps(src)
        self.assertIn("  %__ocu_lgep1 = getelementptr inbounds i8, ptr addrspace(1) @t, i64 52\n"
                      "  %a = load i32, ptr addrspace(1) %__ocu_lgep1, align 4", o)
        # no inbounds in the source: none added
        self.assertIn("  %__ocu_lgep2 = getelementptr i8, ptr addrspace(4) @u, i64 8\n"
                      "  %b = atomicrmw add ptr addrspace(4) %__ocu_lgep2, i32 1", o)
        # result and base in different address spaces is not this form: left alone
        self.assertIn("getelementptr inbounds (i8, ptr addrspace(3) @h, i64 4)", o)
        self.assertEqual(o.count("__ocu_lgep"), 4)
        # the global's own definition is not touched
        self.assertTrue(o.startswith("@t = internal addrspace(1) constant"))


class HostVisibleVariables(unittest.TestCase):
    """what makes cu2spv warn when the __device__ / __constant__ block rewrite
    does not happen: variables the host reaches by symbol"""

    def test_matches_device_and_constant_variables(self):
        self.assertTrue(cu2spv.HOST_VISIBLE_VAR.search(
            "@d = addrspace(1) externally_initialized global i32 0, align 4\n"))
        self.assertTrue(cu2spv.HOST_VISIBLE_VAR.search(
            '@"c v" = protected addrspace(1) externally_initialized constant [4 x float] zeroinitializer, align 4\n'))

    def test_ignores_tables_shared_and_markers(self):
        for line in ("@t = internal addrspace(1) constant [4 x i32] [i32 1, i32 2, i32 3, i32 4], align 4\n",
                     "@s = internal addrspace(3) global [4 x i32] undef, align 4\n",
                     "@__hip_cuid_abc = addrspace(1) externally_initialized global i8 0\n",
                     "@llvm.used = appending addrspace(1) global [1 x ptr] [ptr @k]\n"):
            self.assertIsNone(cu2spv.HOST_VISIBLE_VAR.search(line), line)

    @unittest.skipUnless(LLVM_AS, "OCU_SPV_LLVM_AS not set")
    def test_valid_ir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ll, bc = Path(tmp) / "g.ll", Path(tmp) / "g.bc"
            ll.write_text(self.o)
            r = subprocess.run([LLVM_AS, str(ll), "-o", str(bc)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
