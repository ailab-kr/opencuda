"""hecbench_compare.sh guards: a failing program runs once, a new GPU fault
record stops the whole batch (and a stopped batch does not restart), SKIP
leaves programs out. Uses fake programs, no compiler and no GPU."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "bench" / "hecbench_compare.sh"
NEEDED = ("bash", "bc", "timeout", "make", "stat")

MAKEFILE = """all:
\t@true
run:
\t@echo run >> {count}
\t@{action}
"""


@unittest.skipUnless(all(shutil.which(t) for t in NEEDED), "needs bash, bc, timeout, make, stat")
class CompareGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = self.tmp / "hb" / "src"
        self.out = self.tmp / "out"
        self.faults = self.tmp / "faults"
        self.faults.mkdir()
        self.marker = self.tmp / "gpu-fault"   # the OpenCL backend's fault marker (absent)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def program(self, name, action):
        d = self.src / name
        d.mkdir(parents=True)
        (d / "Makefile").write_text(MAKEFILE.format(count=self.tmp / f"{name}.runs", action=action))

    def runs(self, name):
        p = self.tmp / f"{name}.runs"
        return len(p.read_text().split()) if p.exists() else 0

    def run_script(self, **env):
        e = dict(os.environ, HECBENCH=str(self.tmp / "hb"), OUT=str(self.out), OCU_ENV="/dev/null",
                 TOOLS="ocu", FAULT_DIR=str(self.faults), OCU_OPENCL_FAULT_MARKER=str(self.marker))
        e.update(env)
        return subprocess.run(["bash", str(SCRIPT)], env=e, capture_output=True, text=True, timeout=120)

    def csv(self):
        return (self.out / "results_full.csv").read_text().splitlines()

    def test_failing_program_runs_once_and_fault_stops_batch(self):
        self.program("a-cuda", "echo PASS")
        self.program("b-cuda", "exit 3")
        # a GPU fault record appears while c runs
        self.program("c-cuda", f"sleep 1.1; touch {self.faults}/devcd1; echo PASS")
        self.program("d-cuda", "echo PASS")
        r = self.run_script()
        self.assertEqual(r.returncode, 2, r.stderr)
        rows = self.csv()
        self.assertIn("a-cuda,ocu,pass", "\n".join(rows))
        self.assertIn("b-cuda,ocu,crash", "\n".join(rows))
        self.assertEqual(rows[-1], "STOP gpu fault after c-cuda (ocu)")
        self.assertEqual((self.runs("a-cuda"), self.runs("b-cuda"), self.runs("c-cuda"), self.runs("d-cuda")), (2, 1, 1, 0))
        # a stopped batch does not go on by itself
        r = self.run_script()
        self.assertEqual(r.returncode, 2)
        self.assertEqual(self.runs("d-cuda"), 0)

    def test_fault_marker_present_runs_nothing(self):
        self.program("a-cuda", "echo PASS")
        self.marker.write_text("2026-11-30 04:44:46 UTC pid 1 device \"x\": a queued command ended with an error\n")
        r = self.run_script()
        self.assertEqual(r.returncode, 2)
        self.assertIn("GPU fault is recorded", r.stderr)
        self.assertEqual(self.runs("a-cuda"), 0)

    def test_fault_marker_written_during_a_program_stops_after_it(self):
        self.program("a-cuda", f"echo 'x: fault' >> {self.marker}; echo PASS")
        self.program("b-cuda", "echo PASS")
        r = self.run_script()
        self.assertEqual(r.returncode, 2)
        self.assertEqual(self.csv()[-1], "STOP gpu fault after a-cuda (ocu)")
        self.assertEqual((self.runs("a-cuda"), self.runs("b-cuda")), (2, 0))

    def test_skip_list(self):
        self.program("a-cuda", "echo PASS")
        self.program("b-cuda", "echo PASS")
        skip = self.tmp / "skip.txt"
        skip.write_text("b-cuda\n")
        r = self.run_script(SKIP=str(skip))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.runs("a-cuda"), self.runs("b-cuda")), (2, 0))
        self.assertEqual(self.csv()[-1], "DONE")


if __name__ == "__main__":
    unittest.main()
