#!/usr/bin/env python3
"""iono_workflow: a leftover stage marker (.iono_stage<N>_inprogress) re-runs that stage even
though its files exist; a pair folder with .inprogress counts as unfinished; markers are
removed after a successful stage."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

UTILS = Path(__file__).resolve().parent.parent.parent / "utils"
STEMS = ["NSR_20260101A", "NSR_20260113A"]
SUB = "2026001_2026013"
STUB = '#!/bin/sh\necho "$(basename $0) $*" >> "$STUB_LOG"\n'


class T(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.bin = self.d / "bin"
        self.bin.mkdir()
        for n in ("align_batch_nsr_B", "intf_batch_B", "intf_A_on_B_grid", "iono_pair_estimate",
                  "iono_correct_stack"):
            (self.bin / n).write_text(STUB)
            (self.bin / n).chmod(0o755)
        os.makedirs(self.d / "SLC")
        for k, s in enumerate(STEMS):
            (self.d / f"SLC/{s}.PRM").write_text(f"SC_clock_start = {2026001 + 12 * k}.2\n")
        (self.d / "intf.in").write_text(f"{STEMS[0]}:{STEMS[1]}\n")
        (self.d / "cfg").write_text(f"master_image = {STEMS[0]}\n")
        # every stage's outputs already present
        os.makedirs(self.d / "SLC_B")
        for s in STEMS:
            (self.d / f"SLC_B/{s[:-1]}B.SLC").write_text("x")
        for d, files in (("iono_B", ("phase.grd", "corr.grd")), ("iono_A", ("phase.grd", "corr.grd")),
                         ("iono_est", ("I.grd", "sigma.grd", "psi.grd"))):
            os.makedirs(self.d / d / SUB)
            for f in files:
                (self.d / d / SUB / f).write_text("x")
        self.log = self.d / "calls.txt"

    def run_wf(self):
        env = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", STUB_LOG=str(self.log),
                   PYTHONPATH=str(UTILS))
        r = subprocess.run([sys.executable, str(UTILS / "iono_workflow"), "intf.in", "cfg"], cwd=self.d,
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)
        return [l.split()[0] for l in self.log.read_text().splitlines()], r.stdout

    def test_complete_stages_skipped(self):
        calls, _ = self.run_wf()
        self.assertEqual(calls, ["iono_correct_stack"])

    def test_stage_marker_reruns_stage(self):
        (self.d / ".iono_stage3_inprogress").write_text("x")
        calls, out = self.run_wf()
        self.assertEqual(calls, ["intf_A_on_B_grid", "iono_correct_stack"])
        self.assertIn("interrupted last time", out)
        self.assertFalse((self.d / ".iono_stage3_inprogress").exists())

    def test_pair_marker_makes_stage_unfinished(self):
        (self.d / f"iono_est/{SUB}/.inprogress").write_text("x")
        calls, _ = self.run_wf()
        self.assertEqual(calls, ["iono_pair_estimate", "iono_correct_stack"])


if __name__ == "__main__":
    unittest.main()
