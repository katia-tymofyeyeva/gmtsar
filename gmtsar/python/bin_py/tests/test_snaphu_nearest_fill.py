#!/usr/bin/env python3
"""snaphu._nearest_fill: success is judged by the output grid, not nearest_grid's exit code
(which was always 1, see nearest_grid.c); a missing output stops the run."""
import os
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

UTILS = Path(__file__).resolve().parent.parent.parent / "utils"
sys.path.insert(0, str(UTILS))
for name, attr in (("grdsample_wrapper", "grdsample"), ("xyz2grd_wrapper", "xyz2grd_file")):
    if name not in sys.modules:
        m = types.ModuleType(name)
        setattr(m, attr, lambda *a, **k: None)
        sys.modules[name] = m
import snaphu  # noqa: E402


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.old = os.getcwd(), os.environ["PATH"]
        os.chdir(self.d)
        os.environ["PATH"] = f"{self.d}:{os.environ['PATH']}"
        Path("phase_tmp.grd").write_text("in")

    def tearDown(self):
        os.chdir(self.old[0])
        os.environ["PATH"] = self.old[1]

    def stub(self, body):
        p = Path(self.d, "nearest_grid")
        p.write_text("#!/bin/sh\n" + body + "\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)

    def test_exit_1_with_output_is_success(self):
        self.stub('echo filled > "$2"; exit 1')          # the old C behaviour
        snaphu._nearest_fill("phase_tmp.grd", "tmp.grd", 300)
        self.assertEqual(Path("tmp.grd").read_text().strip(), "filled")

    def test_no_output_stops(self):
        self.stub("exit 0")
        with self.assertRaises(SystemExit):
            snaphu._nearest_fill("phase_tmp.grd", "tmp.grd", 300)

    def test_stale_output_not_mistaken_for_success(self):
        Path("tmp.grd").write_text("stale")
        self.stub("exit 1")
        with self.assertRaises(SystemExit):
            snaphu._nearest_fill("phase_tmp.grd", "tmp.grd", 300)


if __name__ == "__main__":
    unittest.main()
