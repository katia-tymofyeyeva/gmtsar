#!/usr/bin/env python3
"""align_batch_nsr: align_skip_existing keeps SLC/ and skips finished dates (marker, or a
pre-marker finished alignment); align_keep_going records a failing date and continues;
default stops at the first failure and names it in SLC/align_failed.txt."""
import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

UTILS = Path(__file__).resolve().parent.parent.parent / "utils"
sys.path.insert(0, str(UTILS))
STEMS = ["NSR_20260101A", "NSR_20260113A", "NSR_20260125A", "NSR_20260206A"]
PRM = "num_rng_bins = 100\nnum_patches = 1\nnum_valid_az = 50\n"


def load():
    l = importlib.machinery.SourceFileLoader("abn", str(UTILS / "align_batch_nsr"))
    sp = importlib.util.spec_from_loader("abn", l)
    m = importlib.util.module_from_spec(sp)
    l.exec_module(m)
    return m


class T(unittest.TestCase):
    def setUp(self):
        self.old = os.getcwd()
        self.d = Path(tempfile.mkdtemp())
        os.chdir(self.d)
        os.makedirs("raw")
        os.makedirs("topo")
        Path("topo/dem.grd").write_text("x")
        for s in STEMS:
            for e in ("PRM", "SLC", "LED"):
                Path(f"raw/{s}.{e}").write_text(PRM if e == "PRM" else "x")
        Path("data.in").write_text("\n".join(STEMS) + "\n")
        for k in ("GMTSAR_ALIGN_SKIP_EXISTING", "GMTSAR_ALIGN_KEEP_GOING"):
            os.environ.pop(k, None)

    def tearDown(self):
        os.chdir(self.old)
        for k in ("GMTSAR_ALIGN_SKIP_EXISTING", "GMTSAR_ALIGN_KEEP_GOING"):
            os.environ.pop(k, None)

    def run_it(self, fail=None, cfg=""):
        m = load()
        done = []

        def fake_run(cmd, *a, **k):
            if cmd.startswith("cp ../raw/"):
                n = cmd.split("/")[-1].split()[0]
                Path(n).write_text(PRM)
            elif cmd.startswith("ln -sf ../raw/"):
                n = cmd.split("/")[-1].split()[0]
                if os.path.lexists(n):
                    os.remove(n)
                os.symlink(f"../raw/{n}", n)
            elif cmd == "cleanup SLC":
                for f in Path("SLC").glob("*"):
                    if f.is_file() or f.is_symlink():
                        f.unlink()

        def fake_align(master, aligned):
            fake_run(f"cp ../raw/{aligned}.PRM .")
            fake_run(f"ln -sf ../raw/{aligned}.SLC .")
            fake_run(f"ln -sf ../raw/{aligned}.LED .")
            if aligned == fail:
                sys.exit(f"geom_align_lib: 10 of 10 cross-correlation points disagree for {aligned}")
            os.makedirs("offsets", exist_ok=True)
            Path(f"offsets/{aligned}_r.grd").write_text("x")
            Path(f"offsets/{aligned}_a.grd").write_text("x")
            os.remove(f"{aligned}.SLC")
            Path(f"{aligned}.SLC").write_text("resampled")
            done.append(aligned)
        m.run = fake_run
        m._align_one = fake_align
        m._verify_aligned = lambda *a: None
        args = ["align_batch_nsr", "data.in"]
        if cfg:
            Path("cfg").write_text(cfg)
            args.append("cfg")
        sys.argv = args
        try:
            m.align_batch_nsr()
            code = 0
        except SystemExit as e:
            code = e.code
        os.chdir(self.d)
        return done, code

    def test_default_stops_and_names_failure(self):
        done, code = self.run_it(fail=STEMS[2])
        self.assertEqual(done, STEMS[1:2])
        self.assertTrue(code)
        self.assertTrue(Path("SLC/align_failed.txt").read_text().startswith(STEMS[2]))

    def test_skip_existing_resumes(self):
        self.run_it(fail=STEMS[2])                                    # first run fails at date 3
        os.environ["GMTSAR_ALIGN_SKIP_EXISTING"] = "1"
        Path("data.in").write_text("\n".join([STEMS[0], STEMS[1], STEMS[3]]) + "\n")   # date 3 excluded
        done, code = self.run_it()
        self.assertEqual(code, 0)
        self.assertEqual(done, [STEMS[3]])                            # date 2 not redone
        self.assertEqual(Path("SLC/align_failed.txt").read_text(), "")

    def test_pre_marker_alignment_recognised(self):
        self.run_it()
        for s in STEMS[1:]:
            os.remove(f"SLC/.aligned_{s}")                            # as in a run made before markers
        done, _ = self.run_it(cfg="align_skip_existing = 1\n")
        self.assertEqual(done, [])

    def test_keep_going(self):
        done, code = self.run_it(fail=STEMS[2], cfg="align_keep_going = 1\n")
        self.assertEqual(code, 0)
        self.assertEqual(done, [STEMS[1], STEMS[3]])
        self.assertTrue(Path("SLC/align_failed.txt").read_text().startswith(STEMS[2] + " geom_align_lib"))
        self.assertFalse(os.path.lexists(f"SLC/{STEMS[2]}.SLC"))       # partial files removed


if __name__ == "__main__":
    unittest.main()
