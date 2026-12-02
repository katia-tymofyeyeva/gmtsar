#!/usr/bin/env python3
"""s1_stack_auto: pure helpers (SAFE names, footprints, pins, orbit choice, merge mode) and
an end-to-end run with stub commands on PATH that create the files each real GMTSAR step
leaves (no GMT/GMTSAR/data).  Checks the stage order, data.in (master first, orbits),
batch_tops.config values, pair replication across subswaths, merge list (master pair
first), resume, single-subswath mode, failure on missing output, progress/status."""
import datetime as dt
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

UTILS = Path(__file__).resolve().parent.parent.parent / "utils"
SCRIPT = UTILS / "s1_stack_auto"
_l = importlib.machinery.SourceFileLoader("s1_stack_auto_mod", str(SCRIPT))
_s = importlib.util.spec_from_loader("s1_stack_auto_mod", _l)
S = importlib.util.module_from_spec(_s)
_l.exec_module(S)

DATES = ["20240105", "20240117", "20240129", "20240210"]
MASTER = "20240117"


def safe_name(d, frame):
    t0 = 20000 + 25 * frame
    return f"S1A_IW_SLC__1SDV_{d}T0{t0:05d}_{d}T0{t0 + 27:05d}_052000_064A1B_ABCD.SAFE"


def manifest(lat0, lat1, lon0=-117.5, lon1=-114.6, passdir="DESCENDING", tilt=0.3):
    # 4-corner footprint, gml "lat,lon" order, tilted like a real frame
    c = [(lat0, lon0), (lat0 + tilt, lon1), (lat1 + tilt, lon1 - 0.4), (lat1, lon0 - 0.4)]
    coords = " ".join(f"{a},{b}" for a, b in c)
    return f"<x><s1:pass>{passdir}</s1:pass><gml:coordinates>{coords}</gml:coordinates></x>"


STUB = r'''#!/usr/bin/env python3
import glob, os, re, sys
name = os.path.basename(sys.argv[0]); a = sys.argv[1:]
open(os.environ["STUB_LOG"], "a").write(" ".join([name] + a) + "  @" + os.getcwd() + "\n")
FAIL = os.environ.get("STUB_FAIL", "")
def touch(p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True); open(p, "a").close()
def doy(d):
    import datetime as dt
    t = dt.datetime.strptime(d, "%Y%m%d"); return f"{t.year}{t.timetuple().tm_yday - 1:03d}"
if name == "make_dem":
    touch("dem.grd")
elif name == "organize_files_tops_linux.csh":
    if a[2] == "2":
        for safe in open(a[0]).read().split():
            b = os.path.basename(safe); d = b[17:25]
            if d == os.environ.get("STUB_SKIPDATE"):
                continue
            out = f"F0101_F0105/{b[:17]}{d}T020000_{d}T020100_052000_064A1B_ABCD.SAFE"
            for n in (1, 2, 3):
                stem = f"s1a-iw{n}-slc-{a[3]}-{d}t020000-{d}t020100-052000-064a1b-00{n}"
                touch(f"{out}/annotation/{stem}.xml"); touch(f"{out}/measurement/{stem}.tiff")
            import datetime as dt
            t = dt.datetime.strptime(d, "%Y%m%d")
            v0 = (t - dt.timedelta(days=1)).strftime("%Y%m%dT225942")
            v1 = (t + dt.timedelta(days=1)).strftime("%Y%m%dT005942")
            touch(f"S1A_OPER_AUX_POEORB_OPOD_20240301T120000_V{v0}_{v1}.EOF")
elif name == "preproc_batch_tops.csh":
    if FAIL == "preproc":
        sys.exit(0)
    lines = [l.strip() for l in open(a[0]) if l.strip()]
    rows = []
    for k, l in enumerate(lines):
        stem = l.split(":")[0]; d = stem[15:23]; n = stem[6]
        if k: print("Shifting the master PRM by 0 lines...", flush=True)
        st = f"S1_{d}_ALL_F{n}"
        touch(st + ".SLC")
        open(st + ".PRM", "w").write(f"SC_clock_start = {doy(d)}.0834\n")
        bp = {"20240105": 0, "20240117": 30, "20240129": 200, "20240210": 60}[d]
        rows.append(f"{st} {doy(d)}.08 {int(doy(d)) % 1000} 0 {bp} 0 0\n")
    open("baseline_table.dat", "w").write("".join(rows))
elif name == "select_pairs":
    dt_, db = float(a[1]), float(a[2])
    rows = [l.split() for l in open(a[0]) if l.strip()]
    sel = [(x[0], y[0]) for x in rows for y in rows
           if float(x[2]) < float(y[2]) and float(y[2]) - float(x[2]) < dt_ and abs(float(x[4]) - float(y[4])) < db]
    open("intf.in", "w").write("".join(f"{x}:{y}\n" for x, y in sel))
elif name == "intf_tops.csh":
    cfg = dict((l.split()[0], (l.split() + ["", "", ""])[2]) for l in open(a[1]) if l.strip())
    if cfg["proc_stage"] == "1":
        touch("topo/trans.dat"); touch("topo/topo_ra.grd")
    for l in open(a[0]):
        r, p = l.strip().split(":")
        rid = open(f"raw/{r}.PRM").read().split()[2].split(".")[0]
        pid = open(f"raw/{p}.PRM").read().split()[2].split(".")[0]
        if FAIL in (f"intf:{rid}_{pid}", "intf:all"):
            continue
        out = f"intf_all/{rid}_{pid}"
        touch(f"{out}/phasefilt.grd"); touch(f"{out}/corr.grd")
        open(f"{out}/{r}.PRM", "w").write("x"); open(f"{out}/{p}.PRM", "w").write("x")
        if float(cfg["threshold_snaphu"] or 0) and float(cfg["threshold_geocode"] or 0):
            touch(f"{out}/unwrap_ll.grd")
elif name == "create_merge_input.csh":
    mode = int(a[2])
    swaths = {0: (1, 2, 3), 1: (1, 2), 2: (2, 3)}[mode]
    for pid in open(a[0]).read().split():
        parts = []
        for n in swaths:
            prms = sorted(os.path.basename(x) for x in glob.glob(f"{a[1]}/F{n}/intf_all/{pid}/*F{n}.PRM"))
            parts.append(f"{a[1]}/F{n}/intf_all/{pid}/:{prms[0]}:{prms[1]}")
        print(",".join(parts))
elif name == "merge_batch.csh":
    for l in open(a[0]):
        pid = l.split(",")[0].split(":")[0].rstrip("/").split("/")[-1]
        print("Merging START", flush=True); print("SNAPHU.CSH - START", flush=True)
        touch(f"{pid}/unwrap_ll.grd"); touch(f"{pid}/phasefilt.grd")
    touch("trans.dat")
'''


class Helpers(unittest.TestCase):
    def test_safe_info(self):
        sat, t0, t1 = S.safe_info(safe_name("20240117", 0))
        self.assertEqual((sat, t0, t1.minute), ("S1A", dt.datetime(2024, 1, 17, 2, 0, 0), 0))
        self.assertIsNone(S.safe_info("foo.SAFE"))

    def test_pins_descending_order_and_common_coverage(self):
        by = {"a": ("DESCENDING", [[(-117, 33.0), (-114, 33.3), (-114.4, 34.3), (-117.4, 34.0)]]),
              "b": ("DESCENDING", [[(-117, 33.2), (-114, 33.5), (-114.4, 34.5), (-117.4, 34.2)]])}
        pins, p = S.auto_pins(by, 0.05)
        self.assertEqual(p, "DESCENDING")
        self.assertGreater(pins[0][1], pins[1][1])                # north first
        lo = max(33.15, 33.35) + 0.05
        hi = min(34.15, 34.35) - 0.05
        self.assertAlmostEqual(pins[0][1], hi)
        self.assertAlmostEqual(pins[1][1], lo)
        self.assertTrue(-117 < pins[0][0] < -114)

    def test_pins_ascending_and_errors(self):
        by = {"a": ("ASCENDING", [[(-117, 33.0), (-114, 33.3), (-114.4, 34.3), (-117.4, 34.0)]])}
        pins, p = S.auto_pins(by, 0.05)
        self.assertLess(pins[0][1], pins[1][1])                   # south first
        by["b"] = ("ASCENDING", [[(-117, 35.0), (-114, 35.3), (-114.4, 36.3), (-117.4, 36.0)]])
        with self.assertRaises(ValueError):
            S.auto_pins(by, 0.05)

    def test_pick_orbit(self):
        e = ["S1A_OPER_AUX_RESORB_OPOD_20240117T060000_V20240117T010000_20240117T043000.EOF",
             "S1A_OPER_AUX_POEORB_OPOD_20240206T070000_V20240116T225942_20240118T005942.EOF",
             "S1B_OPER_AUX_POEORB_OPOD_20240206T070000_V20240116T225942_20240118T005942.EOF"]
        t0, t1 = dt.datetime(2024, 1, 17, 2), dt.datetime(2024, 1, 17, 2, 1)
        self.assertIn("POEORB", S.pick_orbit(e, "S1A", t0, t1))
        self.assertIn("RESORB", S.pick_orbit(e[:1], "S1A", t0, t1))
        self.assertIsNone(S.pick_orbit(e, "S1C", t0, t1))

    def test_orbit_listing_and_choice(self):
        html = ('<a href="S1A_OPER_AUX_POEORB_OPOD_20251224T070000_V20251203T225942_20251205T005942.EOF.zip">x</a>'
                '<a href="S1A_OPER_AUX_POEORB_OPOD_20251225T080000_V20251203T225942_20251205T005942.EOF.zip">x</a>'
                '<a href="S1A_OPER_AUX_POEORB_OPOD_20251225T080000_V20251203T225942_20251205T005942.EOF.zip">dup</a>'
                '<a href="S1A_OPER_AUX_RESORB_OPOD_20251204T040713_V20251204T001051_20251204T032821.EOF.zip">x</a>'
                '<a href="S1C_OPER_AUX_POEORB_OPOD_20251225T080000_V20251203T225942_20251205T005942.EOF.zip">x</a>')
        names = S.listing_names(html)
        self.assertEqual(len(names), 4)                         # duplicate link dropped
        t0, t1 = dt.datetime(2025, 12, 4, 1, 59, 7), dt.datetime(2025, 12, 4, 1, 59, 59)
        # two POEORB for the same day (what broke the csh downloader): latest production wins
        self.assertIn("_OPOD_20251225T080000_", S.choose_orbit_name(names, "S1A", t0, t1))
        self.assertIn("RESORB", S.choose_orbit_name([n for n in names if "RESORB" in n], "S1A", t0, t1))
        self.assertIsNone(S.choose_orbit_name(names, "S1A", t0 + dt.timedelta(days=3), t1 + dt.timedelta(days=3)))

    def test_missing_shared_libs(self):
        d = tempfile.mkdtemp()
        p = Path(d, "fakeprog")
        p.write_text("#!/bin/sh\necho 'fakeprog: error while loading shared libraries: libgmt.so.6: "
                     "cannot open shared object file: No such file or directory'\nexit 127\n")
        p.chmod(0o755)
        old = os.environ["PATH"]
        os.environ["PATH"] = f"{d}:{old}"
        try:
            bad = S.missing_shared_libs(["fakeprog", "no_such_program_xyz"])
        finally:
            os.environ["PATH"] = old
        self.assertEqual(list(bad), ["fakeprog"])
        self.assertIn("libgmt.so.6", bad["fakeprog"])

    def test_merge_mode(self):
        self.assertEqual([S.merge_mode(x) for x in ([1, 2, 3], [1, 2], [2, 3], [1, 3])], [0, 1, 2, None])


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.bin = self.d / "bin"
        self.bin.mkdir()
        for n in ("gmt", "csh", "wget", "unzip", "make_dem", "select_pairs", "make_s1a_tops", "ext_orb_s1a",
                  "organize_files_tops_linux.csh", "create_frame_tops.csh", "preproc_batch_tops.csh",
                  "intf_tops.csh", "create_merge_input.csh", "merge_batch.csh"):
            (self.bin / n).write_text(STUB)
            (self.bin / n).chmod(0o755)
        share = self.d / "share" / "gmtsar" / "filters"
        share.mkdir(parents=True)
        (share / "gauss5x3").write_text("x")
        sd = self.bin / "gmtsar_sharedir.csh"
        sd.write_text(f"#!/bin/sh\necho {self.d}/share/gmtsar\n")
        sd.chmod(0o755)
        self.case = self.d / "case"
        data = self.case / "data"
        for d in DATES:
            for fr in (0, 1):                                   # two frames per date
                s = data / safe_name(d, fr)
                (s / "measurement").mkdir(parents=True)
                (s / "measurement" / f"s1a-iw1-slc-vv-{d}t0-x.tiff").write_text("x")
                (s / "manifest.safe").write_text(manifest(33.0 + fr * 1.6, 34.8 + fr * 1.6))
        self.log = self.d / "calls.txt"

    def run_it(self, *extra, code=0, env=None):
        e = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", STUB_LOG=str(self.log), **(env or {}))
        r = subprocess.run([sys.executable, str(SCRIPT), str(self.case / "data"), MASTER,
                            "--max-days", "24", "--max-bperp", "100", "--no-orbit-download", *extra],
                           env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(r.returncode, code, r.stdout[-4000:])
        return r.stdout

    def calls(self, name=None):
        c = self.log.read_text().splitlines() if self.log.exists() else []
        return [l for l in c if name is None or l.startswith(name + " ")]

    def test_full_run_three_subswaths(self):
        out = self.run_it()
        self.assertIn("FINISHED", out)
        # pins: descending -> north first, inside the common coverage
        pins = [list(map(float, l.split())) for l in (self.case / "reframed/pins.ll").read_text().splitlines()]
        self.assertGreater(pins[0][1], pins[1][1])
        self.assertEqual(len(self.calls("organize_files_tops_linux.csh")), 2)
        self.assertTrue(self.calls("organize_files_tops_linux.csh")[1].split()[1:5] == ["SAFE_filelist", "pins.ll", "2", "vv"])
        # data.in: master first, orbit names
        di = (self.case / "F2/raw/data.in").read_text().splitlines()
        self.assertEqual(len(di), 4)
        self.assertTrue(di[0].startswith(f"s1a-iw2-slc-vv-{MASTER}"))
        self.assertTrue(all("_POEORB_" in l and l.endswith(".EOF") for l in di))
        self.assertEqual(len(self.calls("preproc_batch_tops.csh")), 3)
        # pairs replicated with the subswath number
        i1 = (self.case / "F1/intf.in").read_text()
        i3 = (self.case / "F3/intf.in").read_text()
        self.assertEqual(i1.replace("_F1", "_F3"), i3)
        # subswath configs: no unwrap/geocode; merge config: 0.2 / .12; S1 values
        c1 = (self.case / "F1/batch_tops.config").read_text()
        cm = (self.case / "merge/batch_tops.config").read_text()
        for k in ("range_dec = 8", "azimuth_dec = 2", "filter_wavelength = 200", "mask_water = 0",
                  "correct_iono = 0", "near_interp = 1", "proc_stage = 2", f"master_image = S1_{MASTER}_ALL_F1"):
            self.assertIn(k, c1)
        self.assertIn("threshold_snaphu = 0\n", c1)
        self.assertIn("threshold_geocode = 0\n", c1)
        self.assertIn("threshold_snaphu = 0.2", cm)
        self.assertIn("threshold_geocode = .12", cm)
        self.assertNotIn("#", c1)
        self.assertIn("region_cut =\n", c1)
        # merge list: master pair first; every pair merged
        ml = (self.case / "merge/merge_list").read_text().splitlines()
        first_id = ml[0].split(":")[0].rstrip("/").split("/")[-1]
        self.assertTrue(first_id.startswith("2024016_"))       # 20240117 = day 16 (Jan 1 = 0)
        npairs = len(i1.splitlines())
        self.assertEqual(len(list((self.case / "merge").glob("*/unwrap_ll.grd"))), npairs)
        self.assertIn("FINISHED", (self.case / "s1_stack_auto.status").read_text())
        logtxt = (self.case / "s1_stack_auto.log").read_text()
        self.assertIn("aligning repeat date 3/3", logtxt)
        self.assertIn(f"merging, unwrapping, geocoding pair", logtxt)
        # rerun: nothing heavy runs again
        self.log.unlink()
        self.run_it()
        heavy = [l for l in self.calls() if l.split()[0] in
                 ("organize_files_tops_linux.csh", "preproc_batch_tops.csh", "intf_tops.csh", "merge_batch.csh", "make_dem")]
        self.assertEqual(heavy, [])

    def test_single_subswath_unwraps_in_intf(self):
        out = self.run_it("--subswaths", "2")
        self.assertIn("single subswath F2", out)
        c = (self.case / "F2/batch_tops.config").read_text()
        self.assertIn("threshold_snaphu = 0.2", c)
        self.assertFalse(self.calls("merge_batch.csh"))
        self.assertTrue(list((self.case / "F2/intf_all").glob("*/unwrap_ll.grd")))

    def test_set_overrides(self):
        self.run_it("--set", "threshold_snaphu=0.15", "--set", "filter_wavelength=300", "--stop-after", "merge")
        self.assertIn("filter_wavelength = 300", (self.case / "F1/batch_tops.config").read_text())
        self.assertIn("threshold_snaphu = 0\n", (self.case / "F1/batch_tops.config").read_text())
        self.assertIn("threshold_snaphu = 0.15", (self.case / "merge/batch_tops.config").read_text())

    def test_missing_interferogram_stops(self):
        out = self.run_it("--subswaths", "1", "2", env={"STUB_FAIL": "intf:2024016_2024040"}, code=1)
        self.assertIn("without intf_all/<pair>/phasefilt.grd: 2024016_2024040", out)
        self.assertIn("STOPPED", (self.case / "s1_stack_auto.status").read_text())

    def test_preproc_without_output_stops(self):
        out = self.run_it(env={"STUB_FAIL": "preproc"}, code=1)
        self.assertIn("preproc_batch_tops.csh did not produce", out)

    def test_skipped_date_warns(self):
        out = self.run_it("--stop-after", "frame", env={"STUB_SKIPDATE": "20240210"})
        self.assertIn("1 date(s) could not be framed", out)

    def test_missing_sharedir_stops_at_start(self):
        (self.bin / "gmtsar_sharedir.csh").unlink()
        out = self.run_it(code=1)
        self.assertIn("gmtsar_sharedir.csh does not point to the GMTSAR filters", out)

    def test_three_failed_pairs_stop_early(self):
        out = self.run_it("--subswaths", "1", "--max-days", "48", "--max-bperp", "500",
                          env={"STUB_FAIL": "intf:all"}, code=1)
        self.assertIn("the last 3 interferograms produced no", out)

    def test_interrupted_merge_pair_redone(self):
        self.run_it()
        pair = sorted(x.name for x in (self.case / "merge").iterdir() if x.is_dir())[-1]
        (self.case / "merge" / pair / "leftover_partial.grd").write_text("x")
        (self.case / "merge/.merging").write_text(pair + "\n")       # as if killed during it
        self.log.unlink()
        out = self.run_it()
        self.assertIn(f"merge of {pair} was interrupted", out)
        self.assertFalse((self.case / "merge" / pair / "leftover_partial.grd").exists())
        self.assertTrue((self.case / "merge" / pair / "unwrap_ll.grd").exists())
        self.assertEqual(len(self.calls("merge_batch.csh")), 1)
        self.assertFalse((self.case / "merge/.merging").exists())

    def test_interrupted_topography_recomputed(self):
        self.run_it("--subswaths", "1", "2")
        one = next((self.case / "F1/intf_all").iterdir())
        for f in one.iterdir():
            f.unlink()
        one.rmdir()
        (self.case / "F1/topo/.topo_inprogress").write_text("x")
        self.log.unlink()
        out = self.run_it("--subswaths", "1", "2")
        self.assertIn("F1: topography was interrupted last time", out)
        self.assertFalse((self.case / "F1/topo/.topo_inprogress").exists())
        self.assertTrue((self.case / "F1/topo/trans.dat").exists())

    def test_leftover_frames_removed(self):
        junk = self.case / "reframed/F9999_F9999/junk.SAFE"
        junk.mkdir(parents=True)
        self.run_it("--stop-after", "frame")
        self.assertFalse(junk.exists())

    def test_bad_subswath_combination(self):
        self.run_it("--subswaths", "1", "3", code=1)


if __name__ == "__main__":
    unittest.main()
