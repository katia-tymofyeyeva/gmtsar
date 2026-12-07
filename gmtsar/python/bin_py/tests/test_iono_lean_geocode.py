#!/usr/bin/env python3
"""iono_correct_stack.lean_geocode: geocodes only the corrected grids, with the same
mask and LOS formulas as GMTSAR's geocode, links raln/ralt and unchanged products from
intf/<pair>/, and shares the lon/lat spacing between pairs.  In-memory grid I/O and a
stub projection (identity) -- tests the bookkeeping and the arithmetic, not GMT."""
import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parent.parent.parent / "utils"
sys.path.insert(0, str(UTILS))
STORE = {}


def _key(p):
    return os.path.realpath(p)


def _write(path, data, x, y, node_offset=0, **kw):
    if os.path.lexists(path):
        os.remove(path)
    Path(path).write_bytes(b"x")
    STORE[_key(path)] = (np.array(data), np.array(x, float), np.array(y, float), {"node_offset": node_offset})


def _read(path):
    d, x, y, i = STORE[_key(path)]
    return d.copy(), x.copy(), y.copy(), dict(i)


CALLS = []


def fake_proj(trans, gi, go, cache=None, **kw):
    CALLS.append((gi, go, dict(cache)))
    assert os.path.isfile("raln.grd") and os.path.isfile("ralt.grd")
    cache.setdefault("fine_inc", "0.0005")
    cache.setdefault("crude_inc", "0.005")
    d, x, y, i = _read(gi)
    _write(go, d, x + 100, y + 30, node_offset=1)          # "lon/lat" grid


def fake_ensure(trans, region, verbose=False):
    for f in ("raln.grd", "ralt.grd"):
        Path(f).write_text("built")


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = types.ModuleType("gmt_grd_io")
        g.read_gmt_grd, g.write_gmt_grd = _read, _write
        cls.saved = {k: sys.modules.get(k) for k in ("gmt_grd_io", "proj_ra2ll_lib")}
        sys.modules["gmt_grd_io"] = g
        pr = types.ModuleType("proj_ra2ll_lib")
        pr.proj_ra2ll_fast, pr._ensure_raln_ralt = fake_proj, fake_ensure
        pr._region_from_corr_extent = lambda z, x, y: "-R0/1/0/1"
        sys.modules["proj_ra2ll_lib"] = pr
        l = importlib.machinery.SourceFileLoader("ics_lean", str(UTILS / "iono_correct_stack"))
        sp = importlib.util.spec_from_loader("ics_lean", l)
        cls.m = importlib.util.module_from_spec(sp)
        l.exec_module(cls.m)

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def setUp(self):
        STORE.clear()
        CALLS.clear()
        self.old = os.getcwd()
        self.d = Path(tempfile.mkdtemp())
        os.chdir(self.d)
        os.makedirs("topo")
        Path("topo/trans.dat").write_text("t")
        x, y = np.arange(6.0), np.arange(4.0)
        rng = np.random.default_rng(0)
        self.corr = rng.uniform(0, 0.4, (4, 6)).astype(np.float32)
        self.mask = np.ones((4, 6), np.float32)
        self.mask[0, 0] = np.nan
        self.unw = rng.normal(size=(4, 6)).astype(np.float32)
        for sub in ("p1", "p2"):
            src, out = Path(f"intf/{sub}"), Path(f"intf_iono_sbas/{sub}")
            src.mkdir(parents=True)
            out.mkdir(parents=True)
            _write(src / "corr.grd", self.corr, x, y)
            _write(src / "mask.grd", self.mask, x, y)
            _write(src / "corr_ll.grd", self.corr, x + 100, y + 30)
            if sub == "p1":
                (src / "raln.grd").write_text("from step 4")
                (src / "ralt.grd").write_text("from step 4")
            for nm in ("corr.grd", "mask.grd"):
                os.symlink(os.path.relpath(src / nm, out), out / nm)
            _write(out / "unwrap.grd", self.unw, x, y, node_offset=1)
            _write(out / "phasefilt.grd", self.unw, x, y, node_offset=1)
            _write(out / "ph_iono.grd", self.unw * 0.1, x, y, node_offset=1)
            (out / "NSR_20260101A.PRM").write_text("radar_wavelength = 0.2421\n")

    def tearDown(self):
        os.chdir(self.old)

    def test_outputs_formulas_links(self):
        shared = {}
        self.m.lean_geocode("intf/p1", "intf_iono_sbas/p1", "0.10", shared)
        out = Path("intf_iono_sbas/p1")
        for f in ("unwrap_ll.grd", "unwrap_mask_ll.grd", "phasefilt_ll.grd", "ph_iono_ll.grd", "los_ll.grd"):
            self.assertTrue((out / f).is_file(), f)
        m2 = np.where(self.corr >= 0.10, 1.0, np.nan) * self.mask
        um = _read(out / "unwrap_mask.grd")[0]
        np.testing.assert_allclose(um, self.unw * m2, equal_nan=True)
        los = _read(out / "los_ll.grd")[0]
        np.testing.assert_allclose(los, (um.astype(float) * 0.2421 * -79.58).astype(np.float32), rtol=1e-6,
                                   equal_nan=True)
        self.assertTrue(os.path.islink(out / "raln.grd"))                  # reused from intf/p1
        self.assertEqual((out / "raln.grd").read_text(), "from step 4")
        self.assertTrue(os.path.islink(out / "corr_ll.grd"))
        self.assertEqual([c[0] for c in CALLS], ["unwrap.grd", "unwrap_mask.grd", "phasefilt.grd", "ph_iono.grd"])
        self.assertEqual(shared, {"fine_inc": "0.0005", "crude_inc": "0.005"})

    def test_raln_built_when_missing_and_spacing_shared(self):
        shared = {"fine_inc": "0.0005", "crude_inc": "0.005"}
        self.m.lean_geocode("intf/p2", "intf_iono_sbas/p2", "0.10", shared)
        out = Path("intf_iono_sbas/p2")
        self.assertEqual((out / "raln.grd").read_text(), "built")
        self.assertTrue(all(c[2].get("fine_inc") == "0.0005" for c in CALLS))   # spacing reused

    def test_grid_mismatch_raises_for_fallback(self):
        out = Path("intf_iono_sbas/p1")
        _write(out / "unwrap.grd", np.zeros((3, 6), np.float32), np.arange(6.0), np.arange(3.0))
        with self.assertRaises(ValueError):
            self.m.lean_geocode("intf/p1", str(out), "0.10", {})


if __name__ == "__main__":
    unittest.main()
