# Pathway forward — what's ported, what's not, and why

## Changed 2026-12-07: quick geocoding of corrected pairs (stage 7.5)

Real run (D114): ~16 min per corrected pair, 11-12 h for 71 pairs, because each pair ran GMTSAR's full `geocode` (every grid re-projected incl. unchanged corr/amplitude/masked phases, PostScript/PDF/KML products) after deleting raln/ralt, i.e. a fresh `gmt surface` of the whole trans.dat per pair.
- `iono_correct_stack.lean_geocode()` (default; `--full-geocode` restores the old path; any exception -> full geocode for that pair): links raln.grd/ralt.grd from intf/<pair>/ (step 4 built them from the same trans.dat and corr.grd footprint) or builds them once; mask2 = (corr >= thr ? 1 : NaN) * mask and unwrap_mask = unwrap * mask2 as geocode; projects unwrap, unwrap_mask, phasefilt, ph_iono with the same proj_ra2ll_fast; los_ll = unwrap_mask_ll * wavelength * -79.58 (mm) as geocode; links corr_ll/display_amp_ll from intf/<pair>/; lon/lat spacing computed once and shared. Not produced any more for corrected pairs: phase_mask_ll, phasefilt_mask_ll, plots, KMLs.
- Note for later: the corrected-pair folders never had the gauss_* filter file that proj_ra2ll_fast uses to pick the lon/lat spacing (default pix 60 m instead of filter_wavelength/4), so their *_ll grids differ slightly in spacing/extent from intf/'s (why check_closure needed common-grid resampling). Kept as is so all corrected pairs of a run stay consistent.
- Test: test_iono_lean_geocode.py (3).

## Fixed 2026-12-06: sbas stage 7.5 on a real stack (D114) -- slow stack reads, stuck forked workers

Real run (D114, 71 pairs, B grid 6736 x 6840): filtering the pairs into the 2 x 13 GB stack took ~4 h; then the pair-datum step had not finished after 5 h, and once it did, the 4 inversion workers sat at ~170 % CPU each without completing a single 10-row chunk.
- Stack I/O: the stack .npy files were read through np.memmap with strides (every 8th row/column for the datums; 10 rows of each of 71 layers per inversion task) -> scattered page faults. New `iono_net_lib.npy_*` helpers (header offset via np.lib.format, then seek + readinto/write): datum subsample read layer by layer in 512-row blocks; inversion tasks read one contiguous segment per layer and write one per date; filtered pairs written as one layer each. Identical results (test against numpy slicing).
- Workers: `multiprocessing` "spawn" instead of "fork", with OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1 in the workers. Forking right after the parent's multithreaded BLAS work is a known hang/spin hazard, matching the symptom; one BLAS thread per worker avoids oversubscribing the container's CPU quota.
- Also seen on that machine: orphaned `multiprocessing.spawn` workers (PPID 1, an older env) using ~5 of 7 CPUs for 11 h; not from this pipeline. Killing workers of a live Pool only makes it start replacements -- kill the parent (or orphans directly).
- Restart cost: the filtered stack is cached (stack_meta.json `stacked`), so a restart skips the filtering and redoes only datums + inversion.

## Changed 2026-12-06: `iono_method` defaults to sbas everywhere

User request (after D114's step 7 silently used the network method because its config had no `iono_method` key). With no key, every reader now means sbas: iono_correct_stack, batch_processing step 8 (`--corrected intf_iono_sbas`), nisar_stack_auto (expected output folder), pop_config's template (`iono_method = sbas`), and the NISAR Utilities compare_iono.py / stack_gunw.py (folder choice). An explicit `iono_method = network` still selects the network method. Tests updated (test_iono_correct_stack.py now sets network explicitly; step-8 tests: default -> intf_iono_sbas, + network case).
Also: nisar_stack_auto / s1_stack_auto flush every log line (the >>> lines reached run.log late because stdout redirected to a file is block-buffered; the status file was always current).

## Fixed 2026-12-04: step 7.3 crash when the B grid is one cell wider than A's (D114)

Real report (D114, after 5.2 h of step 7): `intf_A_on_B_grid` -> `box_columns`: "need 13472.000 input columns for 6736 cells, have 13470". A's filtered grid: 13470 cells x 12.5 m = 168.375 km; B's: 6736 x 25 m = 168.40 km, so the last B cell reaches past A's data (2.0000 A cells per B cell in this mode). `box_columns` (used by intf_A_on_B_grid and by iono_pair_estimate's unwrap_from_reference) required every coarse cell to be fully inside the fine grid.
- Now: coarse cells reaching past the last fine column are NaN (no A data there); more than max(2, 1 %) such cells still raises (grids that genuinely don't match). Tests updated (+1, the D114 sizes).
- The "WARNING: B and A grid steps differ" printed by intf_batch_B just before is expected in this mode (B 25 m vs A 12.5 m) and is handled by the A-to-B box averaging.
- Rerun resumes: stage 3's marker makes iono_workflow redo stage 3; stages 1-2 are skipped.

## Built 2026-12-02: automatic resume after a kill (in-progress markers everywhere)

User request after a `pkill` stopped two runs: every step must find where it stopped and pick up automatically. Several resume checks only tested that a file existed, so a file truncated by a kill could be taken as finished. Rule now: a marker is written when an item starts and removed when it completes; a leftover marker = interrupted item -> its outputs are not trusted (removed or overwritten) and it is redone.
- NISAR step 1: `raw/.preproc_inprogress` (pre_proc_batch_nsr); nisar_stack_auto reruns step 1 if present.
- NISAR step 4: `intf/<pair>/.inprogress` (intf_batch; `_pair_finished` and nisar_stack_auto ignore a pair that has it); `topo/.topo_inprogress` around dem2topo_ra (a truncated trans.dat would otherwise pass reuse_topo's check -> removed and recomputed). Step 2 already had per-date markers (`SLC/.aligned_<stem>`).
- NISAR step 7: `.iono_stage<N>_inprogress` per stage (iono_workflow re-runs a stage whose marker is left over even if its files exist); per-pair `.inprogress` in iono_B/, iono_A/, iono_est/, intf_iono*/ (stage-done checks now require all of a pair's files and no marker); iono_B/topo_B/.topo_inprogress; the coarse-estimate cache is written to a temporary name and renamed.
- S1: framing not finished -> leftover reframed/F*_F*, new.SAFE, tmp* removed before organize runs again; `F<n>/topo/.topo_inprogress` around proc_stage 1; `merge/.merging` names the pair merge_batch.csh is on (from its "Merging START" lines) -> that pair folder (with any partial trans.dat) is removed and redone. intf_tops.csh already moves a pair into intf_all/ only when finished; preproc_batch_tops writes baseline_table.dat only at the end.
- Tests: test_iono_workflow_resume.py (3), test_s1_stack_auto.py +3, test_nisar_stack_auto.py +2, test_intf_batch_skip_existing.py +1.

## Fixed 2026-12-02: Sentinel-1 interferograms empty -- `gmtsar_sharedir.csh: Command not found`

Real report (s1_stack_auto, intf_tops.csh): filter.csh calls `gmtsar_sharedir.csh` to locate share/gmtsar/filters; it was not on PATH, the filter path was empty ("Can't open filter"), and every interferogram had no amp/real/imag/phase/corr/phasefilt grids. The file is generated by configure from gmtsar/csh/gmtsar_sharedir.csh.in and deleted by `make spotless`; install.py skips configure when config.mk exists, so a lost copy was never regenerated (the NISAR path uses the Python `filter` and was unaffected).
- install.py: `_ensure_sharedir_csh()` after make install regenerates it (config.status, else writes it from the prefix), makes it executable before the csh scripts are linked into bin/, warns if share/gmtsar/filters is missing.
- s1_stack_auto: startup check that `gmtsar_sharedir.csh` points to a directory with filters/gauss5x3; and it stops after 3 consecutive interferograms without output instead of running through all pairs. Tests +2.

## Built 2026-12-02: exclude dates / resume alignment without redoing finished dates

Real report (D114, 24 repeats): alignment of NSR_20260517A (11/24) stopped after 2.7 h with "geom_align_lib: 10 of 10 cross-correlation points are more than 0.5 px from the median measured-minus-geometric residual (median: range +36.053, azimuth -66.503 px)". Rerunning would have redone everything: align_batch_nsr began with `cleanup SLC`.
- `align_batch_nsr`: `align_skip_existing = 1` (config or env GMTSAR_ALIGN_SKIP_EXISTING) keeps SLC/ and skips repeats already aligned: marker SLC/.aligned_<stem> (written after each verified alignment), or for runs made before the marker, a resampled (non-symlink) SLC + offsets/<stem>_{r,a}.grd + LED + PRM with the master's dimensions. `align_keep_going = 1` (or env GMTSAR_ALIGN_KEEP_GOING) records a failing repeat in SLC/align_failed.txt, removes its partial files and continues; default stops at the first failure and writes that date to align_failed.txt. Defaults unchanged (0/0).
- `nisar_stack_auto`: `--exclude DATE ...` (YYYYMMDD or granule names), remembered in <case>/excluded_dates.txt; `--drop-failed` excludes failing dates automatically. data.in, raw/stem_data.in (step 1's own list kept as raw/stem_data_all.in) and raw/baseline_table_used.dat (select_pairs input) carry only the kept dates; preprocessing is not redone; step 2 always runs with skip-existing, so excluding a date never re-aligns the others. Without --drop-failed a failed alignment stops with the date and the --exclude command to rerun. Also: stem_data.in is written master-first from the master granule (previously the first line of step 1's list was taken as master).
- Tests: `test_align_batch_nsr_resume.py` (4), `test_nisar_stack_auto.py` +3 (stop with hint, exclude resumes without redoing step 1 or aligned dates, drop-failed).

## Built 2026-12-01: `check_ab_alignment` — diagnostics for the Frequency-B registration (read-only) — synthetic tests only

Question from the user: is it valid that B is never aligned by itself (B master assumed on A master's geometry; B repeats resampled with A's offset grids, align_batch_nsr_B)? Diagnostics first, before any alternative alignment.
- (a) A vs B of the same date (master, or `--all-dates`), unaligned raw/ SLCs: A intensity box-averaged onto the B pixel grid (true ratio and near-range offset from the PRMs, done block-wise so the full-resolution A image is never held in memory), both averaged over `--az-looks` lines, patch-by-patch correlation. Expected 0.
- (b) residual registration of each aligned B repeat (SLC_B/) against the B master at full B range resolution. Expected 0; any residual IS the error of the A-derived alignment (sign-free).
- Estimator: normalised log-intensity; the second image's patch is enlarged by the search margin and not tapered (tapering both biased the peak towards zero lag on smooth texture), FFT correlation, peak refined on a 1/50 grid from the cross-power spectrum by matrix-multiply DFTs (Guizar-Sicairos 2008; a parabola through integer samples halved a 0.3 px shift in the synthetic test).
- Output `ab_alignment/`: offsets.csv, summary.csv (median, robust sigma, mean, n per test), PNG per test (maps + histograms).
- Test: `test_check_ab_alignment.py` (synthetic textured scene with independent speckle per image, A at 40 MHz, B 7.998x coarser): recovers +0.30 B px / +3 lines (a), -0.20 B px (b), 0 for unshifted. Synthetic lesson: a texture with energy near the B Nyquist biases sub-pixel estimates (aliasing); real scenes may show some of that too.

## Fixed 2026-12-01: s1_stack_auto first real run -- all 54 dates "could not be framed"

Real report, two separate causes in the framing log:
1. `make_s1a_tops: error while loading shared libraries: libgmt.so.6` on every call, so no PRM, empty azimuths, `awk ... syntax error`, csh `if: Expression Syntax`, and organize_files_tops skipped every date. Environment, not code: the compiled programs could not find GMT's library (env not active in that shell, or a binary without rpath). s1_stack_auto now runs make_s1a_tops, ext_orb_s1a, SAT_llt2rat, assemble_tops, stitch_tops, resamp, SAT_baseline once at startup and stops with the message if any cannot load a shared library.
2. POEORB never found: `download_sentinel_orbits_linux.csh` greps the month listing for the day's validity window; when a month lists two POEORB files for the same window, `$orbit` has two words and `if ("x" == $orbit"x")` is a csh syntax error, aborting it (organize then fell back to RESORB, which did download). s1_stack_auto now downloads the orbits itself before framing (Python, urllib): step.esa.int listings for the validity-start month(s), POEORB before RESORB, latest production time, unzipped into reframed/; organize's `ls *EOF | grep` then finds them. `--no-orbit-download` to skip. Tests +2 (listing parse incl. duplicate links and two POEORB for one day; shared-library check).

## Fixed 2026-11-24: spurious "WARN: command exited 1: nearest_grid phase_tmp.grd tmp.grd 300"

Real report (NISAR run, unwrapping with `near_interp = 1`). Root cause: `gmtsar/nearest_grid.c` main() ended with `return (1);` unconditionally (upstream code), so the program exits 1 even when it filled and wrote the grid; `gmtsar_lib.run()` warns on any nonzero exit, so every interferogram printed the warning although the filling worked. The flip side: a real failure looked the same, and the following `mv tmp.grd phase_tmp.grd` (file_shuttle, which also only warns) would then leave the UNFILLED phase for snaphu without stopping.
- `snaphu.py`: both `nearest_grid` calls go through `_nearest_fill()`, which removes a stale output first, runs it, and judges success by the output grid (stops if none). Effective immediately, no rebuild.
- `nearest_grid.c`: returns EXIT_SUCCESS after GMT_Destroy_Session; the ignored `return EXIT_FAILURE` on a data-read error in create_grid() is now die(). Needs a rebuild (`install.py --rebuild` / `install_gmtsar.sh --rebuild`); not compiled in the sandbox (no gmt.h).
- Test: `test_snaphu_nearest_fill.py` (3: exit 1 with output = success, no output stops, stale output not mistaken for success).
- Products made with the warning are fine (the filling did run).

## Built 2026-11-23: `s1_stack_auto` — Sentinel-1 TOPS batch workflow in one command — stub-tested only

`s1_stack_auto DATA_DIR MASTER_DATE --max-days D --max-bperp B [--subswaths 1 2 3] [--set key=value ...]` drives the upstream csh TOPS chain exactly as the GMTSAR S1 batch docs describe (gmtsar.github.io: S1_Batch_Preprocessing / _Interferograms / _Merging), because the Python versions of organize_files_tops, create_frame_tops, preproc_batch_tops, intf_tops and create_merge_input in this fork are still scaffolds (the .csh versions are staged into bin by install.py). No ionospheric correction.

- Layout data/ (given) orbit/ reframed/ topo/ F1-3/{raw,topo} merge/. Zips are unzipped into DATA_DIR.
- Framing: pins.ll placed automatically in the middle of the swath, `--pin-margin` (0.05°) inside the along-track range every date covers, using the centre-line latitude range of each manifest.safe footprint (mean of the two lowest / highest corners, since the frame is a tilted parallelogram); descending north-first, ascending south-first. `organize_files_tops_linux.csh` modes 1 and 2 in reframed/ stitch/cut each date and download orbits (step.esa.int; RESORB fallback). `--pins FILE`, `--orbit-dir DIR` override.
- data.in per subswath built by the script (master first; orbit = .EOF whose validity covers the acquisition, POEORB preferred); `preproc_batch_tops.csh data.in dem.grd 2` only (mode 1 just makes the baseline plot for choosing a master, which is given).
- `select_pairs` (thresholds + 1e-3, inclusive) on F<first>/baseline_table.dat; intf.in copied to the other subswaths with the F number replaced. Disconnected network / unused dates: warnings. With merging, a pair starting on the master date is required (merge_batch uses the first line's reference as super-master).
- batch_tops.config written in full without comments (the csh scripts read keys with grep): S1 doc values filter_wavelength 200, dec_factor 2, range_dec 8, azimuth_dec 2, topo_phase 1, shift_topo 0, near_interp 1, defomax 0, switch_land 0, threshold_geocode .12, threshold_snaphu 0.2 (user) at the final stage; subswath stage 0/0 when merging. Added keys upstream's template lacks but the scripts read: mask_water = 0 (intf_tops/merge_unwrap_geocode_tops test `$mask_water == 1` — an empty value is a csh expression syntax error once unwrapping is on), correct_iono = 0, iono_skip_est = 1.
- intf: proc_stage 1 with the first pending pair (topo_ra/trans.dat), then proc_stage 2 one pair per intf_tops.csh call (per-pair progress, resume, failure detection), or `--jobs N` via intf_tops_parallel.csh. merge: intflist with the master pair first + pending pairs, create_merge_input.csh, merge_batch.csh; progress from its "Merging START" lines.
- Resume per stage by outputs (framing flag file, S1_<date>_ALL_F<n>.SLC, intf_all/<pair>/phasefilt.grd or unwrap_ll.grd, merge/<pair>/unwrap_ll.grd). Status/log like nisar_stack_auto (`s1_stack_auto.status`, `>>>` lines).
- Tests: `test_s1_stack_auto.py` (12): SAFE names, pins (order, common coverage, errors), orbit choice, merge modes; end-to-end with stub commands: 3 subswaths, data.in, configs, pair replication, merge list order, rerun runs nothing heavy, single subswath, --set, missing interferogram/preproc output stops, skipped date warning, invalid 1+3.
- Unverified on real data: everything, in particular automatic pins on real footprints, the step.esa.int orbit download (ESA moved orbit distribution to CDSE in 2023; STEP is reported to mirror it), and run time.

## Built 2026-11-20: `nisar_stack_auto` — whole NISAR batch workflow in one command — stub-tested only

`nisar_stack_auto RAW_DIR MASTER_GRANULE --max-days D --max-bperp B [--set key=value ...]` runs, from `<case>/raw/*.h5`: data.in (master first) → `pop_config NSR_A > config.NSR_A.txt` (first run: see auto defaults below) → DEM (union of granule footprints + 0.2° → `make_dem` in topo/; or `--dem FILE` / `--region W/E/S/N`) → `batch_processing` step 1 → `master_image` set from the first line of `raw/stem_data.in` → step 2 → `select_pairs` in raw/ with thresholds + 1e-3 (select_pairs keeps pairs strictly below them; the user's limits are inclusive) → connectivity check (stops before step 4 if the network is in several parts, since step 7 needs one; warns about dates in no pair or a master in no pair) → step 4 → step 7 → step 8.

- Each stage is skipped if its outputs exist, so a rerun resumes; and each is checked by its outputs afterwards, because `batch_processing`'s inner `run()` only warns on failure (exit code 0 even when a step failed). Log: `<case>/nisar_stack_auto.log`.
- `--region` / `--set` values starting with "-" (western longitudes) are glued to the option before argparse.
- Footprints: `identification/boundingPolygon`, else `RSLC/metadata/geolocationGrid/coordinateX/Y` (EPSG 4326). Both paths are from the NISAR product layout as I know it, not checked on a granule; on failure the run stops and asks for `--region`.
- Progress reporting (added the same day): `gmtsar_lib.progress(step, msg, i, n)` prints one line `>>> <time> | <step> | [i/n] <msg>`; called in every per-scene / per-pair loop of steps 1, 2, 4, 7 (stages 7.1-7.5, incl. sbas inversion row progress with time left) and 8 (per loop, local copy in `check_closure`), and at each `batch_processing` step start. `nisar_stack_auto` writes its own stage lines in the same format and keeps `<case>/nisar_stack_auto.status` rewritten with the current stage and the latest `>>>` line (STOPPED / FINISHED at the end). `grep '>>>' nisar_stack_auto.log | tail` gives the history.
- Auto defaults on a NEW config (user request): `threshold_snaphu = 0.1`, `near_interp = 1` (snaphu with nearest-neighbour filling of low-coherence holes), `intf_skip_existing = 1`, `iono_method = sbas`, `correct_iono = 0` (step 4's split-spectrum correction off, so it can't stack with step 7's); `--set` overrides them; pop_config's own defaults unchanged.
- Tests: `test_nisar_stack_auto.py` (7, stub commands on PATH that create the files each real step leaves): stage order and arguments, master_image, inclusive thresholds, config defaults, resume runs only steps 7/8, step without output stops, disconnected network stops (or warns with `--no-iono`), unused-date warnings, negative-longitude `--region`, `--stop-after`.

## Built 2026-11-18: SBAS-like full-resolution ionosphere screens (`iono_method = sbas`) — synthetic tests only

Variant of stages 3-4 of the Frequency-B workflow, settled with the user the same day after two revisions: **filter each pair's raw estimate, then invert the filtered estimates at full resolution; the screens are not filtered again.** Stages 1-2 (per-pair estimates) and stage 5 (correction = S(ref) − S(rep), subtract, geocode) unchanged, so closure is still preserved. Default stays `network`.

- `iono_correct_stack --method sbas` (or config `iono_method = sbas`): each `iono_est/<pair>/{I,sigma}.grd` goes through `filter_screen` (quadratic trend, outlier rejection, gap-aware Gaussian with `iono_sigma_km` in B cells, gap filling) with `posterior_sigma=True`: the filter's sigma then includes the uncertainty of falling back to the trend (robust residual spread × eps/den), so filled cells far from data get a sensible, not near-zero, sigma — needed because these sigmas weight the inversion. Filtered estimates and sigmas are stacked to disk (`iono_screens_sbas/I.npy`, `sig.npy`; 2·P·ny·nx·4 bytes). Pair datums from `solve_network` on a 1/`--datum-stride` (default 8) subsample, then fixed while the full grid is inverted pixel by pixel in row chunks over `--workers` processes (config `iono_workers`, default min(4, CPUs); rows per task shrink with workers so total memory is ~constant); Huber IRLS per pixel.
- Weights: 1/sigma², with the raw sigma the Cramér–Rao value from both bands' coherence (`dispersive_estimate`), propagated through the pair filter. No extra coherence factor (would double-count).
- Speed (`solve_network`, fixed-datum path): normal equations assembled from the two nonzeros per design row; LU solves; after each Huber update only pixels whose weights changed are re-solved; one batched inverse at the end for sigma. `--fast-sigma` skips it (sigma ≈ 1/sqrt(diag N), lower bound; only the exported sigma changes). Synthetic benchmark, 40 dates / 114 pairs, 4-core sandbox: old ~120-139 µs/pixel; new 85 µs (1 worker), 33 µs (4 workers), 17.5 µs (+ `--fast-sigma`); results identical to before (max diff 3e-8).
- Filter memory: `_conv2_sep` does 1-D FFTs in slabs (identical results); intermediates freed. Peak per filtered grid ~10 full-grid float64 arrays. Fixed in passing: the filter's exported sigma could be NaN far from data (FFT round-off made the squared-kernel weight sum slightly negative); now clipped at 0 — affects the network method's exported `_sigma.grd` only.
- Cache: rerun reuses the screens; any change of pairs, `iono_sigma_km`, `--datum-stride` or `--fast-sigma` redoes filter + inversion; `--recompute` forces it.
- Outputs: `iono_screens_sbas/<stem>_{screen,sigma}.grd` on the B-cell grid, `pair_qc.txt`; corrected pairs in `intf_iono_sbas/<pair>/`. `batch_processing` step 8 reads `intf_iono_sbas/` when `iono_method = sbas`.
- Tests: `test_iono_correct_stack_sbas.py` (11: full-resolution grid, accurate and gap-free screens, smoothness from pair filtering, slip/outlier suppressed, hole filled, screens = inversion of the stacked filtered pairs, step 5 unchanged + closure, QC, cache, 1 vs 2 workers identical); `test_iono_net_lib.py` +4 (fixed-datum path vs dense per-pixel reference incl. sigma, fast sigma, low-memory convolution, posterior sigma).
- Unverified: runtime/memory on a real stack; datum estimate from a subsample; whether per-pair filtering before inversion is better than the network method on real data.

## Built 2026-11-10: phase-closure check as a workflow step; batch_processing steps 7 and 8

- `utils/check_closure` (package copy of the standalone `Utilities/check_closure.py`): finds all closed loops (i,j,k) among the pair directories, computes phi_ij + phi_jk - phi_ik for a product, writes labelled PNGs per loop and `stats.csv` into `closure_<product>[_<which>]/`. Median removed by default, `los*` products reported in mm, products on different geocoded grids are put on a common grid by nearest-node sampling. `--which both|uncorrected|iono` compares `intf/` with `intf_iono/`.
- `batch_processing SAT master inputfile 7 [config]` runs `iono_workflow` (NSR_A only). Resumable: finished stages and pairs with existing corrected products are skipped.
- `batch_processing SAT master inputfile 8 [config]` runs `check_closure` once per entry of `closure_products`. It only reads existing products and never estimates or applies a correction.
- New config keys (added to the `pop_config` template; existing config files without them fall back to defaults): `iono_sigma_km` (5.0), `iono_block` (16), `closure_products` (unwrap.grd; comma-separated), `closure_which` (both), `closure_max_loops` (20), `closure_coh_min` (0), `closure_stride` (2). `iono_correct_stack` takes `--sigma-km`/`--block` from the config unless given on the command line.
- `intf_batch` config key `intf_skip_existing` (default 0 = unchanged: every pair in intf.in is rebuilt). With 1, a pair is skipped when `intf/<pair>/unwrap_ll.grd` exists (or `phasefilt_ll.grd` when `threshold_snaphu = 0`); it also implies `reuse_topo = 1`. Use: add a line to intf.in, rerun step 4, only the new pair is built; then rerun step 7/8 with the full intf.in. Test: `test_intf_batch_skip_existing.py`. To redo one pair, delete its final `_ll` file.
- `make_dem` no longer exits with "$GMTSAR not set" (real report 2026-11-11, new stack): it now uses `gmtsar_lib.resolve_sharedir()` like `filter`/`fitoffset` ($GMTSAR if set, else located from the script path) and fails clearly if `geoid_egm96_icgem.grd` is missing. Compile-checked only; not run (no gmt in sandbox).
- Real bug 2026-11-12 (step 4 on a new stack: `ValueError: invalid literal for int(): 'a'` at `reuse_topo`): the `intf_skip_existing` comment added to the `pop_config` template on 11-10 contained the word "reuse_topo", and `intf_batch._get_config` matches keys by substring on any line, so it returned the comment's third word. Fixed both: comment reworded, and `_get_config` in `intf_batch` skips comment lines. Tests added (comment ignored; no template line shadows any config key read by the utils). The other scripts with the same substring lookup (`align_batch`, `pre_proc_batch`, `pre_proc_nsr`, `baseline_table`, ...) are unchanged; the new template test guards them.
- Tests: `bin_py/tests/test_batch_processing_iono_steps.py` (command construction with a stubbed `run`). Not run through pytest in the last sandbox session (pytest unavailable there); run once on the Mac: `python3 -m pytest gmtsar/python/bin_py/tests/test_batch_processing_iono_steps.py`.
- Still unverified on real data: the whole ionosphere workflow, and `check_closure` on iono-corrected products.

## Built 2026-11-09: Frequency-B ionosphere workflow, end to end (stages 2-5) — synthetic tests only; NOT yet run on real data

One command from step-4 products (unwrapped A interferograms) to corrected, geocoded products:
`iono_workflow intf.in config [--from-step N] [--est-args "..."] [--correct-args "..."]`, which chains
`align_batch_nsr_B` -> `intf_batch_B` -> `intf_A_on_B_grid` -> `iono_pair_estimate` -> `iono_correct_stack`
(each resumable). Needs `SLC/offsets/` (from the new `align_batch_nsr`), A's step-4 `unwrap/phasefilt/phase/corr`
per pair, `topo/trans.dat`, and a CONNECTED pair network in `intf.in`.

- **Fixed (A-on-B grid):** B's pixel is 7.998 A pixels, not 8 (alignment log: `x_inc_B 8.002`); pairing A cells
  in exact twos drifted ~3 A cells (~40 m) across the swath. `iono_est_lib.box_columns` now does an exact
  fractional box average; `intf_A_on_B_grid` and the reference-unwrap path use the true ratio. **Existing
  `iono_A/<pair>/` products must be regenerated** (delete `iono_A/*/phase.grd corr.grd`, rerun step 3).
- `iono_pair_estimate` (stage 2): default `--unw-source auto` reuses A's own `intf/<pair>/unwrap.grd` as a
  reference (`phi_unw = Phi + wrap(phase - Phi)`; no second unwrap); `snaphu` path kept (slow: ~2 days/pair on
  plain multilooks) and a coarse-block unwrap (`--unw-block N`, experimental, accuracy untested).
- `utils/iono_net_lib.py` (stages 3-4): `block_reduce` (robust inverse-variance mean per block, sigma corrected
  for correlated cells), `solve_network` (per-pixel weighted LS, S_master = 0, one datum per pair, Huber IRLS
  against unwrapping slips, standardized-residual QC), `filter_screen` (weighted quadratic trend -> 5-sigma
  outlier rejection -> gap-aware normalized Gaussian with shrink-to-trend; one linear filter per date),
  `interp_to_grid` (coordinate-based bilinear).
- `utils/iono_correct_stack` (stage 5): per-date screens `iono_screens/<stem>_{screen,sigma,raw}.grd` (radar
  coordinates, A pixel units, coarse grid; relative to the master date); per pair `intf_iono/<pair>/` with
  `unwrap.grd = unwrap - corr`, `phasefilt.grd/phase.grd = wrap(. - corr)`, `ph_iono.grd = corr`, then the
  existing `geocode` (which already projects `ph_iono.grd` to `ph_iono_ll.grd`). Uncorrected products stay in
  `intf/<pair>/`. Closure of corrected pairs equals raw closure exactly (correction = F(S_ref) - F(S_rep)).
  `--screens-ll` (experimental) geocodes the per-date screens; `--sigma-km` (default 5, UNCALIBRATED),
  `--block` (16).
- Tests: `test_iono_net_lib.py` (10), `test_iono_est_lib.py` (18), `test_iono_correct_stack.py` (6; integration
  of the real driver with an in-memory grid stand-in: screens recovered to <0.15 rad rms, corrected = raw -
  correction, closure preserved through the output files, originals untouched, geocode called per pair).
- **Assumptions to verify on real data:** `N_eff` (approximate, from the filter width) and the correlated-cell
  correction decide every sigma; the default filter scale; per-pair datum removal; that A's unwrap and the
  B-grid multilook agree (`A unwrap reference ... disagree` line); screen gauge = master date; step-4 `unwrap.grd`
  masked cells give no estimate.

## Built 2026-11-04: Frequency-B ionosphere workflow, Stages 0–1 (parameter table + stack-wise B registration) — UNTESTED ON REAL DATA

Plan: `NISAR_freqB_ionosphere_strategy.md` (closure-preserving: raw per-pair dispersive estimates → per-date
screens by network inversion → one linear filter per date → correction `I_i^f − I_j^f`; screens exported per
date). Decision (user): reuse the C pipeline wherever possible, now and in future development — B is
registered with C `resamp` mode 5, B interferograms/filtering with C `intf`/`filter`, `snaphu.py`, `geocode`;
only the network inversion, per-date filtering and screen export are new Python.

- `utils/iono_b_lib.py`: `slc_params`, `check_ab_timing` (A/B PRF and first-line time must match, since the
  azimuth grid is reused), `b_range_grid` / `build_b_grids` (B offset grids from A's: `ΔR = (nA_r−nA_m) + rA·dA`,
  `rB = (ΔR − (nB_r−nB_m))/dB`; `resamp` mode 5 uses only grid data + increments, so B keeps A's rows and
  `x_inc_B = x_inc_A·dA/dB`), `ab_table`.
- `utils/ab_params raw/stem_data.in` — Stage 0 table (fA, fB, pixel sizes, PRF, near range, dims, timing OK?).
- `utils/align_batch_nsr_B raw/stem_data.in` — resamples every `raw/NSR_<date>B` to the B master into `SLC_B/`
  (needs `SLC/offsets/<A stem>_{r,a}.grd`).
- `utils/align_batch_nsr` now keeps each date's `r.grd`/`a.grd` in `SLC/offsets/` (previously deleted).
  **Existing stacks must rerun align_batch_nsr** to get them.
- Tests: `bin_py/tests/test_iono_b_lib.py` (5 run, 1 skipped without netCDF4: the grid round-trip).
- `utils/check_B_registration NSR_<master>A NSR_<repeat>A` — one B-band interferogram (C `dem2topo_ra`, `intf`,
  `filter`) with B vs A coherence. Weak test on its own (temporal decorrelation; low coherence is ambiguous).
- **VERIFIED 2026-11-05 on the real stack (24 repeats, master 20260915):** `ab_params`: fA 1.2390, fB 1.2935 GHz,
  dA 3.123 m, dB 24.983 m (ratio 8.0025), A/B PRF and first-line time identical on all 25 dates, near range
  identical for A and B; three dates start 1 B pixel earlier (20260518, 20260623, 20260717). B offsets
  −3.4 … +2.7 B px. Registration check = B-B amplitude `xcorr_py -noshift -xsearch 32 -ysearch 32 -nx 20
  -ny 20` (master vs repeat, in SLC_B): range mean residual +0.01 / +0.05 / −0.08 / −0.04 px for 20260903 /
  20260412 / 20260211 / 20260518 (offsets spanning the full range, one early-start date); azimuth MEDIAN 0.000
  on all four, identical to the A-band result on the same pairs (azimuth means ±0.3 were outlier-driven).
- **Stage 2 step 1 (2026-11-05):** `utils/intf_batch_B intf.in config` forms B pair interferograms
  (C `dem2topo_ra`/`intf`/`filter`, explicit decimation matched to A's `phasefilt.grd` steps) into
  `iono_B/<pair>/`; `utils/intf_A_on_B_grid` re-multilooks A's full-res complex interferogram
  (`intf/<pair>/real.grd,imag.grd`) onto B's grid into `iono_A/<pair>/` (needed because A's cells are 12.5 m vs
  B's 25 m in range; B cannot go finer). Real run on 3 pairs: all rc=0, ~4 min/pair, B grid 6656x6650
  (25 m x 8 lines); mean coherence B vs A: 0.376/0.365, 0.394/0.360, 0.275/0.253 (B >= A: registration and
  B topo fine). `filter` accepted the float azimuth step (`conv 2.0 1.0`). Use `phase.grd`/`realfilt`+`imagfilt`
  for estimation, NEVER `phasefilt.grd` (Goldstein). `gmt grdinfo -L2` has no median (use `-L1`).
- `utils/iono_est_lib.py`: raw dispersive estimate `I = -wrap(phi_B - r*phi_A_unw) * r/(r^2-1)`, r = fB/fA.
  Only A needs unwrapping (psi is ~9 % of I); a 2*pi slip in A shifts I by 2*pi*r/(r+1) ~= 3.2 rad.
  CRLB variance from coherence and N_eff (`n_eff_gaussian` is an approximation). Tests:
  `bin_py/tests/test_iono_est_lib.py` (7, synthetic).
- **Pitfall:** run xcorr on resampled PRMs with `-noshift`: the resampled PRM keeps the old `rshift/ashift`
  (e.g. ashift=182), which xcorr_py uses as the search seed and adds to its output.

## Changed 2026-10-20: NISAR resampling now uses upstream's C `resamp` (Doppler-aware azimuth sinc)

Upstream gmtsar/gmtsar (merged 2026-10) added `bisinc_nisar` / `sinc_one_nisar`
to `resamp.c`: for intrp=5 (grid shifts) the azimuth sinc weights carry a
Doppler phase ramp, fixed 950 Hz wrapped to the PRF (NISAR RSLC is zero-Doppler
geometry but the complex azimuth interpolation benefits from it). `resamp_py`
(our port) has only the plain 4x4 bisinc, so the merge alone would not have
reached the Python pipeline. Per the user ("I trust the resampling done by the
upstream repo"), `align_batch_nsr` and `p2p_stages` (NSR only) now run the C
`resamp` (identical CLI: `resamp M.PRM A.PRM out.PRM out.SLC 5 r.grd a.grd`)
via `geom_align_lib.nsr_resamp_command`. `GMTSAR_NSR_RESAMP=py` restores
`resamp_py`. A loud WARNING is printed if the installed `resamp` binary lacks
`bisinc_nisar` (C code not rebuilt after the merge -> old kernel silently).
Not changed: `resamp_py` itself, non-NISAR SATs. The 950 Hz constant is
upstream's, not verified here. NOT verified on real data: C resamp speed and
output vs resamp_py; compare coherence of an interferogram from each.

## Fixed 2026-10-19: `intf_batch` never unwrapped -- it called the snaphu C binary instead of `snaphu.py`

Real run (geocoded NISAR stack, `threshold_snaphu` > 0): log showed
`snaphu v2.0.7 / line length must be positive integer / WARN: command exited
1: snaphu 0.3 0 0 0/53316/0/54720` for every pair, and no unwrapped output.
Root cause: `intf_batch` ran `snaphu <thr> <defomax> <interp> <region>`; on PATH
`snaphu` is the real C binary (bin/), not the Python wrapper, which is installed
as `snaphu.py`. The binary read "0.3" as the input file and "0" as the line
length. `run()` only WARNs on rc!=0, so each pair carried on and geocoded with
no unwrapped phase. Fix: call `snaphu.py` (as `p2p_stages.py` does). Test:
`test_intf_batch_iono` now asserts `snaphu.py` is used and bare `snaphu` never is.
Same latent bug NOT fixed (out of scope, untested path):
`utils/p2p_ALOS2_SCAN_Frame:216` (`run(f"snaphu {threshold} {defomax} {region}")`,
also missing the interp argument).

## Built 2026-10-05 (2): NISAR alignment DEFAULT is now DEM geometry + xcorr correction

**What changed.** For NSR_A/NSR_B, `fitoffset_ra 10 10 freq_xcorr.dat 20`
(10-term cubic fitted to xcorr points only) is replaced by
`geom_align_lib.fit_alignment_grids` (CLI form: `fitoffset_ra_geo`):

1. `xcorr_py` runs exactly as before (measured offsets).
2. Geometric offsets from the DEM (decimated ~250k pts) projected into
   master and RAW repeat (`<aligned>.PRM0`, rshift=ashift=0) via
   `SAT_llt2rat_py`; cubic fit in master pixels (the `align_tops` recipe).
3. A robust constant+plane (3 terms/axis) correction is fitted to
   measured - geometric at SNR>20 points; points >0.5 px from geometry are
   excluded.
4. Geometry + correction is evaluated on a 256-px lattice over the whole
   amp grid region and passed through the SAME `gmt surface -rp -I64/64
   -T.3` + FLIPUD tail as `fitoffset_ra` -> r.grd/a.grd -> `resamp_py ... 5`
   unchanged.

**Why** (real pairs, NSR_20260331A/0412A/0424A vs master): geometry varies
~7 px across the scene (much less than the ±128 px search) and the diagnostic
supported using it as the base model (see the diagnostic entry below for
the measured agreement); the geometric model also covers low-correlation regions where the cubic fit
extrapolated. One resample, no two-pass needed.

**Decisions (user):** missing DEM -> FATAL with clear error (no silent
fallback); applies to both `align_batch_nsr` (DEM `topo/dem.grd`; checked
before any work) and the single-pair path (`p2p_stages._xcorr_and_fitoffset`,
DEM `../topo/dem.grd`). Escape hatch: `align_method = xcorr` in the stack
config (`batch_processing` now passes the config to `align_batch_nsr`), or
`align_method = "xcorr"` in p2p `config.py`, or env
`GMTSAR_NSR_ALIGN_METHOD=xcorr`.

**Fail-loud guards:** < 50 DEM points inside both images; > 4 of 64 blocks
with < 3 DEM points; > 50% of xcorr points off geometry by > 0.5 px;
fitted correction > 2 px anywhere. Each stops with a message pointing to
`diag_geom_vs_xcorr` / `align_method = xcorr`.

**Bug found on first real stack run (2026-10-12, NSR_20260611A):** the
"outlier" test measured residuals against ZERO, so a scene with a tight,
uniform +0.58 px range bias (robust-sigma 0.033 px, diagnostic report) had
799 of 812 points rejected and the batch stopped. Fixed: outliers are now
measured about each axis's MEDIAN residual (the bias itself is still
bounded by the 2 px max-correction guard). Regression test
`test_uniform_bias_above_outlier_limit_is_not_outlier`. Observed bias varies
by date (~-0.12 px for 0412A, ~+0.6 px for 0611A), consistent with a
per-acquisition timing offset that the constant term absorbs.

**Verified:** 33 synthetic/mocked unit tests (`test_geom_align_lib.py`,
`test_diag_geom_vs_xcorr.py`): polynomial recovery, correction fit, outlier
rejection, lattice = geometry + correction, command sequence, DEM-missing
fatal, method precedence. **NOT verified (no gmt/SAT_llt2rat_py/data in the
sandbox):** end-to-end run, and the r.grd/a.grd orientation after
`gmt surface` + FLIPUD for the new lattice (identical commands to
`fitoffset_ra`, but untested on real data). **Validate** on a real pair:
compare coherence/fringes of an interferogram from the new vs
`align_method = xcorr` alignment before relying on it for a stack.

Notes: `diag_geom_vs_xcorr` still carries its own copies of the polynomial
helpers (not refactored onto `geom_align_lib`, to leave the validated
diagnostic untouched). Pair 2 diagnostic (NSR_20260424A) agreed with
Pair 1 (see entry below for Pair 1 numbers). The `align_batch_nsr`
"10th-order" docstring was corrected to "10-term (full cubic)".

## Built 2026-10-05: `diag_geom_vs_xcorr` -- diagnostic for a combined geometric + cross-correlation NISAR alignment

Motivation (user request): evaluate combining the Sentinel-1 style
DEM/orbit geometric alignment (`align_tops`) with the amplitude
cross-correlation refinement `align_batch_nsr` uses today. Plan: (1) run
this diagnostic on one pair; (2) only if the residuals justify it, build
the combined method as an opt-in `align_method` config option defaulting
to the current behavior.

`utils/diag_geom_vs_xcorr MASTER REPEAT` changes nothing in the pipeline.
It stages copies in a scratch dir, runs the same `SAT_baseline_py` +
`xcorr_py -xsearch 128 -ysearch 128 -nx 40 -ny 40` commands as
`_align_one` (or reuses `--xcorr-dat`), projects a decimated DEM into the
master and into the repeat's RAW PRM (rshift = ashift = 0) with
`SAT_llt2rat_py`, fits a polynomial to (repeat - master) pixel offsets,
and reports measured - geometric residuals at the SNR > 20 xcorr
locations: statistics, a plane fit, a 4x4 block-median map, and a noise
floor (scatter of the measured offsets about their own robust cubic fit).
Per-point table: `<work>/diag_residuals.txt`.

Sign convention checked in the source on both sides: `xcorr_py`'s output
offset (`xoff_out = xoff/ri - xfrac/ri + x_offset`) and `align_tops`'
`dr = aligned - master` both mean "position in repeat minus position in
master" in master pixel coordinates.

Correction to a docstring in `align_batch_nsr`: it calls the warp a
"10th-order" polynomial. `fitoffset_ra 10 10` passes 10 `gmt trend2d`
model TERMS, i.e. a full cubic (3rd-order) surface. (Not edited yet.)

FIRST REAL RESULT (2026-10-05, pair NSR_20260331A / NSR_20260412A, A135
case, 827 of 1600 xcorr points with SNR > 20): geometry predicts the
measured offsets very well. Sign convention confirmed (a flipped sign
would leave residuals near +/-2x the ~19 px range offset, not ~0.1 px).
Geometric offsets: range -22..-15 px, azimuth ~ -1740.2 lines (almost
constant: the two frames start ~1.1 s apart); the SAT_baseline seed
actually used was (-18, -1740). Residual = measured - geometric:
range median -0.116 px, robust sigma 0.035 (noise floor 0.034);
azimuth median -0.031 px, robust sigma 0.057 (floor 0.041). So (a) a
roughly constant -0.12 px range bias remains (~0.36 m slant range;
consistent with a date-to-date path delay or a small near-range/timing
bias -- one pair can't separate them), (b) azimuth shows a small
gradient (+0.17 px across the full range width), (c) scatter about those
low-order terms is at the xcorr noise floor, and (d) a minority of
SNR>20 points are gross outliers (max |residual| 62-76 px vs robust sigma
~0.04; mean and median disagree). The 4x4 block map has NO high-SNR
points in the far-range quarter (likely ocean/low coherence) -- exactly
where today's cubic fit has to extrapolate. Conclusion so far: the
combined method looks worthwhile mainly for (1) constraining the
unmeasured far-range area with geometry, (2) rejecting outliers against
the geometric prediction, and (3) fitting only 1-3 correction terms
instead of 10. It does NOT make cross-correlation unnecessary: the
-0.12 px range bias is real and only the data show it.

Bug fixed in the diagnostic after that run: it reported the seed as
(0, 0) because `read_prm_value` returned the FIRST `rshift`/`ashift`
line; SAT_baseline_py appends its values below the raw PRM's own zero
lines and the pipeline's `grep_value` takes the LAST. Now last-wins. Also
added an outlier count and outlier-excluded statistics to the report.

Verification: 15 logic tests in `test_diag_geom_vs_xcorr.py` (polynomial
fit/robust clipping, sign + bounds handling, DEM decimation, injected
constant bias and range-gradient recovered, SNR cutoff, no-points case,
`freq_xcorr.dat` parsing, and `main()` end to end with the projection
tool and DEM reader mocked). NOT verified: the real `SAT_llt2rat_py`
call (the sandbox has no numba/GMT/data) -- the interface used (ASCII
`lon lat h` on stdin, 5 ASCII columns out, args `PRM precise`) was read
from its source and matches how `dem2topo_ra` already calls it.

## Fixed 2026-09-29 (4): `landmask` crashed with a bare internal `RuntimeError` when `landmask_ra.grd` covers less than `region_cut`

After the stale-file self-heal fix above correctly detected and rebuilt
the wrong-shaped `landmask_ra.grd`, `landmask` itself then crashed on
the very next run, in a genuinely new spot:

```
RuntimeError: internal: BCR query index left the padded grid -- output
region outside input by more than the PAD of 2 cells. gmt_grdsample.c's
wesn_o adjustment should prevent this; check new_region vs input extent.
```

Root cause: `proj_ll2ra.csh` (called inside `utils/landmask`) projects
the lon/lat landmask into radar coordinates via `trans.dat`, and its
output can legitimately cover LESS than the full nominal `region_cut`
-- some edge/corner radar pixels simply don't geocode within the DEM's
lon/lat extent. This is expected, upstream behavior: `landmask.csh`
(and this port) explicitly handle the shortfall a few lines later
("if the landmask region is smaller than the region_cut pad with NaN",
via `gmt xyz2grd ... -R<region_cut>`), and the ORIGINAL csh's own
`gmt grdsample landmask_ra.grd -Gtmp.grd -R$1 -I4/8 -nl+t0.1` call --
requesting the FULL region_cut even though the input may fall short --
is exactly this same routine, expected shortfall-handling design, not
a mistake.

The gap is in this fork's in-process `gmt_grdsample_py.py` port: real
`gmt grdsample` tolerates an output region that overshoots the input's
actual coverage (edge-extends within its own padding), but the
in-process port has a hard `PAD=2`-cell limit and raises a bare
`RuntimeError` the moment a real scene's shortfall exceeds that --
which real NISAR_CSAF data does. Rather than guess at replicating
gmt's own internal edge-extension semantics inside the shared numba
port (used by many other call sites across the codebase, so a wrong
guess there risks silently changing behavior elsewhere), fixed at the
call site instead: `utils/landmask` now catches that specific
`RuntimeError` and falls back to the real `gmt grdsample` subprocess
for this one call -- the same code path `GMTSAR_GRDSAMPLE_PY=0` already
exercises and that's known to match the original csh, just triggered
automatically instead of requiring the user to notice and set an env
var by hand.

Verified with three new tests in
`test_landmask_grdsample_fallback.py` (new file): the happy path skips
the subprocess fallback, the actual PAD-overshoot RuntimeError trips
the fallback with the correct `-R<region_cut>` command, and the
pre-existing `GMTSAR_GRDSAMPLE_PY=0` path is unchanged. All 3 pass.

## Fixed 2026-09-29 (3): `grdmath2 MUL: shape mismatch` on `landmask_ra_patch.grd` kept recurring after the "-999" sentinel fix

After the `region_cut = "-999"` sentinel fix (see below), the user hit
the exact same `grdmath2 MUL: shape mismatch phase_patch.grd(13680,
13329) vs landmask_ra_patch.grd(23728, 15192)` error again, on a later
run. The dimensions were IDENTICAL to the original crash's leftover
file -- the giveaway.

Root cause: the "-999" fix only stops a NEW `landmask_ra.grd` from
being built wrong. It does nothing to invalidate one that's already
sitting on disk from an earlier crashed run. `landmask` crashes AFTER
`proj_ll2ra.csh` writes a real (but full-resolution, never-downsampled)
`landmask_ra.grd`, and BEFORE the resample step that would shrink it to
match the decimated phase grid. Both `intf_batch` landmask-existence
checks (`if not check_file_report("landmask_ra.grd")`) and
`snaphu.py`'s own check only ever tested bare existence with
`os.path.isfile` -- once that wrong-shaped file existed, it was trusted
forever, on every subsequent run, with no way to self-heal short of a
human manually deleting it.

Fixed by adding `_landmask_ra_valid_for_region()` to `intf_batch`:
before trusting an existing `landmask_ra.grd`, it reads the file's own
`-R` region via `gmt grdinfo -C` and compares it against the freshly-
computed `region_cut` (which `landmask` itself applies verbatim via
`-R{region_cut}` in both its internal `xyz2grd` and `grdsample` steps,
so a correctly-built file's region must match exactly, within a
couple-pixel tolerance for node-registration snapping). A mismatch (or
an unparseable/short `grdinfo -C` response) is treated as invalid, same
as missing, so `landmask` reruns and overwrites the stale file
automatically -- no manual `rm` needed, and this also self-heals from
any *future* landmask crash, not just this one. Wired into both
landmask-existence-check call sites in `intf_batch` (the iono `intf_h`
side and the main snaphu path).

Verified with two new tests in `test_intf_batch_iono.py`:
`test_landmask_ra_valid_for_region_true_positive_and_negative` (direct
unit test of the validator against matching/mismatched/unparseable
`grdinfo -C` output) and `test_stale_wrong_shaped_landmask_ra_is_rebuilt`
(a pre-existing `landmask_ra.grd` on disk is NOT silently trusted --
`landmask` still reruns). All 16 tests in the file pass.

## Fixed 2026-09-29 (2): `reuse_topo=1` still remade `trans.dat` on every run

After the two fixes below, the user reported that `reuse_topo=1` was
still remaking `trans.dat` every time -- it correctly logged "skipping
'cleanup topo'" but `dem2topo_ra`'s own mtime-based reuse check then
decided the existing `trans.dat` wasn't valid anymore anyway.

Root cause: that reuse check (added 2026-09-23) compares `trans.dat`'s
mtime against `topo/master.PRM`'s mtime (among others) -- but
`_topo_stage` creates `topo/master.PRM` via a plain `cp ../SLC/<master>.
PRM master.PRM` on **every single `intf_batch` run, unconditionally**,
before `dem2topo_ra` is even invoked. A plain `cp` always stamps the
destination with the current time, regardless of whether the source
file's content changed at all -- so `topo/master.PRM` looked "just
modified" on every run, no matter how old `../SLC/<master>.PRM` (the
real source) actually was. That made the reuse check's own mtime
comparison meaningless: `trans.dat` could never be newer than a file
that gets rewritten with a fresh timestamp every run, so it always
"correctly" concluded the cache was stale and recomputed -- the exact
opposite of a bug in the comparison logic itself; the comparison was
being fed a bad input.

Fixed by changing that one `cp` to `cp -p` (preserve source mtime/mode)
in `_topo_stage`. Verified the underlying shell assumption directly
(`touch -t <old> src; cp -p src dst; stat dst` -> dst's mtime matches
src's, not "now") and added
`test_topo_stage_copies_master_prm_with_preserved_mtime` to
`test_intf_batch_iono.py` asserting the exact command string. All 14
tests in that file pass. With this fix, `topo/master.PRM`'s mtime only
advances when `../SLC/<master>.PRM` itself is actually rewritten (e.g.
during alignment/re-alignment) -- which is what the reuse check needs
to make a meaningful decision at all.

## OPEN QUESTION 2026-09-29: split_spectrum-based ionospheric correction cannot work on NISAR data as ingested today

Running `correct_iono=1` end-to-end on real NISAR_CSAF data surfaced a
real, upstream design gap (not a bug introduced by this fork's port):

`split_spectrum.c` computes the high/low sub-band frequencies as
`fh = cf + bc`, `fl = cf - bc`, where `bc = |pulsedur * chirp_slope| / 3`
(with a hardcoded-bandwidth special case for `SC_identity == 10`). For
NISAR PRMs, `make_slc_nsr_py.py`'s `pop_prm_hdf5()` hardcodes
`prm.pulsedur = 0.0` and `prm.chirp_slope = 0.0` unconditionally --
faithfully replicating the *original upstream C* `make_slc_nsr.c`, which
reads `nominalAcquisitionPRF`/`processedRangeBandwidth` from the HDF5
into scratch variables and then immediately discards them, with an
inline C comment: "this is wrong but not needed for SLC." That audited
byte-for-byte match was verified correct for the SLC-ingestion use case
this fork's port was built and tested against -- but it means `bc == 0`
for every NISAR pair, so `fh == fl == fc` always, and
`estimate_ionospheric_phase`'s `limit = fh*fl / (fh**2 - fl**2) * pi`
always divides by zero.

Two fail-loud guards were added today so this surfaces clearly instead
of cascading into a chain of increasingly confusing downstream errors
(see the "Fixed 2026-09-29" entry below): `estimate_ionospheric_phase`
now exits with a clear message instead of raising `ZeroDivisionError`,
and `intf_batch`'s `_iono_one_pair` now checks that
`ph_iono_orig.grd` actually exists before touching `phasefilt.grd`, so a
failed iono estimate no longer destroys the perfectly good
non-corrected filtered phase.

But the underlying gap is still open: **`correct_iono=1` cannot produce
a real ionospheric correction on NISAR data until something supplies a
real, nonzero range bandwidth to `split_spectrum`.** The real value
(`processedRangeBandwidth`) IS present in the NISAR HDF5 product and is
read (then discarded) by `pop_prm_hdf5()` today. Two plausible paths,
neither implemented:
1. Add a `SC_identity == 14` branch in `split_spectrum.c` analogous to
   the existing `SC_identity == 10` hardcoded-bandwidth special case --
   but that needs a real bandwidth value baked in or threaded through
   somehow, since `split_spectrum` never reads the HDF5 itself, only the
   PRM.
2. Actually populate `prm.pulsedur`/`prm.chirp_slope` (or add a new PRM
   field carrying the real bandwidth directly) in
   `make_slc_nsr_py.py`/`make_slc_nsr.c` from `processedRangeBandwidth`,
   deviating from the currently-audited "discard it" behavior for this
   one field -- SLC production itself doesn't need it (confirmed by the
   existing audit), so this would be additive, not a regression risk to
   basic processing.
Not touched pending the user's decision on which path (and whether to
patch the upstream `.c` file or the Python port, or both) -- this is a
real feature gap requiring a design choice, not a one-line fix.

## Fixed 2026-09-29: two more real bugs on real NISAR_CSAF data --
`region_cut`'s own "-999" sentinel leaking into `landmask`/`snaphu`, and
a failed ionospheric estimate silently destroying `phasefilt.grd`

Running a full `correct_iono=1` pair end-to-end (with `mask_water`/
`switch_land` enabled) surfaced two more real, distinct bugs:

**Bug 1: `landmask -999` crashed with a bare `IndexError`.** The
codebase already has an established convention (see the September
NSR pre-proc entries below) that `region_cut`'s "full scene" sentinel is
the literal string `"-999"`, not just `""` -- `pre_proc_nsr`/
`pop_config.csh` and friends all check `region_cut in (None, "", "-999")`.
But `intf_batch`'s `_intf_one_pair` only recomputed the real
`gmt grdinfo phase.grd -I-`-derived region when `region_cut` was falsy
(`if not region_cut:`), so a config with `region_cut = -999` sailed
straight through, unrecomputed, into `landmask {region_cut}` and
`snaphu {threshold_snaphu} {defomax} {interp_flag} {region_cut}`.
`utils/landmask`'s `sys.argv[1].split("/")` on the literal string
`"-999"` produces a single-element list, and the very next line indexes
`_r[1]`/`_r[2]`/`_r[3]` -- a bare `IndexError`. Worse: because most of
`landmask` (the `grdlandmask` + `proj_ll2ra.csh` calls) ran fine before
that crash, it left behind a full-resolution, never-decimated
`landmask_ra.grd` in `topo/`, which then caused a *second*, more
confusing failure downstream: `grdmath2 MUL: shape mismatch
phase_patch.grd(13680, 13329) vs landmask_ra_patch.grd(23728, 15192)` in
`snaphu.py`, since the real (skipped) resample step would have brought
`landmask_ra.grd` down to match the decimated phase grid's `-I4/8`
resolution. Fixed by matching the existing `"-999"`-sentinel convention:
`_intf_one_pair` now recomputes the real region whenever `region_cut` is
falsy OR the literal string `"-999"`.

**Bug 2: a failed `estimate_ionospheric_phase` call silently deleted the
only good `phasefilt.grd`.** `gmtsar_lib.run()` never raises on a
nonzero exit code (see its own docstring) -- so when
`estimate_ionospheric_phase` failed (root-caused above: the NISAR
zero-bandwidth `ZeroDivisionError`), `_iono_one_pair` still
unconditionally ran `mv phasefilt.grd phasefilt_non_corrected.grd`
followed by a `grdsample`/`grdmath` chain reading a `ph_iono_orig.grd`
that was never created -- destroying the one good, non-corrected
filtered phase and leaving `phasefilt.grd` missing entirely. That's what
caused the *third* failure several minutes later, deep in `geocode`: a
`netCDF4`/`xarray` `FileNotFoundError` on `phasefilt.grd` "was not
found," which by that point looked completely unrelated to the original
iono failure. Fixed by checking `check_file_report` on the real
`ph_iono_orig.grd` output before doing any of the mv/grdsample/grdmath;
if it's missing, `phasefilt.grd` is now left alone as the non-corrected
filtered phase instead of being destroyed.

Verified via `bin_py/tests/test_intf_batch_iono.py`'s new
`test_region_cut_999_sentinel_recomputed_not_passed_through` (asserts no
`run()` call ends in a literal `-999`, and that `landmask`/`snaphu` both
receive the grdinfo-derived region instead) and by updating
`test_correct_iono_1_skip_est_0_runs_full_correction`'s mock to create
`ph_iono_orig.grd` on a successful `estimate_ionospheric_phase` call
(matching that script's own documented output contract) so the full
correction path is still exercised. All 13 tests in that file pass.

## Built 2026-09-28: `install.py` now auto-provisions `csh` for `--system conda` -- no more manual tcsh symlink

The user asked whether the recurring "install tcsh via conda + symlink
it as csh" manual workaround (needed every time a fresh host hit the
missing-`csh` problem -- most recently the `proj_ll2ra.csh` /
`landmask` cascade above) could be folded into `install.py` itself so it
never has to be done by hand again.

This needed two separate halves, not one:

**Half 1 -- provision `csh` itself.** `csh` has no ABI/linkage
implications for the rest of the build (nothing links against it --
it's an interpreter, invoked, not compiled against), exactly the same
reasoning that already justified bootstrapping `flex` via conda-forge
even in plain `--system conda` mode (see `do_conda_setup`'s docstring).
So `tcsh` (there is no plain `csh` package on conda-forge) is now in
`CONDA_FORGE_BOOTSTRAP_PACKAGES` unconditionally, and
`_ensure_csh_symlink()` (extracted from `_check_conda_full_isolation_tools`,
which already did this for `--system conda-linux-full` -- now shared by
both modes from a single call site in `do_conda_setup`) creates a
`csh -> tcsh` symlink inside the conda env's `bin/`.

**Half 2 -- the part that's easy to miss.** Half 1 alone does NOT fix the
actual crash in the log above. `proj_ll2ra.csh` (and ~90 other
`gmtsar/csh/*.csh` scripts) hardcode `#!/bin/csh` as their shebang -- an
absolute path the kernel `execve()`s directly when the script is run
directly (`./proj_ll2ra.csh`), never consulting `PATH` at all. A `csh`
symlink living only inside the conda env's `bin/` is invisible to that
lookup. No amount of conda-provisioning or `PATH` manipulation can make
a hardcoded absolute-path shebang resolve anywhere else -- the only way
around it without editing every script's shebang is making `/bin/csh`
literally exist, which needs root on most hosts and would defeat
`--system conda`'s entire no-sudo premise.

Fixed with a new `_patch_csh_shebangs()`, called from `do_build()`:
rewrites every `gmtsar/csh/*.csh` and `gmtsar/python/csh_shims/*.csh`
script's `#!/bin/csh` (preserving any trailing flags, e.g. `-f`) to
`#!/usr/bin/env -S csh` -- PATH-resolvable, so it finds the Half 1
symlink once the conda env's `bin/` is on `PATH` (already required for
`gmt` itself to resolve, per the existing `conda activate <env>`
instruction printed at the end of a run -- zero extra steps for the
user). Uses `env -S` (GNU coreutils >= 8.30) rather than plain
`env csh -f`, because the kernel's shebang parsing hands the interpreter
everything after the path as ONE opaque argument string with no further
word-splitting -- `#!/usr/bin/env csh -f` would make `env` look for an
executable literally named `"csh -f"`. `-S` is `env`'s own documented
mechanism for exactly this multi-argument-shebang case.

This is a small, purely mechanical, identically-applied transformation
across ~90 files -- the same category of build-time in-place fix as the
existing `_defuse_fake_lex_sources()` (renames stray `.l` files), not
`C_FIXES`' static full-content overlay (reserved for genuinely
hand-crafted patches to a couple of specific files -- copying ~90 files'
entire content into `gmtsar/python/c_fixes/` just to change one line
each would be an unmaintainable amount of drift from upstream).
Idempotent: confirmed a second run is a no-op.

`csh` also came out of `REQUIRED_SYSTEM_BUILD_TOOLS` (the hard-fail
check `--system conda` runs up front) -- it would otherwise now be a
false negative, rejecting a host that builds fine once
`do_conda_setup`/`do_build` actually run.

**Verification**: confirmed `env -S echo -n` actually re-splits and
execs as intended on a real shell (GNU coreutils 8.32) before relying on
it. Added 4 tests to `bin_py/tests/test_install_config.py`:
`test_tcsh_bootstrapped_via_conda_not_required_system_tool` (tcsh in
bootstrap packages, csh out of the hard-fail list),
`test_ensure_csh_symlink_called_from_do_conda_setup`,
`test_patch_csh_shebangs_called_from_do_build`, and
`test_patch_csh_shebangs_rewrites_real_repo_scripts` (end-to-end against
scratch files shaped like the real scripts -- hardcoded shebang with/
without flags, an already-patched one left alone, a non-csh script left
alone, content after the shebang line untouched, idempotent on a second
run). All pass, alongside the full pre-existing `test_install_config.py`
static suite (12 parameterless tests unaffected).

## Fixed 2026-09-28: two more real bugs surfaced running a full `correct_iono=1` pair after the `cos_window()` fix

With `split_spectrum` fixed and rebuilt, the user ran a real single-pair
`correct_iono=1` case (`iono_skip_est=0`, `range_dec=azimuth_dec=4`) and
hit two more real, previously-unexercised bugs.

**(1) `gmt_xyz2grd_py.py`'s `_parse_inc` rejected GMT's own collapsed
`-I<inc>` shorthand.** `gmt grdinfo -I` emits `-I<xinc>/<yinc>` normally,
but collapses to the single-value shorthand `-I<inc>` (no slash)
whenever `x_inc == y_inc`. The iono filter step's `range_dec`/
`azimuth_dec` were both set to 4, so `phase_patch.grd`'s x_inc and y_inc
came out equal, triggering exactly this shorthand -- which the original
regex (`^-I([-+0-9.eE]+)/([-+0-9.eE]+)$`, slash required) rejected
outright, raising `ValueError` inside `snaphu.py`'s `xyz2grd_file` call
and killing that side's `snaphu_interp`. The main (non-iono) path had
never hit this because its own dec/az_lks are normally unequal. Fixed by
making the second `/<yinc>` group optional, defaulting `y_inc = x_inc`
when absent. New test `test_parse_inc_collapsed_shorthand` in
`bin_py/tests/test_gmt_xyz2grd_py.py`; all 5 tests in `TestParsing` pass.

**(2) `_iono_one_pair` never copied a `params1` file into `intf_h`, so
`estimate_ionospheric_phase` crashed with a bare `FileNotFoundError`.**
`estimate_ionospheric_phase` reads `center_freq`/`high_freq`/`low_freq`
from `{intf_h}/params1` (its own source, and matching the csh reference
`p2p_processing_nsr.csh`, which does `cp ../../SLC/params* .` into
`intf_h`/`intf_l` right after linking the PRM/LED, before ever calling
`intf`). This fork's `_iono_split_scene` writes that same
`split_spectrum` output as `SLC/params_<stem>` (keyed by scene, shared
across every pair referencing it) instead of the csh's per-pair
`params1`/`params2` -- but nothing ever copied it into `intf_h`.
`estimate_ionospheric_phase` only ever reads `params1` (never reads
`params2` from `intf_l` or anything from `intf_o`), so the fix only needs
to copy the ref scene's `SLC/params_<ref>` into `intf_h/params1`, and only
when `iono_skip_est == 0` (the only mode that calls
`estimate_ionospheric_phase` at all). New tests
`test_correct_iono_1_skip_est_0_copies_params1_into_intf_h` and
`test_correct_iono_1_default_skip_est_never_copies_params1` in
`bin_py/tests/test_intf_batch_iono.py`; all 12 tests in that file pass.

**Not a code bug -- environment**: the same run also hit
`/bin/sh: .../proj_ll2ra.csh: /bin/csh: bad interpreter: No such file or
directory`, cascading into `landmask`'s `IndexError` and downstream
`snaphu`/`corr_patch.grd` failures. This is the same missing-`csh`
environment issue documented earlier (see the runbook / the
`install.py` conda-env entries above) -- `csh` isn't present on this
particular host/session. Fix is environmental, not a code change:
`conda install -n <env> -c conda-forge tcsh -y` then
`ln -sf "$(command -v tcsh)" "$(dirname "$(command -v tcsh)")/csh"`.

## Fixed 2026-09-24 (4): real heap-buffer-underflow in `split_spectrum.c`'s `cos_window()` -- a genuine, pre-existing C bug, not a Python port issue

After the earlier fixes, `split_spectrum` itself crashed on real
NISAR_CSAF data (`NSR_20260331A`) with `double free or corruption (out)`
(exit 134/SIGABRT) partway through writing lines. Unlike every other bug
found this week, this is in the **C binary itself**
(`gmtsar/split_spectrum.c`), not the Python framework.

Root cause: `cos_window()` builds a bandpass window into `filter[]`, a
heap array of exactly `N` (`nffti`) doubles, using three loops whose
start/end indices are derived from `nc`, `flat_nb`, `cos_nb` (all
functions of the sub-band center frequency and bandwidth relative to the
sampling rate). For some real parameter combinations -- confirmed on this
exact scene -- `nc - flat_nb - cos_nb - 1` comes out negative, so the
second loop starts writing at a negative index: `filter[-1]`,
`filter[-2]`, ... -- a **heap-buffer-underflow**, writing a few doubles
*before* the start of the `filterh`/`filterl` allocations. This doesn't
crash immediately; it corrupts the allocator's bookkeeping for whatever
chunk sits just before `filter[]` in memory, which only gets detected
later when *that* chunk is `free()`'d -- explaining why the crash
happened at the very end of the write loop, seemingly unrelated to
`cos_window()`, which ran first and returned normally.

Confirmed with a standalone AddressSanitizer harness (not the full GMTSAR
build, which needs `gmt.h`/`tiffio.h` unavailable in this sandbox) built
from `cos_window()`'s code verbatim: reproduced a real
`heap-buffer-overflow ... 8 bytes to the left of` the `filter[]`
allocation with `bc=50` (a tiny bandwidth relative to `fs`/`N`, which
drives `nc` down near 0). Confirmed the reproduction is genuine (not a
harness artifact) before writing the fix.

Fixed by clamping each loop's start index to `>= 0` and adding an `i < N`
guard to each loop's continuation condition -- eliminates the
out-of-bounds write for any input, while leaving every write for
already-in-bounds indices completely unchanged (verified: a realistic
in-bounds case still produces `filter[nc] == 1.0` exactly as before).

**Verification**: confirmed the original (unfixed) `cos_window()` code,
extracted verbatim into a scratch harness, reproduces a real
`heap-buffer-overflow ... 8 bytes to the left of` the `filter[]`
allocation under ASan with `bc=50` -- before writing the fix. Added
`gmtsar/tests/test_split_spectrum_cos_window.c`, a standalone (no
`gmt.h`/`tiffio.h`/GMTSAR-build dependency) ASan harness with the FIXED
`cos_window()` copied verbatim, covering the exact crash reproduction
(`bc=50`), `nc==0` exactly, a realistic in-bounds NISAR-like bandwidth
(regression check: `filter[nc] == 1.0` unchanged), and the `fs/3`
boundary case. Build & run: `gcc -fsanitize=address -g -O0
test_split_spectrum_cos_window.c -o /tmp/tcw -lm && /tmp/tcw` -- prints
`ALL CASES PASSED` and exits 0. Confirmed passing.

**This requires a rebuild, not just `git pull`** -- `split_spectrum` is a
compiled C binary. `install.py --rebuild` is sufficient and is the right
tool for this (simpler than a manual `cd gmtsar && make`): `do_build()`
runs `make`/`make install` from the repo root, and GMTSAR's Makefile is
recursive, so that one call recompiles anything under `gmtsar/` whose
source changed -- including `split_spectrum.c` -- via normal Make
dependency tracking, then re-stages the rebuilt binary into `<repo>/bin`.
```
python3 gmtsar/python/install.py --system conda --conda-env <env> --rebuild
```
Confirm the binary's mtime is newer than `split_spectrum.c` before
re-running `correct_iono=1`.

## Fixed 2026-09-24 (3): `cleanup topo` deleted `trans.dat` before the reuse guard ever got a chance to run

The user noticed `dem2topo_ra` still prints `no file trans.dat` on every
single run, even after the earlier-today caching fix. Traced it: `_topo_stage`
(intf_batch's stage-1 helper) unconditionally runs `run("cleanup topo")` as
its very first line, every time -- and `cleanup topo` deletes every file in
`topo/` except `dem.grd`, including `trans.dat` and `topo_ra.grd`. So the
file is already gone by the time `dem2topo_ra`'s reuse check ever looks
for it. This predates every change made today; it's the original design,
sensible for the old one-shot workflow, but it means the trans.dat caching
added earlier today was effectively dead code inside `intf_batch` itself
(it still helps `dem2topo_ra`'s other callers, like `merge_unwrap_geocode_tops`'s
own pattern, which don't clean topo/ first).

Per the user's standing instruction not to change how existing
interferograms are produced without opting in, this is a new config key,
default off: `reuse_topo` (default `0`) preserves the exact prior
behavior -- `cleanup topo` still runs every time. Setting `reuse_topo = 1`
skips that one command, letting `dem2topo_ra`'s own mtime check (still
requiring `trans.dat` to be newer than both `master.PRM` and `dem.grd`)
decide whether to reuse it.

**Verification**: added `test_reuse_topo_unset_still_runs_cleanup_topo`
(regression guard: unset must still run `cleanup topo`, byte-for-byte) and
`test_reuse_topo_1_skips_cleanup_topo` to `bin_py/tests/test_intf_batch_iono.py`.
All 10 tests in the file pass.

## Fixed 2026-09-24 (2): the self-heal check itself could crash with `IndexError` instead of healing

Immediately after the self-heal fix directly below, a fresh single-pair
`batch_processing` run hit a NEW crash in the fix's own validation code:

```
File "intf_batch", line 133, in _prm_has_valid_wavelength
    wl = grep_value(prm_path, "radar_wavelength", 3)
File "gmtsar_lib.py", line 211, in grep_value
    val = line.split()[i-1]
IndexError: list index out of range
```

Root cause: `gmtsar_lib.grep_value`'s `line.split()[i-1]` assumes the
matched line has at least `i` whitespace-separated tokens. A PRM left
behind by the *original*, pre-2026-09-23 version of the `correct_iono`
bug can have a line like `radar_wavelength = ` -- key and `=` present,
but no value token at all (not merely a missing line, which
`grep_value` already handled fine by leaving `val` at `""`). `line.split()`
on that line is `["radar_wavelength", "="]` -- only 2 tokens -- so
`[i-1]` with `i=3` raises `IndexError` instead of returning `""`.
`_prm_has_valid_wavelength` called `grep_value` expecting it to return a
value or `""`, not raise -- so the exception propagated straight out and
killed `intf_batch` entirely, which is the opposite of what a self-heal
check is for: the one file it's specifically meant to be checked *because
it might be broken* is the one that crashed it.

Fixed by wrapping both `grep_value` calls in `_iono_split_scene`
(`_prm_has_valid_wavelength`'s own check, and the `high_wavelength`/
`low_wavelength` read from `split_spectrum`'s output) in
`try/except (IndexError, ValueError, OSError)`, treating any failure to
read a usable value the same as reading an explicitly blank one: "not
valid, re-split" for the cache check, and the existing 2026-09-23
fail-loud `RuntimeError` for the `split_spectrum` output read.

**Not fixed** (deliberately out of scope): `gmtsar_lib.grep_value`'s
`line.split()[i-1]` is a general landmine used throughout this codebase
wherever a PRM/params file might have a key with a missing value --
fixing every call site is a much larger, separate audit. This entry only
hardens the two call sites this feature itself introduced.

**Verification**: added `test_prm_with_blank_wavelength_line_does_not_crash`
to `bin_py/tests/test_intf_batch_iono.py` -- unlike the other tests in
that file, it uses the REAL `gmtsar_lib.grep_value` (captured before
`setUp()` overwrites it with a mock) against a real on-disk PRM
containing `"radar_wavelength = \n"`, to reproduce the exact crash rather
than a stand-in that might not match. Confirmed the crash is real and
reproducible standalone (`grep_value` on that exact line raises
`IndexError`) before writing the fix. All 8 tests in the file pass.

## Fixed 2026-09-24: `_iono_split_scene`'s "already split" cache could never self-heal from the 2026-09-23 bug

The 2026-09-23 fix (below) stopped a failed `split_spectrum` from writing
a blank `radar_wavelength` silently -- but only for *scenes split after
that fix landed*. `_iono_split_scene`'s idempotency check only looked for
`SLC_H/<stem>.SLC` and `SLC_L/<stem>.SLC` -- not whether their PRMs
actually carry a usable `radar_wavelength`. Any scene already split by a
run from *before* the fix has those `.SLC` files sitting on disk next to
a PRM with a blank `radar_wavelength`, so the check trusted it as
"already split" and skipped re-splitting it -- forever. Confirmed on real
data: the exact same `ZeroDivisionError` recurred on 2026-09-24 for
`NSR_20251225A`/`NSR_20260106A`, a *different* scene pair than the
original 2026-09-23 report, well after that fix was committed and pulled.

Fixed by having `_iono_split_scene` also validate both PRMs
(`_prm_has_valid_wavelength`: file exists and `radar_wavelength` parses as
nonzero) before trusting the cache; if either is missing or still blank,
it re-splits and overwrites, self-healing instead of failing the same way
forever.

**If you've already hit this**: any scene that failed with this
`ZeroDivisionError` before pulling this fix has a broken `SLC_H`/`SLC_L`
PRM sitting on disk right now. You do NOT need to manually delete
anything -- the next `intf_batch` run will detect the invalid
`radar_wavelength` and re-split that scene automatically.

**Verification**: added `test_stale_broken_split_scene_is_repaired` to
`bin_py/tests/test_intf_batch_iono.py` (simulates the pre-fix broken
on-disk state -- `.SLC` present, `radar_wavelength` invalid -- and asserts
`_iono_split_scene` re-runs `split_spectrum` instead of skipping). All 7
tests in that file pass.

## Built 2026-09-23: `dem2topo_ra` reuses an existing `trans.dat` instead of always recomputing it

The user flagged that `gmt grd2xyz --FORMAT_FLOAT_OUT=%lf dem.grd -s |
SAT_llt2rat_py master.PRM 0 -bod > trans.dat` took 15+ minutes on real
NISAR_CSAF data, and `intf_batch` calls `dem2topo_ra` unconditionally at
the top of every run (before the pairs loop) -- so simply re-running step
4 to pick up an unrelated change (e.g. adding `correct_iono=1`) redoes
this every time, even though `trans.dat` hasn't actually changed.

There's already precedent for skipping this exact step elsewhere in the
codebase: `merge_unwrap_geocode_tops` does `if not
check_file_report("trans.dat"): ...`. But a bare existence check isn't
enough here -- `trans.dat` is a pure function of `master.PRM` (orbit/
geometry fields) and `dem.grd`; if either changes (a new DEM, a re-aligned
master) after `trans.dat` was written, reusing it silently produces a
wrong `topo_ra.grd` with no error at all -- exactly the class of quiet-
wrong-answer bug this whole project has been chasing all session, just
pointed the other direction (trusting a stale cache instead of missing a
file). So `dem2topo_ra` now also requires `trans.dat`'s mtime to be `>=`
both `master.PRM`'s and `dem.grd`'s before reusing it; otherwise it
recomputes exactly as before. Deleting `topo/trans.dat` by hand still
forces a recompute at any time.

**Verification**: `python3 -m py_compile utils/dem2topo_ra` passes.
`dem2topo_ra()` is one large monolithic function (needs real PRM fields,
a real `dem.grd`, and further real `gmt` calls this sandbox can't run --
same situation as `geocode`'s `ph_iono_ll.grd` change below), so rather
than claim integration coverage that doesn't exist, added
`bin_py/tests/test_dem2topo_ra_trans_dat_cache.py`, which isolates the
exact reuse-decision expression added and exercises it against real files
with controlled mtimes: no `trans.dat` -> recompute, fresh `trans.dat` ->
reused, `trans.dat` older than `dem.grd` -> recompute, `trans.dat` older
than `master.PRM` -> recompute, identical mtimes -> reused. All 5 pass.

## Fixed 2026-09-23: `correct_iono` silently wrote a blank `radar_wavelength`, surfacing as a `ZeroDivisionError` ~15 minutes later inside `filter`

Real failure from the user's first full `correct_iono=1` run on real
NISAR_CSAF data (pair NSR_20260331A/NSR_20260412A): `intf` for the
`intf_h`/`intf_l` sub-bands "succeeded" (rc=0 — the wrapper script always
exits 0 regardless of what happened inside it, same tolerance pattern as
everywhere else in this codebase), but never actually wrote
`real.grd`/`imag.grd`/`phase.grd`. ~15 minutes later, `filter` crashed with
`FileNotFoundError: ... 'realfilt.grd'` — nowhere near the real cause.

Root cause: `_iono_split_scene` (added 2026-09-21, see below) does

```python
wl = grep_value(params_path, key, 3)
...
replace_strings(f"{stem}.PRM", "wavelength", f"radar_wavelength = {wl}")
```

`grep_value` returns `""` (never raises) if `split_spectrum`'s redirected
stdout (`params_{stem}`) doesn't contain a `high_wavelength`/
`low_wavelength` line — which is exactly what happened for this scene
pair. `replace_strings` then wrote `radar_wavelength = ` (empty value) into
the split-band PRM. `phasediff_py`'s `_parse_prm` sees the empty value,
skips the key (`if not val: continue`), and `p["lambda"]` stays at its
`0.0` default — so `cnst = -4.0 * PI / p2["lambda"]` inside `phasediff`
divides by zero, `phasediff_py` exits 1, `run()` swallows it with a WARN,
and `intf`'s wrapper script "finishes" anyway with nothing written. The
actual upstream question — why `split_spectrum` didn't produce a usable
`high_wavelength`/`low_wavelength` line for this scene — is still open;
this fix stops the failure from masquerading as a `filter`/`conv` bug 15
minutes downstream, but doesn't explain `split_spectrum`'s own behavior
here. Next time this fires, the new error message points straight at the
scene and the exact command to re-run manually to see why.

Fixed by validating `wl` in `_iono_split_scene` before writing it into the
PRM: if it isn't a nonzero number, raise immediately with the scene name,
the `params_path`, and the exact `split_spectrum` command to re-run by
hand — instead of writing a broken PRM that fails silently, far away, much
later. Consistent with this project's no-silent-fallback rule.

**Verification**: added `test_split_scene_empty_wavelength_fails_loud` to
`bin_py/tests/test_intf_batch_iono.py` (mocks `grep_value` to return `""`,
asserts `_iono_split_scene` raises `RuntimeError` naming `high_wavelength`
and `split_spectrum`). All 6 tests in that file pass
(`python3 -m unittest test_intf_batch_iono`).

## Built 2026-09-23: `geocode` now projects `ph_iono.grd` to `ph_iono_ll.grd`

Real gap found by the user while inspecting the first correct_iono run
(see the 2026-09-21 entry below): `geocode` projects a fixed list of
radar-geometry grids to lon/lat (`corr.grd`, `phasefilt.grd`, `unwrap.grd`,
...) but never touched `ph_iono.grd` (the ionospheric phase screen
`intf_batch`'s iono block produces) — so the screen only ever existed in
radar coordinates, with no geocoded counterpart to actually look at
geographically. Fixed by adding one more guarded block, following the
exact pattern already used for every other optional grid in this function
(`if check_file_report('X.grd'): _project(...)`) — `ph_iono.grd` only
exists for a pair processed with `correct_iono=1`, so a workflow run
without ionospheric correction hits `check_file_report`'s `False` branch
and this is a no-op, identical to before. Produces `ph_iono_ll.grd`.

**Verification note**: `python3 -m py_compile utils/geocode` passes. Did
NOT add a dedicated mocked test for this one line — `geocode()` is one
large monolithic function that reads many other grids unconditionally
before reaching this point, so exercising it end-to-end would require
mocking most of the function's internals for a change that is a direct,
structural copy of four already-adjacent guarded blocks (`unwrap.grd`,
`unwrap_mask.grd`, `xphase_mask.grd`, `phasefilt_mask.grd`) doing exactly
the same `check_file_report` + `_project` + `grdedit` sequence. Flagging
this honestly rather than claiming coverage that doesn't exist — if this
turns out wrong, the four neighboring blocks are the reference to compare
against.

## Built 2026-09-21: `correct_iono` (split-spectrum ionospheric correction) wired into `intf_batch`

**New feature, at the user's explicit request — NOT a port of existing
tested code, and NOT yet verified against real data.** Before this,
`intf_batch` (the batch/stack driver behind `batch_processing` step 4)
never read `correct_iono` from config at all — setting it had zero effect.
Ionospheric correction only existed in the single-pair `p2p_processing`
path (`p2p_stages.py`'s `P2P4MakeFilterInterferograms`), which the user
isn't using for their NISAR_CSAF stack.

**What it does**: split-spectrum ionospheric phase estimation (Gomba et al.
2016, Fattahi et al. 2017 filtering) — the same algorithm `p2p_stages.py`
already implements, not a different method. `intf_batch` gained two new
functions: `_iono_split_scene` (splits one already-aligned scene's SLC
into high/low sub-bands via `split_spectrum`, once per unique scene
appearing in `intf.in` — idempotent, skips a scene already split) and
`_iono_one_pair` (per pair: intf+filter each of high/low/original,
optionally unwrap and call `estimate_ionospheric_phase` to produce a
corrected `phasefilt.grd`). Gated end-to-end by `correct_iono` (default 0
— every line of this feature is dead code unless a config explicitly sets
`correct_iono = 1`); further gated by `iono_skip_est` (default 1, matching
the existing project-wide default in `pop_config`'s template — i.e. even
with `correct_iono=1`, the unwrap+correction step is skipped by default,
only the raw high/low/orig `phasefilt.grd` screens are produced until the
user also sets `iono_skip_est = 0`). `correct_iono=1` additionally requires
`range_dec`/`azimuth_dec` in config (used to decimate the iono-specific
filter step) — fails loud with a clear message if either is missing,
rather than guessing a default (neither has a universally sensible one).

**A real design simplification, not a straight port**: `p2p_stages.py`'s
iono path runs `split_spectrum` mid-alignment, before the final `resamp_py`
swap — so it has to re-derive a resample step for the high/low sub-bands
afterward, via `_iono_LH_fitoffset_and_resamp`. While investigating that
function to decide whether to reuse it, found a real, separate, pre-existing
latent bug in it (not touched by this change, not exercised by anything):
it symlinks a frequency file under one name (`freq_alos2.dat` for most
SATs, including a nonexistent one for NSR) but then unconditionally reads
a different hardcoded filename (`freq_xcorr.dat`) — broken for any SAT
outside the small `_SAT_RAW_INPUT` group. Rather than depend on (or fix)
that function, `intf_batch`'s version sidesteps the whole problem: because
`intf_batch` only ever runs after `align_batch`/`align_batch_nsr` has
*already* produced a fully-aligned, master-conforming `SLC/<stem>.SLC`,
`split_spectrum`'s high/low outputs inherit that same alignment directly
(splitting the range spectrum doesn't move any pixels) — no resample step
needed at all. This was confirmed as sound reasoning with the user (who
has NISAR ionospheric-correction domain expertise) before implementing,
not assumed unilaterally.

**Explicitly out of scope for this round, flagged by the user**: NISAR
actually acquires two REAL, physically-separate frequency bands (A and
B) — using the real Frequency-B interferogram as the "other band" for
ionospheric estimation, instead of a synthetic `split_spectrum` of one
band, would be a more scientifically appropriate method for NISAR
specifically. Checked the actual upstream reference this fork is ported
from (`gmtsar/csh/p2p_processing_nsr.csh`, itself a very recent,
provisional addition marked "needs to be integrated back into the generic
p2p_processing.csh") — it does NOT implement real dual-frequency
correction either; it uses the same generic synthetic split-spectrum
method for NSR as every other single-band sensor. So there is no existing
implementation anywhere in this codebase (Python or csh) to fall back on
or port. The user is going to look for a GMTSAR variant that does this
properly and follow up — worth revisiting once found, per their explicit
request to keep this in mind as a future option.

**Verified**: `python3 -m py_compile utils/intf_batch` clean. Standalone
mock test (no real GMT/GMTSAR/data available in the environment that made
this change — same limitation as every other fix this session) covering:
(1) `correct_iono` unset produces literally zero new calls versus the
pre-existing behavior — the regression-safety guarantee the user explicitly
asked for when scoping this work; (2) `correct_iono=1` with the default
`iono_skip_est=1` splits each of 3 unique scenes across 2 pairs exactly
once (not once per pair), builds high/low/orig interferograms per pair,
and does not call `estimate_ionospheric_phase`; (3) `correct_iono=1,
iono_skip_est=0` does call `estimate_ionospheric_phase` once per pair and
composes a corrected `phasefilt.grd`; (4) `correct_iono=1` without
`range_dec`/`azimuth_dec` fails loud with a clear message rather than
guessing; (5) a scene already split (an existing `SLC_H`/`SLC_L` `.SLC`)
is correctly skipped on a re-run. **None of this has been run against
real NISAR data or real GMT** — the user is running it against their
actual NISAR_CSAF stack next and will inspect the resulting phase screens
directly; if the reasoning above about not needing a resample step turns
out to be wrong, or the results look off, this is the first place to
revisit.

## Fixed 2026-09-18: `install.py`'s `locate_conda_env` guessed a fixed path instead of asking conda

**Real bug found via an actual remote `install.py --system conda --conda-env
gmtsar --rebuild` re-run** (a JupyterHub-style host, not a fixture): it
failed with `ERROR: conda create exited 0 but /opt/conda/envs/gmtsar still
doesn't exist -- check the conda output above` — even though the preceding
`conda create -n gmtsar -y -c conda-forge gmt=6.4 ...` line logged `done in
66.747s (rc=0)`, i.e. conda really did spend a minute genuinely installing
packages, it just didn't put them where the script assumed.

Root cause: `locate_conda_env()`'s pre-create existence check
(`_find_existing_conda_env`) and its post-create success check both only
ever looked at a fixed `conda_base/envs/<name>` path (`conda_base` resolved
from `$CONDA_EXE`/`which conda`/a short list of common install roots). On
this host, conda's `envs_dirs` config redirects new envs somewhere other
than `conda_base/envs` — a common pattern where the base conda install
(`/opt/conda`) is root-owned/read-only, so per-user envs live under the
user's own home directory instead (this project's own earlier netCDF4 fix,
2026-09-xx, already pointed at exactly such a path,
`/home/jovyan/.local/envs/gmtsar`, for the same reason). `conda create -n
gmtsar` has no `--prefix`/`-r` override here, so it silently honors
`envs_dirs` and creates the env exactly where configured — just not at the
one fixed path the script checked.

This is the identical bug class already found and fixed for the Windows
code path on 2026-07-23 (`_windows_conda_env_paths`, using `conda env list
--json` as the authoritative source instead of directory-guessing) — that
fix was never mirrored onto POSIX, so the same failure mode was still live
here.

**Fixed**: added `_conda_env_list_json()` (POSIX port of
`_windows_conda_env_paths`' approach) and wired it into `locate_conda_env`
as a fallback both before deciding a fresh `create` is needed and after
`create` returns, before declaring failure — so a genuinely-existing env
under a non-default `envs_dirs` location is found either way, and the
error message only fires when the env truly doesn't exist anywhere `conda`
itself reports. **Verified**: a standalone test (fake `conda` executable
whose `env list --json` reports an env living outside `conda_base/envs`,
and whose `create` exits 0 without ever populating `conda_base/envs/<name>`
— reproducing the real host's exact behavior) confirms `locate_conda_env`
now returns the real env path instead of erroring; a second test confirms
a genuinely-nonexistent env (empty `env list --json`, still-missing
directory after create) still fails loudly, with an updated message noting
both checks were tried.

**Severity correction, same day, once re-run against the real remote host:**
this was NOT merely a wrong error message — the failed `conda create -n
gmtsar -y ...` call that produced the original error had already silently
**wiped and recreated** the user's real `gmtsar` env in place, destroying
everything installed into it beyond this fork's bare bootstrap package list
(h5py, numba, and netCDF4, all installed by hand over the course of this
session, were gone; `import h5py` started failing in scripts that had
worked minutes earlier). Root mechanism, confirmed against conda's own
documented behavior (see
https://github.com/conda/conda/issues/10432): `conda create -n <name>`,
when `<name>` already exists ANYWHERE in conda's own environment registry
(not just under the fixed path this script was checking), prints `WARNING:
A conda environment already exists at '<path>' / Remove existing
environment (y/[n])?` — and `-y` (which `install.py`'s create call always
passes) auto-confirms that prompt too, not just package-plan confirmations.
So the pre-fix code's blind-guess existence check didn't just fail to
*find* the real env — by failing to find it, it walked straight into
conda's own destroy-and-recreate path for a same-named env it didn't know
it was colliding with. The fix above (checking `conda env list --json`
*before* ever calling `create`) closes this for good going forward — the
real env is now found and returned before the destructive `create -y` call
is ever reached — but it cannot undo damage from a run that predates the
fix. **Recovery for anyone hitting this**: re-run `install.py --system
conda --conda-env <env>` *without* `--rebuild` (so `do_python_deps()` runs
again) to reinstall `requirements.txt` into the recreated env.
## Built 2026-08-09: NISAR batch/stack processing — `pre_proc_batch_nsr`, `align_batch_nsr`

**Prototype, NOT yet validated against a real 3+ scene stack** (per Rule 13,
recorded here as its own state rather than folded into "done"). Before this,
NISAR only had the single-pair path: `p2p_processing NSR_A`/`NSR_B` +
`pre_proc_nsr`, proven end-to-end on the real 2-scene `NISAR_Ethiopia` case
(see the "Attempted 2026-07-12: SAR sensor preprocessors" entry below).
`pre_proc_batch`/`intf_batch`'s own `_SUPPORTED_SATS` explicitly excluded
NSR — there was no way to align/interferogram more than one pair.

Two new scripts (`gmtsar/python/utils/pre_proc_batch_nsr`,
`.../align_batch_nsr`) generalize the proven single-pair recipe to a stack,
verbatim — they do NOT reuse generic `align_batch`'s algorithm (DEM-based
`SAT_llt2rat` ray-tracing + 3rd-order fit), because that's not what NISAR's
validated path actually does. Instead they replay
`p2p_stages.py`'s exact NSR branch (`P2P2FocusAlign`, `_xcorr_and_fitoffset`,
`_resamp_and_swap`: amp-based `xcorr_py` 40×40 grid + `fitoffset_ra`
10,10-order polynomial → `r.grd`/`a.grd` → `resamp_py` factor 5) in a loop
against one master. `baseline_table` and `select_pairs` needed no changes —
both were already NISAR-aware (baseline_table's SC_identity==5/year>=2013
epoch branch predates this work). `intf_batch` gained an NSR branch in its
OFFSET_TOPO step (dynamic decimation via `topo_ra.grd`'s x_inc, mirroring
`p2p_stages._offset_topo_shift`, since NISAR has no fixed decimation
constant the way ALOS/TSX do) plus a fail-loud `else` for any future SAT
that hits that branch with no rule — a latent Rule-1 gap in the pre-existing
code, fixed as a side effect. `batch_processing`'s dispatcher now routes
step 1/2 to the NSR scripts for `SAT in (NSR_A, NSR_B)`.

**What's real vs. unverified:**
- Every individual command in the alignment loop (`SAT_baseline_py`,
  `slc2amp`, `xcorr_py`, `fitoffset_ra`, `resamp_py`) is the exact command
  the proven single-pair path already runs — not reimplemented, only
  looped. `pre_proc_nsr` itself is unchanged (already wired ON,
  byte-identical to C, see below).
- **Not yet run end-to-end against real data.** All Python files
  `py_compile` clean; no case in `tests/cases.py` currently exercises a
  3+ scene NISAR stack (`NISAR_Ethiopia` is 2 scenes = 1 pair, which
  doesn't exercise the *batch* loop logic — a master + exactly one repeat
  is a degenerate stack). The user has additional NISAR granules on
  another machine; a real run there is the next step, not yet done here.
- One unvalidated-but-flagged micro-optimization opportunity: `align_batch_nsr`
  recomputes `amp-<master>.grd` on every loop iteration (verbatim with the
  single-pair recipe, which has no batch context to reuse it across calls).
  Safe-looking, not hoisted out of the loop until a real stack run confirms
  parity — see the comment in `_align_one`.

**TODO before this can be called "wired ON" per Rule 13:** a real
multi-scene NISAR run (ideally added as a new `tests/cases.py` fixture
distinct from `NISAR_Ethiopia`, since that tarball only has 2 scenes),
a parity/regression test per Rule 8, and a `master_image` auto-population
step in `pop_config`/`pre_proc_batch_nsr` so the manual "set master_image
to the derived stem before step 4" requirement isn't a footgun.

**Real bug found 2026-09-01, via an actual remote run against real
NISAR_CSAF data (not synthetic):** `pre_proc_nsr`'s `_make_slc_nsr()`
passed `region_cut` through to `make_slc_nsr_py`/the C binary
unconditionally, including the literal string `"-999"` — pop_config's
own "not set" sentinel (same convention as `earth_radius`/`near_range`/
`fd1`, see pop_config's template). Both `make_slc_nsr_py.make_slc_nsr()`
(called with `region_cut=None`) and the C binary (called with only 4
positional args) already correctly expand to the full scene internally
when no crop is given — the bug was only in never routing the sentinel
to that already-working path, so `get_range("-999", ...)` got called and
raised (can't split "-999" into 4 slash-separated ints). **Never caught
by the NISAR_Ethiopia parity test**, because that test's bundled config
always sets a real `region_cut` — this is a real, exactly-Rule-9 case of
"passing on synthetic/curated inputs isn't the same as passing on a real
unedited default." Only surfaced because `pre_proc_batch_nsr` got run
against pop_config's unedited output. Fixed in `pre_proc_nsr` (both
dispatch branches now treat `region_cut in (None, "", "-999")` as "full
scene"). **No regression test added yet** — this fork's `h5py`/real
NISAR fixture isn't available in the environment that made this fix;
flagging per Rule 8 rather than silently calling it done.

**Second real bug found 2026-09-01, same remote NISAR_CSAF run, immediately
after the fix above:** `pop_config` wrote its generated config directly to
a hardcoded `./config.py` via `open('config.py', 'w')`, ignoring stdout
entirely — not NSR-specific, affects every SAT. Every existing caller
happened to redirect stdout to a file literally named `config.py` (this
script's own usage docs say `pop_config SAT > config.py`;
`tests/case_runner.py`'s `_stage_config` does the same), so it "worked"
only by coincidence: the real content came from the internal write, and
the shell's `>` redirect silently captured nothing. `batch_processing`'s
own auto-generate-config step — used whenever the caller omits the
trailing `[config]` argument, e.g. `batch_processing NSR_A <master>
data.in 1` with no 5th arg — redirects to `config.<SAT>.txt` instead, a
different filename, which exposed the bug: `config.<SAT>.txt` came out
empty, and `_get_config()` (in `pre_proc_nsr`) read `""` for
`SLC_factor`, crashing on `float('')`. Root-caused by tracing exactly
where `batch_processing`'s auto-generated config filename diverges from
`pop_config`'s hardcoded write target, then confirmed no other caller
relied on the internal-write side effect. Fixed by having `pop_config`
actually write to stdout (`sys.stdout.write(render(sat))`) instead of
opening `config.py` itself — verified manually: `pop_config NSR_A >
config.NSR_A.txt` now contains the real `SLC_factor`/`region_cut` values
and no stray `config.py` is created. **No regression test added yet** —
same environment gap as above (this fork's test harness needs a
subprocess/stdout-capture check added to `tests/`, not yet written).

**Memory blowup found 2026-09-02, same remote NISAR_CSAF run, once past the
two bugs above:** `make_slc_nsr_py.py`'s `write_slc_hdf5()` was extremely
memory-hungry writing out a full, uncropped scene (the normal case now that
`region_cut = -999` is correctly honored as "full scene" rather than
crashing). Root cause: it materialized the *entire* cropped region as a
stack of full-size temporaries at once — complex64 region (8 B/px), float64
real/imag copies (16 B/px), float32 real/imag (8 B/px),
`f32_to_i16_batch`'s own internal finite/hi/lo/trunc/out temporaries
(several more full-size float32/bool arrays), int16 outputs (4 B/px), and a
final interleaved int16 array (4 B/px) duplicating the whole output right
before the single `fp.write()` — many times the 4 B/px final output size,
all held in RAM simultaneously, for a real NISAR scene's full extent.
Fixed by chunking along rows: read/convert/quantize/write one horizontal
stripe of the HDF5 dataset at a time (ordinary h5py slicing, which already
only pulls the requested sub-region off disk) instead of the whole region
in one shot. Column cropping (the multiple-of-4 width adjustment) is
computed once up front exactly as before and applies unchanged to every
stripe; only the row range is chunked. Diagnostic counters
(sat_hi/sat_lo/zero_conv, sigma) are now accumulated across chunks as
exact int64 sums instead of computed once over the full array — integer
summation is associative, so this doesn't change the result. Default chunk
size is 4096 rows (`_DEFAULT_ROWS_PER_CHUNK`), overridable via a new
`rows_per_chunk` kwarg on `write_slc_hdf5()`. **Verified, not just
reasoned through:** no h5py in the environment that made this fix, so
tested with a standalone numpy-array stand-in for the h5py Dataset (slicing
behavior is identical for this purpose) — chunked vs. single-shot produced
byte-identical `.SLC` output and identical diagnostic counters across 7
chunk sizes (1, 3, 4, 7, 16, 64, 1000 rows) against a synthetic scene sized
to NOT be a multiple of any of them, including NaN/±Inf/saturating edge-case
pixels to exercise every branch of `f32_to_i16_batch`. **Still flagged per
Rule 8**: this is not the same as a real-HDF5-file regression test against
actual NISAR data, which still needs h5py + a real fixture to add properly.

**Three bugs found 2026-09-02, in `baseline_table`, while investigating a
user report of "only 4 columns" in `raw/baseline_table.dat`** (expected 7:
`ORB ST0 YDAY Bpl Bperp xshift yshift`):

1. **ORB always empty for NISAR.** `_orb_id()`'s default branch does
   `input_file.split('.')[0]` on the aligned PRM's `input_file` field —
   but `make_slc_nsr_py.py`'s `pop_prm_hdf5()`/`write_prm()` never sets or
   writes an `input_file` field into NISAR PRMs at all (every other
   sensor's preprocessor does). `SC_identity` 14
   (`make_slc_nsr_py.SC_IDENTITY_NSR`) isn't one of `_orb_id`'s
   special-cased values, so it always hit the default branch on `""`.
   Fixed with a dedicated `ssc == 14` branch that derives a stable ID from
   the aligned PRM's own filename stem (e.g. `NSR_20260331A`) instead —
   already the canonical per-scene name used everywhere else in this
   pipeline, no new PRM field needed.
2. **xshift/yshift always empty, for every sensor, not just NISAR.**
   `baseline_table` greps `SAT_baseline_py`'s stdout for literal keys
   `"xshift"`/`"yshift"` — but `SAT_baseline_py`'s `write_prm_baseline()`
   actually emits fields named `"rshift"`/`"ashift"` (range shift /
   azimuth shift). Those two lookups have always returned `""`. Fixed by
   matching the real key names.
3. **Wrong epoch for NISAR's YDAY column (off by ~6 years' worth of
   days).** The module docstring already documented an intended
   `SC_identity 5, YR>=2013 (NISAR re-tagged) -> 2014-01-01` epoch — but
   that predates `make_slc_nsr_py.py` actually setting `SC_identity=14`
   (not 5) in NISAR PRMs, so NSR rows always fell into the generic `else`
   branch (2020-01-01 epoch) instead. Didn't break `select_pairs`
   relative-day-separation math (every NSR row shares the same wrong
   epoch, so relative differences were still self-consistent), but did
   make `pre_proc_batch_nsr`'s `stacktable_all.pdf` calendar-year x-axis
   wrong, since that plot hardcodes a 2014 offset. Fixed with an explicit
   `ssc == 14` branch using the 2014 epoch.

All three root-caused by reading `SAT_baseline_py`'s actual output format
and `make_slc_nsr_py.py`'s actual PRM field set side-by-side with
`baseline_table`'s parsing/branching logic — not guessed. **Verified by
reproduction**: a synthetic `SAT_baseline_py` stand-in + a NISAR-shaped PRM
(no `input_file`, `SC_identity=14`) reproduced the exact reported symptom
against the pre-fix code (`" 2026104.5432100000 2296 12.345... -45.678...  "`
— leading space from the empty ORB, trailing double space from empty
rshift/ashift, whitespace-splitting into exactly 4 tokens), and the fixed
code produces all 7 fields correctly against the same synthetic input. Not
a real-HDF5/real-SAT_baseline-binary test (flagged per Rule 8), but a
stronger check than reasoning alone.

**Structural gap found 2026-09-03, via an actual remote NISAR_CSAF run
reaching interferogram formation:** `phasediff_py` failed with `RuntimeError:
The dimensions of range do not match` comparing the master's and a repeat
scene's aligned PRMs from `SLC/` — many steps downstream of where the real
problem occurred. Root cause: `align_batch_nsr`'s `_align_one()` chains
`SAT_baseline_py` → `slc2amp` → `xcorr_py` → `fitoffset_ra` → `resamp_py` →
`mv`/`cp` entirely through `gmtsar_lib.run()`, which by design never raises
on a nonzero exit (see its docstring — matches legacy csh's tolerance of
"benign" warnings). If any command in that chain silently failed for one
scene, the trailing `mv {aligned}.SLCresamp {aligned}.SLC` / `cp
{aligned}.PRMresamp {aligned}.PRM` would just no-op, leaving `SLC/<aligned>`
as whatever `_stage_slc_inputs` originally staged there — a copy of the
*pre-alignment* PRM, carrying that scene's own native dimensions (each
NISAR granule's raw crop is computed independently in `write_slc_hdf5`, so
scene-to-scene native widths can differ by a few pixels even at the same
`region_cut`). `align_batch_nsr` reported success for every scene while one
was silently left un-aligned; the mismatch only surfaced later, far from
the actual point of failure, with the real upstream error already scrolled
off the log. Fixed by adding `_verify_aligned()`, called right after each
scene's `_align_one()`: checks `.PRM`/`.SLC`/`.LED` all exist, then checks
the aligned PRM's `num_rng_bins`/`(num_patches*num_valid_az)` actually match
the master's (which `resamp_py` is supposed to always overwrite from the
master PRM) — failing loudly with the exact scene name and both dimension
sets instead of letting a silent mismatch propagate. **Verified**: a
synthetic test with matching-dims/mismatched-dims/missing-file PRM pairs
confirmed the check passes silently when dimensions match and exits with a
clear diagnostic in both failure cases. Doesn't fix whatever originally
made the upstream command fail for that scene (unknown — the user's log
didn't capture it) — that still needs investigating on a re-run, but now
the failure will point at the right scene immediately instead of surfacing
as a confusing dimension mismatch deep inside `phasediff_py`.

**Root cause + a real code bug found 2026-09-04, from a full `intf.txt` log
of one interferogram's formation on the remote NISAR_CSAF machine:**
`topo_ra.grd` was never created, and the failure cascaded silently through
`grd2cpt`/`grdimage`/`psconvert` (all "Cannot find file topo_ra.grd"),
`intf_batch` symlinking a dangling `topo_ra.grd`, and `filter`/`geocode`
both crashing with `RuntimeError: read_gmt_grd requires netCDF4.` — while
`dem2topo_ra` itself still exited 0 and `intf_batch` reported the whole
run as `rc=0`.

Root cause: **netCDF4 is not installed** in that remote conda environment.
It's a declared dependency (`gmtsar/python/requirements.txt:21`,
`netCDF4>=1.6`) used pervasively by this fork's in-process GMT
replacements (`gmt_grd_io.read_gmt_grd`/`write_gmt_grd` — `dem2topo_ra`'s
FLIPUD, `filter`'s amplitude/HYPOT step, `geocode`'s masking step). Install
it (`pip install netCDF4` or `conda install -c conda-forge netcdf4` in the
`gmtsar` env) and re-run `install.py --rebuild`.

That alone doesn't explain why the failure was so hard to trace, though —
a real bug in `dem2topo_ra`'s `_grdmath_flipud()` made it worse: when the
in-process FLIPUD write raised (here, the missing-netCDF4 `RuntimeError`),
its `except` handler was supposed to "flush the stashed in-memory grid to
disk so the `gmt grdmath` subprocess fallback can still succeed" — but
that flush re-popped `_PENDING_INMEM_GRID`, and the entry had already been
popped earlier in the SAME `try` block, before the failing write. The
second pop always returned `None`, so the entire recovery branch was
unreachable dead code. The fallback subprocess then ran `gmt grdmath
pixel.grd FLIPUD = topo_ra.grd` against a `pixel.grd` that was never
written (the whole point of the in-memory chain is to skip writing it),
failing with `grdmath [ERROR]: pixel.grd is not a number, operator or file
name` — and since `run()` never raises on a nonzero exit, and
`dem2topo_ra()` had no check that `topo_ra.grd` actually got produced,
none of this stopped the pipeline from reporting success.

Fixed two ways: (1) `_grdmath_flipud` now pops the stash exactly once, up
front, into a variable reused by both the primary attempt and the
recovery path, and the recovery's own failure is now fatal (`sys.exit`)
instead of silently falling through to a doomed subprocess call; (2)
`dem2topo_ra()` now checks `topo_ra.grd` actually exists right after the
FLIPUD step and exits loudly if not, instead of printing "END" and
returning normally. **Verified**: a standalone test against the real
`_grdmath_flipud` function (mocking `_write_gmt_grd` to fail like the
missing-netCDF4 case) confirmed the stash is now correctly available to
the recovery path (previously always `None`) and that a recovery failure
now exits before ever reaching the subprocess call; a separate success-path
test confirmed the normal (dependency-present) case still writes directly
with no subprocess and no behavior change.

Separately, the same log showed `conv` failing near-instantly with `Can't
open input data NSR_20260530A.SLC` for one repeat scene — likely the same
class of silent alignment failure the `align_batch_nsr` fix above now
catches, not something new; re-running step 2 after pulling that fix
should confirm whether this scene aligned correctly.

**Wrong default config value found 2026-09-16, via an actual remote
NISAR_CSAF run reaching `geocode`:** `corr.grd` came out entirely `0.0`
(not NaN) for every pixel, and `m2s_py` then raised `ValueError: 'llp' is
empty or not a multiple of 3 float32s (got 0 values)` trying to build the
lon/lat/data triplet file from it. Traced through `filter`'s correlation
formula (`tmp.grd = amp1.grd*amp2.grd`; pixels with `tmp.grd < 5.e-21` are
masked to NaN before the `conv` smoothing step that produces `corr.grd`):
`amp1.grd`/`amp2.grd` (each SLC's own amplitude image) measured ~1e-11 in
magnitude on this real data, so their product (~1e-22) fell below that
hardcoded threshold almost everywhere — GMTSAR's `conv` turns a
near-total NaN mask into an all-zero output rather than propagating NaN,
which is what actually surfaced downstream as "0.0 everywhere" instead of
"NaN everywhere."

Root-caused one level further back via `pre_proc_nsr`'s own diagnostic
prints on both the master and repeat scene, across both frequency bands:
"sigma of integers (2048 < sig < 8192)" came out as `0`, and "fraction
set to 0 after cast" came out at `1.93` out of a max of `2.0` (that
counter sums real+imag channels) — i.e. ~96% of every complex sample was
quantizing to exactly `0` during `make_slc_nsr_py.write_slc_hdf5()`'s
float32→int16 cast. That cast is scaled by `SLC_factor` (a `pop_config`
`SAT_OVERRIDES` field), which was `2.0` for both `NSR_A` and `NSR_B` — a
value carried over from `ALOS2`'s convention, never calibrated against
real NISAR data. NISAR's L1 RSLC product is radiometrically calibrated to
real physical units, a completely different (much smaller) numeric scale
than ALOS-2's raw digital counts, so `2.0` was never in the right
ballpark. Measured directly from a real NISAR_CSAF granule (a 2000×2000
block of `swaths/frequencyA/HH`, sampled by the user via a direct h5py
one-liner): raw complex std ≈0.325 for both real and imag. GMTSAR's own
quantization target is a post-scaling sigma of 2048-8192 (per
`pre_proc_nsr`'s own diagnostic print); solving for the factor that lands
at sigma 4096 gives ≈12,612. **Fixed**: `pop_config`'s `SAT_OVERRIDES`
for `NSR_A`/`NSR_B` changed from `{'SLC_factor': 2.0}` to `{'SLC_factor':
12000.0}` (rounded down from 12,612 for a bit of clipping margin on
brighter pixels), with the full derivation recorded in a comment at the
call site. **Verified**: `python3 -m py_compile utils/pop_config` clean,
and `pop_config NSR_A` now emits `SLC_factor = 12000.0` in its generated
config. **Not verified across multiple granules/incidence angles** — this
is one real granule's measurement; if a different NISAR_CSAF stack still
shows sigma near 0 (or heavy clipping) after this change, this default
needs recalibrating against that data too, not assumed universal. **Two
real-world consequences of this fix that are NOT automatic:** (1) any
`config.NSR_A.txt`/`config.NSR_B.txt` already generated before this fix
still has the old `SLC_factor = 2.0` baked in on disk — pulling this fix
alone does not retroactively edit an existing file; it must be
regenerated or hand-edited. (2) every `.SLC` file already produced by
step 1 under the old factor is ~96% zeroed out (near-total data loss,
not merely misaligned) — unlike the earlier alignment-only issue above,
this is a defect in the data itself, so step 1 genuinely needs to be
re-run for the whole stack, not just step 2/4.

## Landed 2026-07-23 (v2.10.x): native Windows — `install.py --system conda-windows-full`

GMTSAR now builds and runs natively on Windows — no WSL, no
MSYS2/Cygwin toolchain, no admin. CMake/Ninja build against a
conda-provided MinGW-w64 toolchain (`m2w64-toolchain`); the Python
framework and `.csh` scripts stage into `bin/` as flat copies (no
reliable unprivileged symlink on Windows — so `--rebuild` is required
to pick up source edits, unlike POSIX's live symlinks). Git for
Windows is the one external prerequisite (`gmtsar_lib.py` routes all
POSIX-syntax shell-outs through Git Bash; `GMTSAR_WIN_BASH` overrides
the location).

**Verified state (Rule 13 vocabulary): wired ON and clean-room
proven for RS2_SLC_Hawaii only.** Two full clean-room runs 2026-07-23
(fresh clone + fresh conda env `gmtsar_cr`, tarball cache reused per
Rule 14): install rc=0 end-to-end including from-scratch
`conda create` and `pip -r requirements.txt`, then `sweep.py --fast
--cases RS2_SLC_Hawaii --topo-mode-ab` → 6/6 comparisons SUCCESS
(SSIM ≥0.999, grd RMS ≤7e-4), matching a same-commit Linux
py-vs-csh run's numbers. Regression guards:
`bin_py/tests/test_windows_port.py` (one test per real bug found in
the bring-up — cmd metacharacter parsing, missing pip, `_win_bash`
race, WSL-stub bash, os.sep tree-name collapse, conv.c text-mode
fopen).

**Real upstream C bug found by this port**: `gmtsar/conv.c` opened
binary SLC/`.grd=bf` files with `fopen(..., "r")` — text mode, a
silent-corruption no-op on POSIX but catastrophic on Windows
(correlation collapsed to ~0 over 85% of a real RS2 swath). Fix
staged at `c_fixes/conv.c` per the v2.9.0 convention, applied at
build time on every platform by `_apply_c_fixes()` (now called from
`do_windows_build()` too).

**Not done / honest gaps** (per Rule 13, "verified for one case" is
not "verified"):
- No py-vs-csh comparison possible on Windows at all — no `csh`/`tcsh`
  interpreter exists for native Windows; `--topo-mode-ab` (py mode0 vs
  py mode1) is the documented substitute. The C-oracle ground truth
  can only ever come from a POSIX run.
- Only RS2_SLC_Hawaii exercised; the other 20 cases, `bin_py/tests/`
  as a suite on Windows, and `tests/test_install.py` coverage for
  `conda-windows-full` (that script is POSIX-only throughout) are all
  open.
- `distribute_gmtsar_windows.py` (self-contained user bundle): PROVEN
  2026-07-23 (v2.10.3). Root cause of the earlier 27/38 verify failure
  was export FORWARDERS — conda-forge's win-64 libblas/liblapack shims
  forward to mkl_rt.N.dll, invisible to any import-table walk; fixed by
  walking forwarders (`_pe_forwarder_targets`, stdlib PE parse), pinning
  the openblas BLAS variant (`WINDOWS_CONDA_BOOTSTRAP_PACKAGES`), and a
  fail-loud MKL guard. Four more bundle-smoke-found fixes: bundle the
  REAL `usr\bin\bash.exe` (Git's `bin\bash.exe` is a launcher stub),
  launcher PATH gains `pyenv\Library\bin` (the `gmt.exe` CLI lives
  there), `GMT_SHAREDIR` pinned (the gmt.dll copy has the build env's
  share path baked in), and the `gmtsar/python/{utils,bin_py}` tree
  bundled (the `$GMTSAR` import fallback needs it). Evidence: 3-layer
  isolated-PATH verify passes (38/38 exes, bundled python imports,
  bundled bash), AND a full RS2 p2p run from the bundle alone —
  no conda, no Git for Windows in the environment — completed with
  `phasefilt.grd` **bit-identical** (complex-rms 0.0) to the clean-room
  sweep's mode0 reference. Remaining caveat: all runs were on the dev
  host; a physically different bare machine hasn't executed the bundle
  yet. v2.11.0 adds the license-collation step (`do_write_licenses`:
  THIRD_PARTY_NOTICES.md from the env's conda-meta, GMTSAR GPL-3 text,
  Git-for-Windows license, AGPL/ghostscript callout) and publishes the
  zip as a GitHub release asset.

## Explored 2026-07-23: full conda toolchain isolation for `install.py --system conda`

Today's `--system conda` deliberately keeps the SYSTEM's own compiler
chain (gfortran, g++, make, autoconf, csh, ghostscript) rather than
provisioning it via conda — see `do_conda_setup`'s docstring in
`install.py`. User asked whether full isolation (conda providing the
compiler too, nothing system-level required) is actually possible.

**Real answer: yes, confirmed by an actual clean-room build.** Fresh
`git clone`, a genuinely new conda env built with `micromamba` (classic
`conda`'s solver hung 28+ min unsolved on the same package set — a real,
separate finding: this host's conda is old, 4.14.0, pre-libmamba-solver;
switch to `micromamba`/`conda-libmamba-solver` for any future from-conda
bootstrap) from `gfortran_linux-64`, `gxx_linux-64`, `make`, `autoconf`,
`ghostscript`, `tcsh`, plus the existing `CONDA_FORGE_BOOTSTRAP_PACKAGES`
(`gmt=6.4`, `gshhg-gmt`, `dcw-gmt`, `flex`, `hdf5=1.12.*`, `libtiff`,
`liblapack`). Real binaries (`esarp`, `xcorr`, `phasefilt`, ...) built,
linked, and ran correctly — `ldd` showed zero missing shared libraries.

Two real things needed beyond just installing packages:

1. **conda-forge ships no `csh` package**, only `tcsh` — Debian/Ubuntu's
   `csh` is itself just a `tcsh` wrapper. A `csh -> tcsh` symlink inside
   the env's `bin/` is the fix; confirmed sufficient for what GMTSAR's
   Python framework actually needs (per project direction, a real `csh`
   package isn't required, only that csh invocations work).
2. **A genuine GMTSAR source bug, found here for the first time**:
   `gmtsar/fitoffset.c` calls `strlcpy()` with no include/declaration
   anywhere. Implicit-declaration is only a *warning* on GCC < 14 (the
   system's Ubuntu GCC 11.4.0, which today's `--system conda` uses) but
   a **hard error** on GCC 14+ (conda-forge's `gxx_linux-64` is 15.2.0 —
   GCC 14 promoted implicit function declarations to an error by default
   as part of C23 alignment). This is NOT conda-specific — it will also
   break `--system ubuntu` on any host with GCC 14+ (Ubuntu 24.10+,
   Fedora 40+, Arch already ship it). Fix (`strlcpy` -> `snprintf`,
   identical behavior for the fixed short literals involved) is staged
   at `gmtsar/python/c_fixes/fitoffset.c` — NOT applied to the real
   `gmtsar/gmtsar/fitoffset.c` yet (outside `gmtsar/python/`, this
   repo's "everything else stays untouched for clean upstream merges"
   rule) — apply manually or via a proper upstream PR when ready.

`install.py`'s existing `patch_config_mk()` (TIFF/HDF5/GMT path fixup +
`-Wl,-z,muldefs` for GCC 10+'s `-fno-common` default) already handles
the rest correctly once the env is genuinely activated — no new code
needed there, it was just easy to miss applying by hand during manual
clean-room testing (cost real debugging time here).

**Since wired into `install.py` as a real mode**: `--system
conda-linux-full` (v2.9.0), using real env activation and the
target-triplet compiler names (`x86_64-conda-linux-gnu-{cc,c++,gfortran}`),
not plain `gcc`/`g++`/`gfortran` — see `do_conda_setup`'s docstring.

Also landed independently of this exploration: `install.py` now fails
fast with a clear message if `gfortran`/`g++`/`make`/`autoconf`/`csh`/
`ghostscript` are missing under today's `--system conda`, instead of
surfacing as a cryptic `autoconf`/`make` error deep in the build
(`_check_system_build_tools()`, commit `8c169eb`).

## Fixed 2026-07-13: `write_gmt_grd` broke GMT's symlink-follow semantics

Found by a real full 21-case regression sweep (`ALOS_haiti` FAIL:
`phasefilt_mask_ll.png` py 2190×2180 vs csh 2090×2150 — a genuine
100+px, data-content divergence, not a synthetic edge case). Root
cause: `gmtsar/csh/snaphu.csh:41,52` aliases `phase_patch.grd ->
phasefilt.grd` via symlink, then writes `gmt grdmath ... = phase_patch.grd`
— GMT's C netCDF writer follows the symlink and mutates the *target*
file in place (verified directly against the real `gmt` binary).
`utils/gmt_grd_io.py`'s `write_gmt_grd` (the writer behind
`GMTSAR_GRDMATH_PY`, default ON since commit `6814636`, 2026-06-18 —
**not** related to any of today's changes) instead did
`os.remove(grd_path)` before writing, which on a symlink deletes only
the symlink, leaving the target's data untouched. `snaphu.py`'s
landmask-masking step silently never reached `phasefilt.grd`, so its
NaN footprint diverged from the C reference, and that divergence
propagated downstream into `proj_ra2ll`'s data-driven `-R` region
computation — a completely different-looking symptom (pixel dimension
mismatch) three stages removed from the actual bug.

**Fixed**: `write_gmt_grd` now resolves symlinks (`os.path.realpath`)
before removing/writing, mirroring GMT's own behavior. Regression test
added: `bin_py/tests/test_gmt_grd_io.py::TestSymlinkAliasedWrite` (3
tests, including a C-parity test against the real `gmt grdmath`
binary — ground truth, not assumption). Validated via real-data replay
of the ALOS_haiti sweep artifacts: fixed NaN count matches the csh
reference to 1 pixel, and the geocoded region boundary
(`x_min`) moved from 286.9875 (buggy) to 287.033333333, an exact match.
Found and fixed via Mira (`mira-volkov`, agent
`a13485cfdb69e1d4c`), isolated worktree, no defaults flipped.
**Not yet re-validated on a fresh full `ALOS_haiti` sweep run** —
that's the next real-world confirmation step.

## Known bug, not yet fixed

- **`proj_ra2ll_fast`'s NaN mask boundary drifts by 1 pixel column vs.
  the `proj_ra2ll` subprocess, on ~8 pixels out of 1.29M (0.0006%),
  found 2026-07-13 by `bin_py/tests/test_proj_ra2ll_fast.py::
  TestProjRa2llFastVsSubprocess::test_all_files_bit_exact` (a full
  `bin_py/tests/` run, not touched by this session's changes — pre-
  existing since at least v2.5.4, `ccb516f`). All 8 pixels sit at the
  edge of the valid-data footprint (e.g. `(985,235)`: ref=0.846,
  fast=NaN; `(985,236)`: ref=NaN, fast=0.846 — a single-column boundary
  shift, not a value error). Same class of issue as the documented
  proj_ra2ll region-rounding divergence (west-edge cell-count mismatch
  on some TOPS scenes). Negligible in magnitude — explains why the real
  21-case sweep (which uses this exact `geocode` -> `proj_ra2ll_fast`
  path with a shared cache, same as the test) still passes SSIM/RMS
  thresholds cleanly; not chased further this session since it's
  unrelated to any of today's changes and doesn't move any real
  pass/fail outcome. Worth a real fix if the boundary starts mattering
  for a coverage-sensitive case.
- **`utils/tkGUI.gmtsar:86,97`**: `self.gmtsarPath` silently defaults to
  the literal string `'python'` when `p2p_processing` isn't already on
  `$PATH` at GUI launch time, and that value gets prepended into
  `os.environ['PATH']` unconditionally — a silent fallback (violates the
  project's no-silent-fallback discipline). If a user launches the GUI
  from a shell without `$GMTSAR/bin` on PATH, every Config/p2p_processing
  button click fails with an unhelpful subprocess error. Found 2026-07-12
  during a live GUI verification pass (not synthetic — reproduced by
  launching without the PATH export). Cheap fix: fail loud (raise/log a
  clear error) instead of silently substituting a garbage path.
- **`install.sh --python`'s `pip install --upgrade -r requirements.txt`
  is unsafe against a live/shared conda env — incident, found AND
  recovered 2026-07-13.** During a from-scratch new-user onboarding
  test, running `install.sh --conda --python --build` against the same
  `gmtsar` conda env that other processes had open (background test
  sweeps using numba-JIT kernels) caused a partial package upgrade —
  `llvmlite` got bumped to an incompatible version while `numba` didn't
  finish reinstalling (NFS "device or resource busy" mid-swap), breaking
  numba JIT compilation for every kernel in the env. This correctly
  crashed one in-flight sweep (`ALOS_haiti`) — a real, honestly-reported
  failure caused by env fallout, not a code bug; it was not chased as
  one. **Recovered** with a targeted, minimal fix once no other process
  had the env open: `pip install 'numba==0.65.1'` (no `--upgrade`, no
  blanket `-r requirements.txt`), which let pip's resolver pull the one
  correct matching `llvmlite` (0.47.0, satisfying numba 0.65.1's
  `<0.48,>=0.47.0dev0` constraint) without touching any other package.
  Verified via `bin_py/tests/test_gmt_blockmean_py.py` +
  `test_vector.py` (40/40 pass) and a fresh `ALOS_haiti` re-run.
  **Root-cause fix still open**: `install.sh --python` itself still uses
  `--upgrade`, which can repeat this exact failure mode against any
  live/shared env. Fix candidates: drop `--upgrade` (only install
  missing packages, don't touch already-satisfied ones), or add an
  explicit warning/check that the target env has no other attached
  processes before installing.

Living roadmap. Read this before re-deriving "what's left to port" from
scratch — this survey (2026-07, HEAD v2.5.6) already did that work and
cross-checked it against the actual code, not just prior release notes
(several of which turned out to disagree with each other and with the
current code — see the surface entry below for the cautionary tale).

**Governing principle**: a module stays C because a Python port is
judged unlikely to beat it (measured, or reasoned from its nature — e.g.
I/O-bound format parsing), not because "it already works so we didn't
try." Every entry below states which is true.

## Wiring-status ledger (project_rules.md Rule 13)

"Ported" and "wired ON by default" are different states. Every module
below is tagged with exactly one:

- **[1-ON]** wired ON by default, both gates passed and reviewed.
- **[2-OFF-pending]** ported, parity proven, gate-2 evidence exists
  (win or tie) — not yet promoted, pending a full-sweep review.
- **[3-OFF-lost]** ported, parity proven, gate-2 **failed** — a real,
  measured loss, correctly left off. Not a gap.
- **[4-partial]** ported on a subset only, no dispatcher/call site wired.
- **[5-none]** never attempted — split into worth-it / not-worth-it below.

| Module | State | Evidence | Dispatcher |
|---|---|---|---|
| `xcorr_py` | [1-ON] | ~30x faster (2026-07-12); **flagged 2026-07-13 for re-check under a quiet system, see Rule 12c and "Tried, kept on C" below** — real pipeline's own C-binary timer shows a much smaller gap on RS2 | `p2p_stages.py`, unconditional |
| `resamp_py` | [1-ON] | ~1.3x faster, byte-identical (re-wired 2026-07-12, was OFF-lost as v2) | `p2p_stages.py`, unconditional |
| `SAT_llt2rat_py_v2` | [1-ON] | +7.6% vs v1, ties C, no NFS instability (verified 2026-07-12) | `install.sh` symlink, unconditional |
| `gmt_surface_py` | [1-ON, correctness only] | C 269s vs py 412s — C faster; wired for bit-parity, not speed | `dem2topo_ra`/`align_tops`/`proj_ll2ra`/`tide_correction` |
| `gmt_grdmath_py` | [1-ON, selective] | 14.2x per-call (isolated MUL sites only) | 16 sites, see release_notes_v2.5.0 |
| `gmt_grdcut_py` | [1-ON] | 1.2-4.2x depending on call site | 19 sites |
| `gmt_grdsample_py` | [1-ON] | parity per-call; 1.7x in warm multi-call reuse only | `grdsample_wrapper.py` |
| `phasediff_py`, `phasefilt_py`, `gmt_grdfill_py`, `align_tops`, `make_los_py` | [1-ON, audit gap] | correctness evidence only, **no isolated gate-2 timing exists** | various, see "Tried, kept on C" below |
| `make_slc_s1a_py` | [1-ON] | +1.4-1.8x, byte-identical; confirmed end-to-end on real S1A_SLC_TOPS_Greece sweep (10/10 SUCCESS, 2026-07-13) | `pre_proc`, `GMTSAR_S1A_PREPROC_PY=1` |
| `make_slc_nsr_py` | [1-ON] | +19x, byte-identical; confirmed end-to-end on real NISAR_Ethiopia sweep (6/6 SUCCESS, csh 431s->py 152s, 2026-07-13) — found+fixed a real `_get_config` quote-stripping bug along the way, see below | `pre_proc_nsr`, `GMTSAR_NSR_PREPROC_PY=1` |
| `gmt_blockmean_py` | [1-ON] | +3.7-19.3x, tolerance-equal (not byte-identical, see below); low-risk flip since only topo_interp_mode=1 (opt-in per-case, not the default) exercises it | `dem2topo_ra`, `GMTSAR_BLOCKMEAN_PY=1` |
| `make_slc_rs2_py` | [1-ON, Rule 13a] | ~1.3x slower individually; wired anyway (deployment simplicity, pre_proc ~7.8% of total time); confirmed end-to-end (RS2_SLC_Hawaii 6/6 SUCCESS, 1.96x case-level, 2026-07-13) | `pre_proc`, `GMTSAR_RS2_PREPROC_PY=1` |
| `make_slc_tsx_py` | [1-ON, Rule 13a] | slower individually (numpy import tax); wired anyway; confirmed end-to-end (TSX_SLC_Hawaii 6/6 SUCCESS, 1.19x case-level, 2026-07-13) | `pre_proc`/`gmtsar_lib.py`, `GMTSAR_TSX_PREPROC_PY=1` |
| `make_slc_csk_py` | [1-ON, Rule 13a] | ~1.3-2x slower individually; wired anyway; confirmed end-to-end (CSK_SLC_Italy 6/6 SUCCESS, 1.04x case-level, 2026-07-13) | `pre_proc`, `GMTSAR_CSK_MAKE_SLC_PY=1` |
| `make_slc_csk2_py` | [3-OFF-lost] | ~4-5x slower, byte-identical | `pre_proc`, `GMTSAR_CSK_PREPROC_PY=0` |
| `gmt_triangulate_py` | [3-OFF-lost] | 1.4-9x slower (Qhull vs GMT's linked Shewchuk Triangle) | `dem2topo_ra`, `GMTSAR_TRIANGULATE_PY=0` |
| `ALOS_pre_process_py` | [4-partial] | IMG-parsing subset byte-identical, +2.1x — LED/orbit/Doppler not ported | none — parity is partial |
| `SAT_llt2rat_py` (v1) | removed (v2.7.1 cleanup) | byte-identical, but v2 wins on speed+stability | `bin_py/SAT_llt2rat_py` (v2, live baseline) |
| `resamp_py_v2` | removed (v2.7.1 cleanup) | unstable NFS/numba cache, only tied with C at best | `bin_py/resamp_py` (v1, live baseline) |
| `SAT_look` | [5-none] | still C, `calc_look_vector` calls it directly | n/a |
| `iono_gauss` | ported, opt-in correctly | fails gate 1 by design (2% divergence allowed) | `GMTSAR_IONO_GAUSS_PY` unset |
| `gmt triangulate`(via triangulate_py, see above), `grdedit`, `trend2d`, `grdlandmask`, ~60 other `gmt` subcommands | [5-none] | see "Never attempted, not worth it" below | n/a |
| SAR preprocessors not yet attempted (`make_slc_gf3/lt1`, `ENVI_preproc`, `ERS_preproc`, `calc_dop_orb`, `extend_orbit`, `update_PRM`) | [5-none] | no cached test fixture, or disproportionate complexity | n/a |
| `esarp.c` (real SAR focusing DSP) | [5-none, highest-leverage if revisited] | never scoped — see "Deferred by design" below | n/a |

## Done

- 1:1 utility coverage of the legacy csh codebase (every csh script has a
  Python counterpart), merged upstream via PR #1114.
- 13 compute-kernel dispatchers wired on by default at their primary call
  sites: cross-correlation (`xcorr_py`), phase difference (`phasediff_py`,
  baseline ≤1000m only — longer baselines fall back to C), resampling
  (`resamp_py`), `SAT_llt2rat` (unconditional, no C fallback), block median
  (`gmt_blockmedian_py`), phase filter (`phasefilt_py`), grdmath
  (`gmt_grdmath_py`, selective — see below), grdsample, grdcut, grdfill,
  align_tops, make_los, iono (the grdmath/grdfilter/surface subprocess
  chain only — see corrections below).
- **Corrections from a 2026-07-12 audit** (do not repeat these errors):
  `SAT_look` is **still C** — `utils/calc_look_vector` calls the C binary
  directly, unconditionally; no `SAT_look_py` exists. `iono_gauss` (the
  scipy.ndimage Gaussian substitution, distinct from the iono grdmath
  chain above) is **opt-in only** (`GMTSAR_IONO_GAUSS_PY` unset by
  default) — correctly so, its own test asserts up to 2% divergence from
  C, so it fails gate 1 (bit-identical) by design and must stay opt-in.
  `merge_tops` does not exist as a file/dispatcher; the real merge step is
  `merge_unwrap_geocode_tops`, whose sub-calls (grdmath/grdsample/grdcut)
  are already covered above.
- **Gate-2 (speed) audit gap**: of the 13 kernels above, only
  `gmt_blockmedian_py` (~10% faster, single-site number), `gmt_grdmath_py`
  (14.2x per-call on isolated MUL sites), `gmt_grdcut_py` (1.2-4.2x
  depending on call site), and `gmt_grdsample_py` (parity per-invocation,
  1.7x in warm multi-call reuse) have **any** isolated timing evidence.
  `phasediff_py`, `phasefilt_py`, `gmt_grdfill_py`, `align_tops`,
  `make_los_py` are wired on by **correctness evidence only** — no
  standalone C-vs-Python timing exists yet. None show evidence of
  *failing* gate 2 (unlike `resamp_py`, below), but "no evidence of
  failing" is not the same as "passes" — this is an honest gap, not a
  verified pass.
- `topo_interp_mode=1` (triangulation fast-path for `dem2topo_ra`):
  16/21 cases PASS, 2.04x aggregate speedup, v2.5.6 fixed a real
  masked-cell/`phasediff`-segfault bug. Opt-in, not default — see the
  talk deck (`slides/20260722_python_framework_gui/`) for the honestly
  reported accuracy tradeoff on the 5 non-passing cases.

## Tried, kept on C — documented, not a gap

- **`resamp_py` / `xcorr_py`, resolved 2026-07-12, `xcorr_py` re-flagged
  2026-07-13** (fresh, isolated, single-core-pinned, real RS2_SLC_Hawaii
  data, parity-checked byte-identical to C for both): `xcorr_py` is
  genuinely faster — C's `xcorr.c` re-builds a GMT FFT plan on every one
  of 1000 calls (91% CPU but 409s of *system* time out of 651s user —
  plan/malloc churn, not compute), a real, reproducible architectural
  difference. **But the exact ~30x figure is not yet trustworthy as a
  clean number**: a 2026-07-13 re-measurement under `load average: 21`
  (contended by two orphaned processes from an earlier, already-
  completed Mira agent that never got cleaned up, plus another user's
  job) gave C `xcorr` 1054s — while the SAME C binary's own internal
  timer, from a real pipeline sweep run minutes earlier on the identical
  case/parameters, printed `elapsed time: 121.5s`. That's a >8x
  discrepancy on the C side alone, meaning both the original 2026-07-12
  measurement and the 2026-07-13 re-check may be contaminated by system
  load, not a clean single-thread number. Per Rule 12c: **a from-scratch
  re-measurement under a quiet system (check `uptime` first) is needed
  before citing a specific multiplier again.** What's solid: the
  architectural reason (FFT plan rebuild per call) and the direction
  (faster) — not yet the exact number.
  This was a split story at first: `bin/resamp_py` had been symlinked to
  a since-archived alternate implementation (the de facto wired default
  at the time, contradicting the old rc2 note which had benchmarked the
  unwired plain `resamp_py`). That alternate's timing was **unstable
  (10-58s)** because its numba on-disk JIT cache defaulted to
  `bin_py/__pycache__`, which lives on NFS — synchronous NFS stat/open
  round-trips during cache validation. Pointing `NUMBA_CACHE_DIR` at
  local disk stabilized it to ~11-12s, roughly **tied** with C
  (10.9-13.3s) — not a clear win. Plain `resamp_py` was the actually-faster
  variant (~1.3x, byte-identical) and wasn't what was deployed.
  **Fixed 2026-07-12**: `install.sh` and the live `bin/resamp_py` symlink
  now point at the single production `resamp_py` (no version suffix —
  production code shouldn't carry one). `resamp_py` can now be cited as
  a consistent ~1.3x speedup, byte-identical to C. The old alternate's
  NFS-numba-cache instability is no longer reachable via the default
  wiring; it lived at `bin_py/archive/resamp_py_v2` for reference until
  the v2.7.1 cleanup removed it (recoverable from git history at commit
  `445623e` or earlier if ever needed — see `docs/release_notes/
  release_notes_v2.7.0.md` and earlier for the full incident writeup).
  `SAT_llt2rat_py` v1 was removed the same way, same release.
- **`gmt surface` (biharmonic spline fit)**: a bit-faithful numba/Cython
  port (`gmt_surface_py`) exists and is wired ON by default at most call
  sites (`dem2topo_ra`, `align_tops`, `proj_ll2ra`, `tide_correction`) —
  **for correctness/bit-parity, not speed**. Measured (v2.5.5): C 269s vs.
  Python 412s single-threaded — C is faster. Two parallelization attempts
  (red-black SOR, domain-decomposition prototypes in `docs/experiments/`)
  both failed: the kernel is memory-bandwidth-bound, not compute-bound, so
  more threads don't help. This is the single clearest "we tried, we
  measured, we couldn't beat it" case in the whole framework.
  - **Caution for future readers**: earlier release notes (v2.4.0) and an
    even-earlier session memory each stated a *different* reason for any
    non-default surface behavior (one claimed near-parity speed, one
    claimed a 0.46m accuracy divergence at CSK scale). Neither matches the
    current code or the later, more careful v2.5.5 measurement. Always
    verify against the current code (`grep GMTSAR_SURFACE_INPROC utils/`)
    and the most recent release note, not the first one you find.
  - **Narrower, separate exception**: `proj_ra2ll`'s raln/ralt construction
    uses C surface by default via its own gate (`GMTSAR_PROJ_SURFACE_PY`,
    default OFF) — a real, different, already-fixed bug (v2.5.4): the
    Python port's ~1e-5° edge roundoff shifted the geocoded region by a
    full coarse-lattice cell on `S1A_SLC_TOPS_Greece`/`TOPS_LA`. Do not
    conflate this with the general surface-speed story above.
- **`snaphu` (phase unwrapping)**: a full numba/Cython solver port exists
  (`bin_py/snaphu_py/`) but is not production-ready — `docs/dev_notes/
  NOTES_SNAPHU_FIX.md` documents specific unresolved bugs (a min-cost-flow
  pred-chain cycle hang on 30x30 synthetic input, an 8x10 numba-only
  infinite hang, a result divergence from the scalar oracle on some 5x7
  seeds). Never reached real data — synthetic tests fail first. The
  default Python path (`utils/snaphu.py`) does I/O/staging only; the
  actual unwrap still calls the C `snaphu` binary. Low priority to unblock
  regardless: snaphu is ~0.3% of pipeline wall-time.

## Attempted 2026-07-12: gmt_triangulate_py — the predicted win that wasn't

Ported (`utils/gmt_triangulate_py.py`, `scipy.spatial.Delaunay`/Qhull +
barycentric interpolation), wired at both `dem2topo_ra` call sites behind
`GMTSAR_TRIANGULATE_PY`, default OFF. This was the one candidate on the
list flagged as "genuine compute, most likely real win" — turned out to
be the opposite.

**Parity**: pass on typical scale (RS2_SLC_Hawaii, 964,812 pts — bit-
identical, 0 mismatches). One documented gap at large scale
(ALOS4_Pinon, 6.16M pts): 10 of 29.3M grid nodes diverge (max diff 12.2),
traced to near-degenerate/near-cocircular point quads where Qhull and
GMT's linked Shewchuk Triangle library pick a different diagonal — a
genuine, rare (~3.4e-7 of nodes) algorithmic tie-break, not roundoff.

**Speed: fails gate 2**, consistently, 1.4-9x **slower**. Root cause:
`scipy.spatial.Delaunay`'s build step alone is ~9.4-9.9s, an opaque Qhull
C call with no numpy vectorization angle. Tried qhull_options tuning (no
improvement) and `matplotlib.tri.Triangulation` (6.9s, still ~3x slower).
GMT's C reference already uses the field-optimal library for this exact
operation — general-purpose Qhull has no answer for it. Wired but kept
OFF; only a direct C-extension binding to Shewchuk's Triangle (or GMT's
own routine) could plausibly close this, and that needs explicit
sign-off before attempting.

**Lesson**: "genuine compute" was the wrong reason to expect a win here —
the C reference wasn't hand-rolled or naive, it was already using the
best-in-class library. The earlier framing conflated "compute-heavy" with
"beatable"; they're not the same thing.

## Attempted 2026-07-12: gmt_blockmean_py — confirmed the predicted cheap win

Ported (`utils/gmt_blockmean_py.py`), wired at both `topo_interp_mode=1`
call sites in `dem2topo_ra`, gated by `GMTSAR_BLOCKMEAN_PY` (default OFF
pending a full sweep). Reused the `gmt_blockmedian_py` bin-partition
scaffold; mean reduction needs no per-bin sort, so it's simpler *and*
faster than blockmedian's own kernel — no Numba kernel needed, pure numpy
`reduceat`.

**Correction to the original prediction**: byte-identity is **not**
achievable (unlike blockmedian) — GMT's internal float64 summation order
isn't guaranteed to match numpy's, confirmed empirically. Uses the
project's documented doubles tolerance instead (`atol=1e-9`,
project_rules.md Rule 7 Phase C): real-data max abs diff 4.5e-12
(RS2_SLC_Hawaii) to 7.3e-12 (ALOS_haiti), and the **downstream
`topo_ra.grd` is byte-identical end-to-end** — the roundoff is fully
absorbed by the subsequent `surface`/`grdfill` fit, so this is a
non-issue in practice.

**Timing**: 19.3x faster at ALOS_haiti scale (906k rows, 2.28s→0.12s),
3.7x faster at RS2_SLC_Hawaii scale (965k rows, 0.29s→0.08s). Both gates
pass. Next step before flipping default ON: a full sweep across the
known-clean mode=1 PASS cases (see `bin_py/tests/test_gmt_blockmean_py.py`
docstring for the list) — 4 mode=1 cases have a pre-existing, unrelated
mode=0-vs-1 divergence not touched by this port.

## Never attempted, not worth it

| Command | Where | Why not |
|---|---|---|
| `gmt grdedit` | `utils/geocode` (10x), `utils/filter` (1x) | Pure header-metadata rewrite, ~ms each — no pixel compute to gain. |
| `gmt trend2d` | `utils/fitoffset.py:105,119-120` | Trivial 2D fit, <=6 coefficients, negligible wall-time. |
| `gmt grdlandmask` | `utils/landmask:58` | One-shot per case; needs the GSHHG coastline database — high effort for one call. |
| `psconvert`, `grdimage`, `makecpt`, `psscale`, `grdgradient`, etc. | figure-rendering call sites across `p2p_stages.py`, `snaphu.py`, `stack`, `grd2kml`, `grd2geotiff` | Final PNG/PDF output only — doesn't gate any numerical product. |
| ~60 other `gmt` subcommands (`grdinfo`, `grd2xyz`, `xyz2grd`, `gmtconvert`, `grdtrack`, `gmtinfo`, `project`, ...) | throughout `utils/` | Grid I/O / projection / metadata — see `docs/release_notes_v2.4.0.md` "Scope & dependencies" for the full accounting. GMT remains a hard runtime+build dependency; this is not a gap to close, it's the architecture. |

## Attempted 2026-07-12: SAR sensor preprocessors, tested empirically

The "deferred by design" judgment below was speculative until 2026-07-12,
when it was actually tested: parallel Mira ports of
`make_slc_s1a/csk/csk2/tsx/rs2/nsr` and `ALOS_pre_process`, each validated
for bit-parity against the real C binary on real cached test data (Rule 7),
each timed honestly. Preprocessing is **~7.8% of total case wall time**
(profiled sum across the 21-case sweep: `dem2topo_ra` 78.8%, `pre_proc`
7.8%, `merge_unwrap_geocode_tops` 5.6%, `geocode` 2.8%, `intf` 1.9%,
`resamp_py` 1.7%, `xcorr_py` 1.0%, `snaphu` 0.3%) — real but not where the
budget is, so a modest per-sensor slowdown is an acceptable tradeoff for
having a tested, bit-faithful Python alternative on record.

Results (parity always checked on real data, not synthetic — see
`bin_py/tests/test_make_slc_*_py.py` for each):

| Sensor | Parity | Speed vs C | Wired default |
|---|---|---|---|
| `make_slc_s1a` | PASS, byte-identical | **1.4-1.8x faster** (memmap bulk read replaces per-scanline TIFF calls) | `GMTSAR_S1A_PREPROC_PY`, OFF |
| `ALOS_pre_process` | PASS on the IMG-parsing subset only — LED/orbit/Doppler NOT ported (real ~2000-line transitive C closure, multi-day scope) | ~2.1x faster on the ported subset | not wired — parity is partial, no dispatcher created |
| `make_slc_rs2` | PASS, byte-identical | ~1.3x **slower** (I/O-bound, numpy overhead) | `GMTSAR_RS2_PREPROC_PY`, OFF |
| `make_slc_tsx` | PASS, byte-identical | ~on par to slower for one-shot calls (numpy import tax ~2.5-3s dominates) | `GMTSAR_TSX_PREPROC_PY`, OFF |
| `make_slc_nsr` | PASS, byte-identical (real 14GB NISAR_Ethiopia fixture, both freq modes) | **~19x faster** — h5py sliced reads (only the needed region) vs C mallocing the whole ~11GB array + per-pixel scalar cast loop | `GMTSAR_NSR_PREPROC_PY`, OFF pending review |
| `make_slc_csk2` | PASS, byte-identical (CSG-format fixture built via HDF5 hard-link onto real CSK_SLC_Italy pixel data — no real CSG product exists in the repo, disclosed in module/test docstrings) | ~4-5x **slower**, even after 2 optimization rounds (54s→21s) | dispatcher ready, no upstream caller wired (no CSG case exists yet) |
| `make_slc_csk` | PASS, byte-identical (3 real CSK_SLC_Italy SCS_B acquisitions incl. a 1.9GB SLC) | ~1.3-2x **slower** — I/O-bound HDF5 chunked reads dominate both sides | `GMTSAR_CSK_MAKE_SLC_PY`, OFF |

**All 7 planned preprocessor ports are now complete** (S1A, ALOS-partial,
RS2, TSX, NSR, CSK2, CSK). Final tally: 2 real wins (S1A 1.4-1.8x, NSR
19x), 1 partial-scope win (ALOS, LED/orbit not ported), 4 honest losses
(RS2, TSX, CSK2, CSK — all I/O-bound, all correctly wired OFF). Confirms
the empirical pattern: mechanical porting is genuinely easy, speed is a
coin flip on I/O-bound work, and every single port caught at least one
non-obvious verbatim-arithmetic or data-format trap that a synthetic-only
test would have missed (see the `str2double`/CSK1-vs-CSG/pop_led_hdf5
notes in each agent's own report, not repeated here).

Common non-obvious trap found in **every** port so far: each sensor's C
code parses XML/ASCII header fields with a hand-rolled digit-by-digit
`str2double` (not `strtod`/`float()`) — using Python's `float()` instead
silently diverges in the last ULP on real values. All ports above reproduce
`str2double`/`cat_nums`/date-parsing verbatim rather than substituting the
"obviously equivalent" library call. This is the real cost behind "easy to
port": the mechanical transcription is a few hours; catching this class of
trap is what actually takes the time.

**Verdict so far**: mixed, exactly as expected for I/O-bound code — S1A
wins, ALOS partially wins, RS2/TSX lose narrowly. None are wired on by
default pending review; all are honestly documented, tested alternatives.
Original speculative framing (below) is superseded by this table for the
4 sensors above — kept for the remaining un-tested ones.

- **SAR sensor preprocessors, remaining untested** (`make_slc_gf3/lt1`,
  `calc_dop_orb`, `extend_orbit`, `update_PRM`) —
  real, confirmed-unported C/Fortran source under `preproc/*/src*/`
  (233-407 lines each). `make_slc_gf3`/`lt1` excluded from the 2026-07-12
  round: no real regression-test tarball cached in `tests/cases.py`, so
  bit-parity validation per Rule 7a isn't possible yet. `ENVI_preproc` and
  `ERS_preproc` also excluded: ENVI vendors an entire third-party
  `epr_api-2.3` library, ERS has multiple format variants — both
  significantly more complex than the tested set, deferred to separate
  future scoping rather than assumed equally "easy."
- **`esarp.c` — scoped 2026-07-13, real range-Doppler SAR focuser, not a
  quick win.** The actual focusing math (range/azimuth compression) lives
  in `gmtsar/gmtsar/esarp.c` plus 10 linked files (~1150 total C lines:
  `rng_ref.c`, `rng_cmp.c`, `trans_col.c`, `rmpatch.c`, `acpatch.c`,
  `aastretch.c`, `shift.c`, `radopp.c`, `fft_bins.c`, `intp_coef.c`,
  `spline.c`), sharing ~30 PRM-derived globals via `soi.h` (no clean
  function signatures). Full findings:
  - **FFT**: GMT's own `GMT_FFT_1D()` API, runtime-dispatched inside
    libgmt — on this machine (`ldd bin/esarp`), that resolves to
    single-precision FFTW3 + threads. The exact backend is an external
    GMT-build detail, not fixed by this repo — any future port's "bit-
    faithful" oracle is only as stable as the linked GMT build; pin and
    document the GMT version before treating output as ground truth.
  - **Structure**: almost entirely per-line/per-column, not batched — one
    1-D FFT per range line (`rng_cmp.c`), one per range-bin column
    (`trans_col.c`), one forward+inverse pair per range bin in azimuth
    compression (`acpatch.c`). This is exactly a textbook batched-FFT
    vectorization case (`scipy.fft.fft(..., axis=..., workers=-1)`) —
    genuinely promising, 50-100x plausible, but batched vs. per-line FFTW3
    calls are different call sequences and parity must be proven
    empirically, not assumed.
  - **Algorithm**: a real range-Doppler focuser with range cell migration
    correction (`rmpatch.c`, 8-point sinc resampling — not
    `scipy.signal.resample`), range-varying azimuth matched filtering with
    a half-spectrum-split phase treatment (`acpatch.c`), and an optional
    azimuth stretch using a custom 1970-Goddard-algorithm cubic spline
    (`spline.c`) — explicitly NOT `scipy.interpolate.CubicSpline`'s
    boundary conditions. `spline.c`'s own header admits an *unexplained*
    Fortran-vs-C divergence at extrapolation boundaries, never resolved —
    a live known-quirk any port must get explicit sign-off on reproducing.
  - **Reference literature**: none in-tree (unlike `gmt_surface_py`, which
    had a citable Smith & Wessel 1990 paper). Sourced "from Howard Zebker
    ... Stanford interferometry package" (`esarp.c:7-8`) with ad hoc
    1996-2011 modifications layered on — correctness must be inferred by
    reading the C line-by-line, high risk of library-name-alike
    substitution (e.g. reaching for `scipy.signal.resample` where the C
    does something bespoke) on the RCMC and azimuth-compression stages.
  - **Test data**: already on disk, no new download needed —
    `work/csh_test/ALOS_Baja_EQ/raw/*.raw` + `.PRM` (esarp's exact input
    pair, 747MB), with a regenerable C oracle (`esarp` binary present,
    single CLI call, well under a minute to rerun fresh — existing `.SLC`
    outputs there are stale, per Rule 9, and must be regenerated, not
    reused as-is).
  - **Effort**: calibrated against today's 7-preprocessor-in-one-session
    baseline, this is NOT a one-session job — realistically **1-2 weeks**
    end-to-end (3-5x a preprocessor's effort), with RCMC and azimuth
    compression individually harder than any of the 7 preprocessors
    combined, and exactly the "vectorize a branch-dependent algorithm"
    trap Rule 7 warns about.
  - **Verdict**: still worth doing eventually — the batched-FFT case is
    real and test-data logistics are solved — but it needs to be staffed
    as a dedicated 1-2 week project with explicit sign-off on the
    `spline.c` extrapolation question and a pinned GMT/FFTW version for
    the oracle, not slotted in as "the next quick preprocessor-style
    port." The old "highest-leverage if focusing speed is ever
    prioritized" framing undersold both the difficulty and the specific
    two-checkpoint risk.

## Open questions carried over from PLAN.md (2026-07-13)

`PLAN.md` (the pre-2026-05-14 roadmap this file supersedes — see below)
had every Phase 1/2/4 utility it planned confirmed already shipped
(`baseline_table`, `make_dem`, `select_pairs`, `pre_proc_batch`,
`align_batch`, `intf_batch`, `batch_processing`, `unwrap_parallel`,
`prep_sbas`, `stack`, `stack_corr`, `stack_coherence_mask`,
`extract_one_time_series` all exist in `utils/`) — but 3 genuinely open
questions from its §8 never got answered and aren't tracked anywhere
else:

- **SBAS test fixture**: no multi-pair time-series tarball is in the
  regression sweep. `prep_sbas`/`stack`/`stack_corr` exist and presumably
  work, but have no case-level parity coverage against csh — unlike
  every single-pair P2P utility. Does `topex.ucsd.edu/gmtsar/tar/` host
  one, or does this need curating?
- **Parallelism budget**: should `*_parallel` utilities (`unwrap_parallel`,
  etc.) share the test sweep's `MAX_PARALLEL` env var, or manage their
  own? Unresolved — check for resource contention before running both
  concurrently on the same host.
- **csh deprecation horizon**: is the long-term goal to remove the
  remaining csh shell-out shims entirely, or keep them as an intentional
  fallback? Affects how aggressively future ports should touch internals
  vs. leave working shell-outs alone.
- **Gate-2 (speed) isolated benchmarks still missing** for `phasediff_py`,
  `phasefilt_py`, `gmt_grdfill_py`, `align_tops`, `make_los_py` (see
  "Gate-2 (speed) audit gap" under Done, above) — all 5 are wired ON by
  correctness evidence only, no standalone C-vs-Python timing exists.
  None show evidence of *failing* gate 2, but that's not the same as a
  verified pass. Run each in isolation on real data, matched hardware,
  quiet system (Rule 12c — the `xcorr_py` multiplier retraction on
  2026-07-13 was exactly this mistake: measuring under load and trusting
  it). `phasediff_py` is the most requested first target (2026-07-14).

Also carried over (originally from `docs/audits/AUDIT_stage_cache_mira57.md`,
removed in the v2.7.1 doc cleanup — recoverable from git history if the
full investigation transcript is ever needed): `tests/stage_cache.py`
was found "architecturally broken," needing a redesign (fingerprint
post-stage outputs instead of raw/mutate-restore) rather than a bugfix
— still `GMTSAR_STAGE_CACHE=0` by default, unclear if the redesign was
ever done. Worth a fresh look before trusting it.

`PLAN.md`'s full mission-log history (every dated status snapshot,
Mira-by-Mira roadmap, and the now-superseded `gmt_surface_py` perf
numbers — a *third*, independently stale figure for a story this file
already had to reconcile from two others) was archived unedited at
`docs/reports/PLAN_archived_2026-05-14_to_2026-06-13.md` and removed in
the v2.7.1 doc cleanup (recoverable from git history). Its
still-relevant technical content (the GMT netCDF attribute spec) was
extracted to `docs/GMT_NETCDF_ATTR_SPEC.md`, which live code
(`utils/gmt_grd_io.py`, `utils_pygmt/gmt_compat.py`, `utils/gmt_inproc.py`)
now points to instead.

## How to keep this coherent

When any of the above changes, update this file **and** grep the talk
deck (`slides/20260722_python_framework_gui/slides.tex`) and any other
release notes that reference the same claim — this file exists because
three prior sources (two release notes, one session memory) disagreed
with each other and with the code on the surface-fitting story. Don't let
a fourth stale copy start the same problem again.
