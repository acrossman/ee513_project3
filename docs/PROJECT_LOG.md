# Project log: EE 513 Project 3, Track C (Sentinel-1 despeckling)

A running record of the decisions made, the findings measured, and the help used. It's the raw
material for the **decisions-and-verification statement** (deliverable 4). Newest entries go at
the bottom.

Deadlines: proposal 2026-11-22; project 2026-12-11. Week 1 goal: data in hand and a baseline
producing a number.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 11-19 | Track C, using Sentinel-1 SAR speckle instead of microscopy | A modality with no clean target; ties to thesis remote-sensing interests |
| 11-19 | Data: OPERA L2 RTC-S1 v1 via NASA Earthdata/ASF (`earthaccess`), not Google Earth Engine | Same login and tools as the earlier HLS work; analysis-ready GeoTIFFs; no speckle filter applied |
| 11-19 | One burst, one track: T013-026582-IW2, VV, 2025 | The same geometry on every date; a different track would be a scene change, not noise |
| 11-19 | **Noise2Noise** as the main method (Crow confirmed) | Speckle is spatially correlated within a date but independent between dates |
| 11-19 | **No second track/site** for transfer (Crow) | Scope: 3 weeks plus a holiday |
| 11-19 | Test area = the 6.7 x 6.4 km box (-123.14, 44.96, -123.06, 45.02), held out spatially; train on the rest of the burst | No leakage between training and test |
| 11-19 | Reference = average of the *other six* dates of the stable winter run (Oct 20 to Dec 31) | A test image never sits inside its own reference |
| 11-19 | Operating point = change detection at a 1% false-alarm rate, scored on injected 1/2/3 dB changes | One number with an uncertainty; maps to the thesis's change/phenology use |
| 11-19 | Baselines: refined Lee, plus BM3D on log-intensity, tuned on a separate validation area | The brief requires a tuned classical baseline |
| 11-19 | Weather from NOAA GHCN-Daily, 3 stations 5-12 km away | To explain the change dates instead of guessing |
| 11-19 | Track every source in `docs/references.bib` as it is used; licence duties in `docs/ASF_TERMS_OF_SERVICE.md` | Report citations, plus the Sentinel-1 attribution requirement |
| 11-29 | **Three test boxes**: (1) current box, mostly pasture and grass seed; (2) vineyard box (-123.310, 44.988, -123.229, 45.048), 3.4% grapes, same burst; (3) downtown Portland (-122.718, 45.485, -122.635, 45.545), burst T013-026579-IW1 | Crow's choice. Portland is outside burst 026582, so it comes from a burst further north on the **same track 13 and the same 31 passes** (the T137 burst the search picked by default would be a different viewing geometry). It is IW1, so incidence angle is lower than IW2: a domain shift worth stating. Training must exclude boxes 1 and 2; box 3 is in a burst the model never trains on |
| 11-29 | Extra boxes in an already-downloaded burst are cropped with `src/make_box_stack.py` (site-named outputs) | `fetch_s1_rtc.py` names crops by burst only and would overwrite box 1 |
| 11-29 | Validation box for all tuning: (-123.228, 44.943, -123.147, 45.004), burst 026582, 51% pasture / 13% grass seed; overlaps no test box | Test boxes are never used to pick parameters |
| 11-29 | Baselines: boxcar (floor), Lee, refined Lee (own implementation), BM3D on log-intensity with white noise, BM3D with **coloured noise from the measured log-speckle autocorrelation** | Speckle is spatially correlated (lag-1 0.13-0.36), so white-noise BM3D is mis-specified; giving it the measured PSD is the fair, strongest classical baseline |
| 11-29 | Each filter tuned on the validation box to maximise the operating-point metric (2 dB detection at 1% FAR); full grid saved in `results/tuning_val.csv` | Tune for the number we report; the grid also records MAE/ENL so the trade-off is visible |
| 11-29 | **Operating point scored on stable pixels only** (`evaluate.stable_mask`: 7-date temporal variance of 5x5-averaged log intensity below the chi2(6) 99% level relative to the box median, dilated 2 px; 82-87% of farmland boxes, 67% of Portland) | Even the stable winter pairs have ~1-1.5% of pixels with real change, more than the 1% FAR budget, so the threshold was being set by real change: 5x5 boxcar threshold 3.7 dB vs ~2 dB expected from speckle. With the mask, raw threshold 6.2 dB vs 6.0 dB theory. Mask uses raw data only, same pixels for every method |
| 11-29 | Injected changes: rectangles 6-20 px (180-600 m) a side, gains +/-1, 2, 3 dB, ~10% of stable pixels, new random layout per pair (same layouts for every method) | Field-sized; uniform patches favour plain averaging, so edge/point damage must be judged from MAE and crops |
| 11-29 | N2N training area = whole burst 026582 minus current, vineyard and val boxes (+32 px buffer): 1.78 M px, all 31 dates | Spatial hold-out; Portland is in another burst, so it is out-of-burst by construction |
| 11-29 | N2N pairs: quietest 25% of the 465 pairs on the training area (<= 4.1% changed; 117 pairs, all 31 dates), plus per-pixel masking of field-scale changes (7x7 ratio > 3.5 robust sigma, grown 3 px; ~9% of pixels) | A fixed 2% cut kept only 6 pairs: over the whole burst even the best pair is 1.8% (Coast Range slopes/forest don't fit the farmland speckle calibration). Masking on 7x7 averages keeps a pixel's own speckle from deciding its mask |
| 11-29 | N2N loss = Gamma negative log-likelihood, ln R_hat + t / R_hat, network linear in / linear out (log, normalise, exp inside) | Minimised at R_hat = E[t] = R, so unbiased in linear power with no log-bias correction (BM3D-on-log came out 0.1-0.46 dB dark); scale-free; ONNX takes raw gamma0 |
| 11-29 | Architecture: 2-level U-Net, base 16 channels, 117 k parameters, receptive field ~44 px; Exercise 7 DnCNN (13 px RF) kept as an option | Field-scale context on a laptop CPU (0.46 s/step, batch 16 of 96x96) |
| 11-29 | Augmentation: horizontal/vertical flips only, swap input/target; no 90-degree rotations | Speckle correlation differs along rows vs columns; rotations would swap it |
| 11-29 | Checkpoint chosen by Gamma-NLL on the val box's 42 ordered winter pairs (noisy targets) | Valid N2N proxy: equals error vs clean up to a constant |
| 11-29 | Added "ratio structure" metric for every method: corr(ln(I / F(I)), fine detail of the reference) | Proposal's ratio-image check, made a number: 0 means only speckle was removed |

## Findings, as measured (scripts in `src/`)

- **Grid:** all 31 dates share one 30 m UTM grid. Phase-correlation shift is at most 0.05 px, so no registration is needed. (`check_assumptions.py`)
- **Values:** linear gamma0, mostly -20 to -3 dB; 0.01% NaN; the mask flags 0.17% of pixels (value 2, shadow/layover).
- **Speckle level:** ENL 6.1 on the most uniform blocks (range 4.3-7.3 by date). This is a lower bound, because field texture inflates the variance. From the averages of the 5- and 7-date stable runs, the speckle ENL is **about 7.8** (≈ ±1.5 dB) and the texture is **about 0.8 dB**. Both runs give the same answer.
- **Distribution:** I/mean follows Gamma(L) (KS distance 0.045).
- **Spatial correlation of speckle:** lag-1 correlation 0.13-0.26 on the cleanest date pair, and 0.22/0.36 inside uniform blocks. It is near zero by 2-3 px and stronger along rows than columns (probably resampling). **Noise2Void's 1-px blind spot is invalid as-is.**
- **Change between dates:** 158 of 465 pairs are "unchanged" (<2% of pixels outside the F(2L,2L) band; 1% would be chance). There are three stable runs: Feb 22-Apr 11 (5 dates), Jul 4-Sep 2 (6), Oct 20-Dec 31 (7). (`change_matrix.py`)
- **Five big-change dates** (5-13% of pixels changed). The weather ties all five to rain on dry soil or the drying that followed:
  - May 17: 2.5 mm
  - Jun 22: 19.2 mm in the 24 h before the pass
  - Jul 4: dry again
  - Sep 14: 14.5 mm after a dry summer
  - Sep 26: dry again

  Corrections to earlier guesses: the July change was **not** harvest, and an early count of "six" big-change dates was wrong. (`weather_vs_backscatter.py`)
- **Winter rain barely registers** (Dec 19: 63.9 mm, 0.5% change), presumably because the soil is already saturated. Brightness after more than 1 mm of rain is 1.2 dB higher (r = +0.37 for 24 h rain, +0.44 for 3-day rain).
- **Land cover of the test box** (USDA CDL 2025): 40% pasture, 16% grass seed, 19% developed, 10% forest, **< 0.1% grapes** (2 px). The radar-covered part of the burst holds 273 ha of CDL grapes (the burst's GeoTIFF rectangle holds 1,056 ha, but only 37% of that rectangle has radar data). Exhaustive search, 11-29, of test-box-sized (223 x 212 px) windows with radar data on all 31 dates: best is **3.44-3.47%** grapes (148 ha), bbox (-123.310, 44.988, -123.229, 45.048), burst rows 749:973, cols 2269:2483. This is the "3.3%, near 45.02, -123.27" box from 11-19. The next best is only 0.68%. CDL grapes accuracy (national): 70.6% producer's, 78.3% user's. (`fetch_cdl.py`)

- **Baseline results, 11-29** (`src/baseline.py`, `results/baseline_table.md`; tuned on the validation box, 95% bootstrap CIs, operating point = 1% FAR on stable pixels):
  - Tuned: boxcar 5x5; Lee 5x5 L=3; refined Lee L=3; BM3D white scale 1.25; BM3D coloured-PSD scale 0.75.
  - 3 dB detection, current box: raw 7.7%, **boxcar 41.6% [39.0, 44.3]**, BM3D-white 40.8%, Lee 34.8%, refined Lee 22.8%, BM3D-PSD 21.3%. 1 dB changes are essentially undetectable by every method (<=2.8%).
  - Best MAE vs the 6-date reference is BM3D-PSD everywhere (current 1.14, vineyard 1.24, Portland 1.32 dB; raw 1.47-1.56). Boxcar is worst in Portland (2.96 dB): it spreads each bright scatterer into a 5x5 square.
  - **No classical method wins both**: the best detector (boxcar) has among the worst MAE, the best MAE (BM3D-PSD) detects about half as much. The target for Noise2Noise is to beat boxcar's detection without boxcar's damage.
  - Lee tends to boxcar as L shrinks (det2 on val 8.1% at L=3 to 8.7% at L=1, boxcar 8.8%): at this operating point Lee's adaptivity buys nothing.
  - Radiometric bias: refined Lee 0.14-0.38 dB and BM3D 0.10-0.46 dB darker than the input on real data, but only 0.014 dB on uniform synthetic speckle, so it comes from scene structure. Suspected mechanisms: refined Lee chooses the half-window away from bright scatterers (would erase point targets); BM3D's log-domain averaging over texture (Jensen). To verify in the fabrication check.
  - Crops (`figures/baseline_crops_*.png`): BM3D-white **invents horizontal/vertical streaks** in farmland (noise is correlated but it assumes white), boxcar blooms points into squares, refined Lee gives a patchy watercolour look. Candidates for the failure and fabrication sections.

- **Noise2Noise results, 11-29** (`results/comparison_table.md`; U-Net base 16, 117 k params, 4000 steps, 30 min CPU; val Gamma-NLL -1.081 raw -> -1.137, still creeping down at the end):
  - MAE vs reference: N2N best or tied-best on every farmland box (current 1.132, vineyard 1.200, val 1.133 dB), but a **paired** bootstrap vs BM3D-PSD gives differences of -0.010 [-0.069, +0.046] (current), -0.044 [-0.097, +0.006] (vineyard), +0.012 [-0.048, +0.076] (Portland) dB: **a statistical tie**, not a win.
  - Radiometric bias ~0 on farmland (-0.03 to 0.00 dB) where every classical filter but boxcar/Lee is 0.10-0.33 dB dark: the Gamma-NLL loss does what it was designed for. **Portland: -0.22 dB (brighter)**, out-of-domain (city, IW1), a failure case to show.
  - **Operating point: N2N loses.** 3 dB detection at 1% FAR, current box: N2N 18.5% [16.7, 20.4] vs boxcar 41.6% [39.0, 44.3]; lowest of all filters on every box. N2N then boxcar does not help (val: 27-28% vs boxcar alone 29%).
  - Why (hypothesis, consistent with the ENL column): N2N estimates R including real field texture (~0.8 dB, which caps an ideal estimate's ENL near 30-50); its ENL is ~50, boxcar 66, BM3D 95-125. Per-pixel change detection on uniform injected patches rewards averaging away texture as well as speckle. Recovering R and detecting change are different objectives.
  - Crops: N2N is visually the closest to the 6-date reference, with no BM3D-white streaks, boxcar squares or refined-Lee patches.
- **Deployment, 11-29** (`src/export_onnx.py`, `results/onnx_timing_unet16.json`): ONNX 515 kB; 512x512 tile **79.0 +/- 5.8 ms** (30 runs after one discarded; 3.3 Mpx/s), i5-1145G7, onnxruntime 1.32 CPU, while another job used ~1 core; max |ONNX - PyTorch| 2.6e-6 dB. BM3D takes ~3 s on a 224x218 box. **int8 dynamic quantisation: 2.7x smaller (192 kB) but 8.6x slower (678 ms)**, mean 0.04 dB / max 0.23 dB change. ORT's dynamic ConvInteger path is slow on CPU; static QDQ quantisation untested.

- **Fabrication / erasure check, 11-29** (`src/fabrication.py`, `results/fabrication_table.md`, `figures/fabrication_*.png`; known answers injected into the real winter images, F(I + target) - F(I) isolates the target; flat field = constant x this date's real speckle, field-scale change removed with a 15 px normalisation, stable pixels):
  - **BM3D-white erases point targets**: a +20 dB point keeps only 10% of its power in the surrounding 7x7 (19% in Portland), peak -10 dB; in the figure most injected points vanish. A log-domain filter treats a 20 dB spike as a noise outlier. This, not texture/Jensen alone, explains most of BM3D's darkening (worst in Portland, 0.46 dB, where bright scatterers are densest). BM3D-PSD keeps 40-56%.
  - BM3D-white also **invents streaks** on the flat field (vertical streaks, a horizontal line): white-noise assumption on correlated speckle.
  - Refined Lee keeps 84% of point power: it does erode bright points, consistent with its 0.14-0.38 dB darkening (hypothesis partly confirmed; 16% loss at +20 dB alone is too small to be the whole bias).
  - Lee keeps 100% (peak -1.3 to -1.9 dB): the best point-preserver. Boxcar keeps 100% but spreads it into 5x5 squares (peak -14 dB, exact: confirmed by a unit test).
  - **N2N keeps 70% of point power with the sharpest peak among the non-Lee filters (-1.8 dB) and 69-79% of a +6 dB line, but on the flat field it is the noisiest output (0.58-0.69 dB std, 8-11% of pixels > 1 dB off vs 2-4% for Lee/boxcar)**: in the figure it passes isolated bright speckle peaks through as point-like specks. It appears to have learned "isolated bright pixel = real scatterer", which is why it keeps points and lines, and why it **invents point targets from speckle** on a flat scene. This is the N2N fabrication mode for the report.
  - BM3D variants keep lines best (0.84-0.95).
  - N2N's Portland **brightening** (-0.22 dB) is not explained by point loss (that would darken): see the failure analysis below for the explanation.

- **Failure analysis, 11-29** (`src/failures.py`, `figures/failure_{A,B,C,D}.png`, `results/failures.json`; crops chosen by rule, not by eye):
  - **A, Portland, the 48 px window with most >10 dB scatterers: N2N is worse than doing nothing.** MAE vs reference 1.49 dB vs raw 1.20 (Lee 2.81, BM3D-PSD 1.21); +0.43 dB brighter. Visually N2N barely despeckles there.
  - **Portland brightening explained (was open):** N2N lifts pixels next to bright scatterers (+0.56 dB at 1 px, 21% of Portland's pixels) like Lee does, but unlike Lee (scatterers -0.85 dB, total conserved) it does not take that power from the scatterers: in Portland it brightens them too (+0.20 dB; on farmland it darkens them, -0.48). The gain grows with brightness where training data runs out: +0.09 dB at 0-10 dB, +0.25 at 10-15, +0.38-0.40 dB above 15 dB, ranges that are <=0.01% of training pixels (training 99.9th pct 3.7 dB; Portland 99th pct 8.6 dB). Out-of-distribution extrapolation; correlation, not proof.
  - **B, current box, 32 px block where N2N loses most to BM3D-PSD:** gap only 0.05 dB (mean over blocks -0.01): no catastrophic farmland block. The crop shows N2N lifting a dark field (power +0.15 dB in crop), consistent with dark fields being brightened in the brightness strata.
  - **C, vineyard, window with most CDL grapes (21%): not a failure.** N2N has the lowest MAE in the crop (0.92 vs BM3D-PSD 0.95, Lee 1.04, raw 1.18). The red band at the top of its difference map is a field that was darker on the other dates (real change; N2N correctly follows the test date).
  - **D, missed changes (current box, pair Oct 20 / Nov 1, same patches and thresholds as the evaluation):** N2N's 1% FAR threshold is 3.6 dB vs boxcar 2.6 dB, because its output varies more between dates; it catches 22% of 3 dB patch pixels vs boxcar 43% (raw 8%). The mechanism behind the operating-point loss, in one figure.
  - With the fabrication figure (N2N passing speckle peaks as point targets) that is four failure crops (A, B, D + fabrication); the brief needs three.

- **Runnable artifact, 11-29**: `src/despeckle_cli.py` despeckles a folder of GeoTIFFs with the ONNX model through onnxruntime (no PyTorch; `onnxruntime` moved to the core dependencies), 512 px tiles with 32 px overlap, georeferencing and NaNs preserved; `--method lee|refined_lee|boxcar` for the tuned classical filters. Sample: `sample/current`, `sample/portland` (7 winter dates each, VV + mask, 2.5 MB, licence notice in `sample/README.md`). `reproduce.py` = one-command reproduction on the sample (~20 s; 2.5 min on the first run, which shared the CPU and still had the slow NaN fill): despeckles, scores raw/boxcar/Lee/refined Lee/N2N-ONNX (BM3D with `--bm3d`), writes before/after figures, and **checks its numbers against `results/comparison.json`: all 12 checks matched exactly**, so the ONNX model reproduces the PyTorch evaluation.
  - Full burst (1568 x 3441, 5.4 Mpx, 63% no-data) first took **70 s**: `fill_nan` used a per-pixel nanmedian (`generic_filter`). Replaced by a normalised-convolution local mean: **2.8 s** (1.9 Mpx/s incl. tile overlap). Results regenerated with the final code. N2N on the full burst: output 0.09 dB brighter than input overall.
  - Tests: `tests/test_cli.py` (tiling equals one pass for a linear filter; ONNX tiling seamless, median error < 1e-4 dB; GeoTIFF CRS/transform/NaN preserved, mask files skipped). 30 tests total.
  - Every data-derived figure now carries "Contains modified Copernicus Sentinel data 2025" (`evaluate.add_notice`), as the licence requires; today's earlier figures lacked it.

- **README, 11-29**: problem, method, Mermaid pipeline diagram, results table, fabrication table, speed, before/after image, one-command reproduction, full-pipeline commands, layout, data licence. **Fresh-clone test**: only the files to upload copied to an empty folder, plain `uv sync` (PyTorch not installed), `reproduce.py`: all 12 checks match; `pytest`: 25 passed, N2N tests skipped without PyTorch as intended. Repository 6.2 MB.

## Help used (for the AI statement)

- **Claude Code (Opus 5.5), 2026-11-19/20.** It found the data product; wrote `fetch_s1_rtc.py`, `speckle.py`, `check_assumptions.py`, `make_previews.py`, `change_matrix.py`, `fetch_weather.py`, `weather_vs_backscatter.py`, `fetch_cdl.py`, `make_box_stack.py`, `filters.py`, `evaluate.py`, `baseline.py`, `n2n_data.py`, `n2n.py`, `compare.py`, `export_onnx.py`, `fabrication.py`, `failures.py`, `despeckle_cli.py`, `reproduce.py` (11-29) and the tests; ran the analyses; and drafted the proposal (Crow is rewriting it in Crow's own voice) and `references.bib`.
- **Verification so far:**
  - Unit tests (`tests/test_speckle.py`, 6 passing; `tests/test_filters.py`, 14 passing, 11-29: constant images, synthetic speckle with known ENL, step edge, white-noise PSD, patch injector, and the operating point on pure speckle giving 1% FAR by construction; `tests/test_n2n.py` 5 more incl. the loss minimiser at the arithmetic mean; fabrication helpers: boxcar point retention exactly 1/25, flat field removes a 10 dB step and keeps ENL ~8. 27 total) check the ENL, Gamma-fit, autocorrelation and change-test code on synthetic speckle where the answer is known.
  - The texture-corrected ENL was cross-checked across two independent stable runs.
  - The change dates were checked against independent weather records.
  - Every bibliography DOI was resolved at doi.org and its title checked.
- **Errors caught and corrected** (worth stating honestly):
  - "Eola Hills vineyards" for the test box was wrong (CDL check).
  - "Harvest" for the July change was wrong (weather check).
  - "Six" big-change dates should have been five.
  - 11-29: the vineyard box search first ignored the radar footprint. It picked a box at 3.52% grapes, and its stack came out 99% NaN; it also "corrected" 277 ha to 1,056 ha. Rerun with a radar-valid mask: the 11-19 box and the 277 ha figure were right. The NaN check on the built stack is what caught it.
  - 11-29: first baseline run gave implausibly low detection (boxcar caught 16% of 3 dB changes). Comparing thresholds with the pure-speckle prediction showed real winter change was setting them; fixed with the stable-pixel mask (see Decisions).
  - 11-29: a test expected BM3D to return a noise-free constant unchanged; it returns it x1.07 because the log-bias correction assumes speckled input. The test was wrong, not the code; rewritten to check that behaviour.

## Scope change, 2026-12-02 (from the instructor)

Waived: pipeline diagram; tests beyond one on the core function; demo app (a CLI is enough); speed measurement; failure analysis needs one crop, not three. Report: at most 4 pages. (Track A/B items do not apply.)

**Decision (Crow): build only the reduced requirements, a simple version focused on clarity of concepts.** The repo was trimmed to match:
- Full version backed up first to `../archive_full_version_2026-11-29/` (outside the repo; everything above refers to files that now live there).
- One baseline: boxcar, window re-tuned on `val` (5x5 again, `results/boxcar_tuning.csv`). Lee, refined Lee and both BM3D variants dropped.
- One test box: `current` (+ `val` for tuning). Vineyard and Portland dropped; `sample/portland` removed. The vineyard area stays held out of training (hard-coded in `n2n_data.py`) so the committed model can be rebuilt exactly.
- One failure crop: missed changes (old crop D). Fabrication check cut to flat field + +20 dB points, boxcar vs N2N.
- Removed: ENL, ratio-structure and near-change FAR metrics; ONNX timing and int8; the assumption/weather/CDL/change-matrix analyses; DnCNN option; `bm3d` and `scikit-image` dependencies; 29 of 30 tests. Kept test: `tests/test_evaluate.py`, the operating-point threshold on pure speckle against the F(2L, 2L) closed form.
- Evaluation now runs N2N through ONNX everywhere; `reproduce.py` regenerates every number and figure in the README from `sample/current` (~10 s, no PyTorch). `results/` and `figures/` are a copy of that run.
- **Verification:** all numbers identical to the full version (3 dB detection boxcar 41.6 / N2N 18.5 %, MAE 1.43 / 1.13 dB, flat field 2.9 / 8.3 %); fresh `uv sync` (no PyTorch): 1 test passes, reproduce matches the committed run; PyTorch checkpoint vs ONNX on a random image: max 2.3e-6 dB. Point retention is now measured on +20 dB points only (70.8% for N2N; was 71% when alternating with +10 dB points).

## Restart, 2026-12-05 to 12-10

- **12-05:** Crow restarted in a fresh folder (`project_3`, its own public repo) to digest the work; the first version is kept outside the repo. Exploration of the data and methods (scripts in `exploration/`): contact sheets, residual maps and histograms (speckle 1.6 dB per pass, L ≈ 9-10.5 from a Gamma fit to a stable pair's log-ratio, lag-1 correlation 0.10 along rows / 0.24 down columns; the fit gives a wrong L = 3.8 on a changed pair), linear vs log (speckle spread grows 6.4x with brightness in linear units, flat at 1.6 dB in log), boxcar windows, BM3D over sigma, a worked BM3D / Noise2Noise note on synthetic data.
- **12-10, decision (Crow): classical baseline = DCT hard thresholding** (Lecture 10, slide 25) on log-intensity, instead of the boxcar or BM3D. Tuned on `val` for 2 dB detection: 2.7σ won (the lecture's value; grid 1.0-3.5σ brackets the peak). Test box: 3 dB detection 32.6% [29.9, 35.4], MAE 1.16 dB, 0.33 dB darker. The boxcar stays as the plain-averaging row.
- **12-10, bug found and fixed:** the fabrication check lost 40 of 116 point targets per date. `uniform_filter` spread each pass's 3 no-data pixels along whole rows and columns of the reference used to scale the targets, so those targets were NaN; `bootstrap_mean` then dropped their NaN scores without a warning. Found by noticing (12-05) that some points in the figure looked sharp after the boxcar, which is impossible. Fix: fill the reference first; the check now raises if any target is missing or any score is not finite. Noise2Noise point retention 70.8% -> 70.7% (small change, but the old number used only 76 of 116 targets).
- **12-10, new result:** the DCT baseline erases point targets (14.0% of a +20 dB point's power kept), which explains its 0.33 dB darkening, and it invents faint vertical streaks on the flat field (white-noise assumption on correlated speckle).
- Fresh-clone test 12-10: `uv sync`, `reproduce.py` (17 s): all 8 checks match; 1 test passes; repo 7.6 MB.

- **12-10, decision (Crow): the boxcar is dropped from the study entirely.** The comparison is now the tuned DCT threshold (classical baseline) against Noise2Noise, with the raw pass as the no-filter row. Removed from the code, the command-line tool, the reproduction, the README and the figures; the test now checks that the DCT threshold tightens the 1% threshold relative to raw. Numbers for the remaining methods are unchanged (all checks match). Exploration scripts written before this keep their boxcar panels.
- **12-10, reference check:** against an all-season reference (all 30 other passes) instead of the 6 other winter passes, MAE changes by at most 0.05 dB (DCT 1.16 -> 1.16, Noise2Noise 1.13 -> 1.18, raw 1.47 -> 1.51); the two references differ by 0.79 dB on average (`exploration/reference_choice.py`). Detection does not use the reference.

- **12-10, final fresh-clone test** after dropping the boxcar and restyling the figures: clone from GitHub, `uv sync`, `reproduce.py` (18 s): all 6 checks match; 1 test passes; repository 9.0 MB.

## Not yet done

- Report; decisions-and-verification statement; resume line (Crow writes)
