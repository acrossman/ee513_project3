# Self-supervised despeckling of Sentinel-1 radar over farmland

EE 513 Project 3, Track C (scientific imaging without clean targets). Crow Crossman, Fall 2026.

![Before and after: one radar pass, the DCT-threshold baseline, the Noise2Noise output and the 6-pass reference](figures/before_after.png)

*Farmland west of Salem, OR, 2025-11-13, 3.4 km across. From left: one radar pass, the
DCT-threshold baseline, Noise2Noise (the deployed ONNX model), and the mean of six other passes
(the reference).*

## The problem

Every synthetic aperture radar (SAR) image carries **speckle**: multiplicative noise from coherent
interference inside each pixel, I = R · n, where R is the ground's reflectivity and n has mean 1.
In the OPERA RTC-S1 product used here it is about ±1.5 dB per pixel, which swamps the 1-3 dB
changes that soil moisture, irrigation and ploughing produce.

No clean image of the same ground exists, so a despeckler can't be trained against clean targets.
But Sentinel-1 revisits the same ground every 12 days and the speckle is independent from one pass
to the next. That is exactly the setting for **Noise2Noise**: train on pairs of passes, one noisy
pass as input and another noisy pass as the target. The network can't predict the target's speckle,
so the best it can do is predict what the two passes share: the reflectivity R.

## Method

* **Data.** One Sentinel-1 burst (T013-026582-IW2, VV, 30 m), all 31 passes of 2025. Every pass
  lands on the same grid, so pixels line up across dates.
* **Noise2Noise.** A small two-level U-Net (117 k parameters) trained on pairs of passes over the
  burst, with the test and validation areas cut out. It works on log-intensity inside and returns
  linear intensity. The loss is the Gamma negative log-likelihood `ln R̂ + t / R̂`, which is
  minimised when R̂ equals the *mean* of the target, so the output is unbiased in linear power.
  Pixels that really changed between the two passes (rain, ploughing) are left out of the loss.
  30 minutes on a laptop CPU. Full training data and settings: [Noise2Noise training details](#noise2noise-training-details).
* **Classical baseline: DCT hard thresholding**, on log-intensity,
  where speckle is additive with a known spread (σ = 0.37 for L = 7.8 looks). Every overlapping
  8×8 patch is transformed with a 2-D DCT, coefficients below k·σ are zeroed, and the overlapping
  estimates are averaged; the log bias is removed at the end. The threshold k is tuned on a
  separate validation area for the metric below: 2.7σ won (`results/dct_tuning.csv`).
* **Reference.** For each of the 7 passes in the stable winter run (Oct 20 to Dec 31), the mean of
  the *other six* raw passes. A test image is never part of its own reference, and no denoiser
  output is ever used as one.
* **Operating point.** The use case is change detection: is this field different from 12 days ago?
  For each method the change threshold is set so that **1% of unchanged pixels are flagged**
  (1% false alarms). Then known ±1, 2 and 3 dB changes are injected into field-sized patches
  *before* filtering, and the score is the fraction of patch pixels caught.
* **Uncertainty.** 95% bootstrap intervals over the 21 date pairs (detection) and over
  dates × 32 px blocks (error).
* **Deployment.** The model is exported to ONNX and run with onnxruntime by a command-line tool,
  `src/despeckle_cli.py` (no PyTorch needed).

## Results

Test area: farmland west of Salem (`current`), 7 winter passes, 21 date pairs. Mean [95% CI].

| method | 2 dB change detected (%) | 3 dB change detected (%) | threshold (dB) | error vs reference, MAE (dB) | output darker by (dB) |
|---|---|---|---|---|---|
| raw (no filter) | 3.3 [2.8, 3.7] | 7.7 [6.9, 8.4] | 6.19 | 1.47 [1.35, 1.62] | 0.00 |
| DCT threshold 2.7σ | **10.5** [8.1, 13.0] | **32.6** [29.9, 35.4] | **3.24** | 1.16 [1.07, 1.26] | 0.33 [0.32, 0.33] |
| Noise2Noise | 6.0 [4.9, 7.1] | 18.5 [16.7, 20.4] | 3.56 | **1.13** [1.05, 1.21] | -0.03 [-0.06, 0.00] |

Full table: `results/results.md`. 1 dB changes are out of reach for every method (at most 2.1%).

**What this says:**

* **Both despecklers are much closer to the truth than the raw pass** (error 1.13 and 1.16 dB
  against 1.47 dB), and their 95% intervals overlap almost entirely. Noise2Noise is not biased; the DCT output is
  0.33 dB too dark, because it erases bright points (below).
* **At the operating point Noise2Noise loses to the classical baseline.** The DCT threshold catches
  32.6% of 3 dB changes, Noise2Noise 18.5%. Noise2Noise keeps real field texture, so its output still
  varies from pass to pass and its 1% false-alarm threshold sits at 3.6 dB against 3.2 dB. A filter
  that smooths texture away along with the speckle needs a lower threshold, which is exactly what
  per-pixel change detection on uniform patches rewards. The ranking holds at every false-alarm
  rate (ROC curves below).
* **The lesson:** recovering the reflectivity and detecting change are different objectives. The
  "better-looking" despeckler is the worse change detector.

![ROC curves zoomed to the strict end, in flagged pixels per km2](figures/roc.png)

*ROC curves on the test box, strict end (`exploration/roc_standard_and_objects.py`): flagged pixels per
km² of changed ground against per km² of unchanged ground. The dashed line is the 1% operating point,
11 false-alarm pixels per km². At that line the DCT flags about 33 times as many pixels per km² of
ground with a 3 dB change as per km² of unchanged ground; Noise2Noise about 19 times.*

![Full ROC curves, rates per pixel](figures/roc_full.png)

*The full curves, as rates per pixel: top left is perfect, the dotted diagonal is guessing, and the dots
are each method's elbow, where a false alarm and a miss cost the same.*

### Failure crop: the changes Noise2Noise misses

![Largest 1, 2 and 3 dB injected changes, pixel by pixel: caught by both methods, only the DCT, only Noise2Noise, or neither](figures/failure_missed_changes.png)

The largest injected change of each size in one pair (Oct 20 and Nov 1), each method at its own 1%
false-alarm threshold. At 1 and 2 dB both methods miss nearly everything. At 3 dB they split: both
catch 28% of the field, the DCT alone another 40%, Noise2Noise alone 1%. When they disagree it is
almost always the DCT that found the change. Both miss pixels along the edge of a changed field,
because both borrow from neighbouring pixels.

Full map of every injected change in that pair: `exploration/failure_agreement.py`.

### Fabrication check

![A flat field and injected point targets through the DCT threshold and Noise2Noise](figures/fabrication.png)

Two inputs where the answer is known (`src/fabrication.py`), all 7 passes, 116 point targets each:

| method | flat field: pixels > 1 dB off (%) | +20 dB point target: power kept (%) |
|---|---|---|
| DCT threshold 2.7σ | **1.7** [0.9, 2.6] | **14.0** [13.7, 14.3]: erased |
| Noise2Noise | 8.3 [6.8, 10.0] | 70.7 [70.6, 70.7], kept sharp |

* **Flat field (top row):** a constant scene carrying this pass's real speckle, so any structure in
  the output was invented. Noise2Noise turns isolated bright speckle peaks into **fake point
  targets**. The DCT baseline invents faint vertical streaks: it assumes white noise, but the
  speckle is correlated between neighbouring pixels, most strongly down columns.
* **Point targets (bottom row):** the DCT baseline **erases** them. A single bright pixel spreads
  over all 64 DCT coefficients of its patch, each too small to pass the threshold. That lost power
  is why its output is 0.33 dB too dark. Noise2Noise keeps them sharp, with 71% of their power.

## Background and definitions

**The noise, measured on this data** (scripts in `exploration/`):

| property | value | how it was measured |
|---|---|---|
| speckle spread per pass | about 1.6 dB | residual of two unchanged passes ÷ √2 (2.08 dB / √2); matches theory for L = 7.8 |
| spread vs brightness | constant in dB (1.55-1.73 dB); grows 6.4× from dark to bright ground in linear units | 12 brightness groups of the test box, against the 6-pass reference |
| equivalent number of looks, L | 7.8 (9-10.5 from a Gamma fit to a stable pair's residual) | averages of the stable 5- and 7-pass runs |
| correlation between neighbours | 0.24 down columns, 0.10 along rows at 1 px; about 0.03 at 2 px | residual of two unchanged passes |

**Why the winter passes are the test images** (`exploration/winter_stability.py`):

![Change between consecutive passes over 2025, and the quietest winter pair beside the busiest pair](figures/winter_stability.png)

For each pair of passes 12 days apart, the bar is the share of test-box pixels that changed by more
than speckle alone explains (outside the 99% band of the F(2L, 2L) ratio, so 1% by chance). Rain on
dry soil and the drying that follows make spring and September jump to 9-18%. The winter run
(Oct 20 to Dec 31, blue) stays at 0.8-1.9% for every pair, 1.2% on average against 4.6% for the rest
of the year: off-season fields, and soil already saturated so that even heavy winter rain changes
little. It is not the only quiet stretch (late March and July-August are similar), but it is the
longest run of quiet passes, which the leave-one-out reference needs. Right: the quietest winter pair
is almost pure speckle; the busiest pair of the year is field-scale change everywhere.

**Definitions**

* **Speckle.** Noise made by the radar itself: each pixel's echo is the sum of many scatterers whose
  waves interfere at random. It multiplies the signal, I = R · n, where R is the ground's
  reflectivity and n has mean 1 and a Gamma distribution.
* **dB (decibels).** 10·log10 of the intensity. In dB, multiplicative speckle becomes additive with
  the same spread everywhere, which is why the DCT threshold and Noise2Noise work on the log image.
* **Equivalent number of looks (L).** How many independent speckle samples a pixel effectively
  averages. More looks means less speckle; the log-speckle spread is √ψ′(L) (ψ′ is the trigamma
  function), 0.37 nepers = 1.6 dB for L = 7.8.
* **Pass.** One Sentinel-1 acquisition of the burst; the same ground is revisited every 12 days.
* **Test box / validation box.** Two 6.4 × 6.7 km areas of farmland near Salem, OR. Settings are
  chosen on the validation box only; every reported number comes from the test box.
* **Reference.** The best available stand-in for the truth: for each winter pass, the mean of the
  *other six* passes (about 0.65 dB of speckle left). Never a denoiser's output.
* **Stable pixels.** Pixels whose 5×5-averaged brightness stays within what speckle alone explains
  across the 7 winter passes (82-87% of the box). False alarms are counted only there, so real
  change can't set the threshold.
* **Operating point.** The one setting we report at: each method's change threshold is chosen so
  that **1% of unchanged pixels are flagged**.
* **False alarm (false positive).** A pixel flagged as changed when the ground did not change.
  **Miss (false negative):** a changed pixel that isn't flagged. **Detection rate (true positive
  rate):** the fraction of changed pixels flagged.
* **ROC curve.** Detection rate against false-alarm rate as the threshold sweeps from strict to
  loose; top left is perfect, the diagonal is guessing. Our 1% is one point on it. The **elbow** is
  the point closest to the top-left corner, where a false alarm and a miss cost the same.
  (`exploration/roc_standard_and_objects.py`)
* **MAE (mean absolute error).** Average of |output − reference| in dB.
* **Bias.** dB(mean input) − dB(mean output); positive means the output is too dark.
* **Bootstrap interval.** Resample the date pairs (or dates × blocks) with replacement 4,000 times
  and take the middle 95% of the resulting means.
* **DCT hard thresholding.** Write each 8×8 patch as 64 cosine patterns (the DCT), set every
  coefficient smaller than k·σ to zero, and invert. Speckle spreads thinly over all 64 patterns;
  real structure concentrates in a few. It is the core step of BM3D (Dabov et al., 2007), without
  BM3D's grouping of similar patches.
* **Speckle strength (σ) and the DCT threshold.** In the log domain, speckle has a known spread,
  σ = √ψ′(L) = 0.37 nepers for L = 7.8. The DCT baseline zeroes coefficients smaller than k·σ (the
  patch mean is always kept), and averages overlapping patches with weight 1 / (coefficients kept).
  k = 2.7 was chosen on the validation box from {1, 1.5, 2, 2.7, 3.5} (`results/dct_tuning.csv`).
* **Log bias correction.** The average of log-speckle is not zero but ψ(L) − ln L (−0.065 nepers,
  −0.28 dB for L = 7.8), so a filter that averages in the log domain comes out too dark unless that
  amount is added back.
* **U-Net.** A neural network that shrinks the image to see wider context, then expands it back,
  with shortcuts that carry fine detail across. Ours has 2 levels and 116,753 parameters.
* **Gamma negative log-likelihood loss.** The training loss ln R̂ + t / R̂, where R̂ is the output and t
  the target pass. Its minimum is at R̂ = the mean of the target, so the output is unbiased in
  linear power (a plain squared error on log values would come out too dark).
* **ONNX / onnxruntime.** A standard file format for trained networks, and a small library that runs
  it without the training framework (PyTorch).
* **Noise2Noise.** Train a network to turn one noisy pass into *another* noisy pass of the same
  ground. It can't predict the second pass's speckle, so the best it can learn is the ground
  itself (Lehtinen et al., 2018).
* **Fabrication.** Detail in the output that isn't on the ground: invented (fake points, streaks)
  or erased (real points removed). Checked with known structures injected into real passes.

## Noise2Noise training details

One training run, on 2026-11-29, on a laptop CPU (`src/n2n_data.py`, `src/n2n.py`;
log in `results/n2n_unet16_train.log`, curve in `results/n2n_unet16_history.json`).

**Training data**

| | |
|---|---|
| source | burst T013-026582-IW2 (VV, 30 m), all 31 passes of 2025: ocean edge, Coast Range forest, Willamette Valley farmland |
| held out | the test box, the validation box and an earlier vineyard test box, each grown by a 32 px buffer, so no training patch touches them |
| training area | 1.78 M pixels with data on all 31 dates (about 63% of the burst rectangle has no radar data) |
| pairs | the quietest 25% of the 465 pairs of passes: **117 pairs**, each with at most 4.1% of pixels changed (a fixed 2% cut kept only 6). All 31 dates appear |
| change masking | in each patch, pixels whose 7×7-average ratio is more than 3.5 robust σ from the median (grown 3 px) are left out of the loss: about 9% |
| augmentation | horizontal and vertical flips, and swapping input and target. No 90° rotations: the speckle is more correlated down columns than along rows |

**Model and settings**

| setting | value |
|---|---|
| network | 2-level U-Net, 16 base channels, 116,753 parameters, about 44 px receptive field |
| input / output | log intensity, normalised (mean −2.31, sd 1.06); the network predicts a correction to the log image and starts as the identity |
| loss | Gamma negative log-likelihood, ln R̂ + t / R̂ |
| optimiser | Adam, peak learning rate 0.002, one-cycle schedule (5% warm-up) |
| batch | 16 patches of 96 × 96 px |
| length | 4,000 steps (64,000 patches, about 2.8 passes over the 117 pairs × 1.78 M pixels), 30 min on 4 CPU threads, seed 0 |
| checkpoint | chosen by validation loss (21 winter pairs of the validation box, both directions), checked every 250 steps: −1.081 with no filter, −1.136 at step 2,000, best −1.137 at step 4,000 |

**Compared with the original Noise2Noise network** (Lehtinen et al., 2018, appendix A):

| | original paper | this project |
|---|---|---|
| network | U-Net, 5 down-sampling levels, 48 channels in the encoder and 96 in the decoder, leaky ReLU; about 0.99 M parameters for one-channel images (a 30-layer RED30 network was used only for the first Gaussian-noise test) | U-Net, 2 levels, 16-64 channels, ReLU; 116,753 parameters (about 8.5× smaller) |
| training data | 256 × 256 crops from the 50,000 ImageNet validation photos, synthetic noise | 96 × 96 crops from 117 pairs of real radar passes, real speckle |
| noise | synthetic, independent from pixel to pixel | real, correlated over about one pixel |
| loss | matched to the noise: L2 (mean), L1 (median), annealed "L0" (mode) | Gamma likelihood, whose minimum is the mean in linear power |
| optimiser | Adam, learning rate 0.001, constant then a short ramp-down; batch of 4 | Adam, peak learning rate 0.002, one-cycle schedule; batch of 16 |

**Limits.** The hyperparameters were set once, not tuned (only the checkpoint was chosen on
validation), and there is a single run, so run-to-run spread is unknown. The training strip has
few bright reflectors (the brightest 0.1% of training pixels are 3.7 dB above the mean), which fits
the model's poor behaviour on cities in an earlier test. Training covers all seasons; the test is
winter only.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                     # core environment: no PyTorch needed
uv run python reproduce.py  # ~15 s
```

`reproduce.py` runs on the committed sample (`sample/current`, the 7 winter test passes). It
despeckles the folder with the command-line tool, scores raw, the DCT baseline and Noise2Noise, runs the
fabrication check, writes all three figures and `outputs/results.md`, and checks its numbers
against the committed run in `results/results.json`.

**Despeckle your own GeoTIFFs** (single-band, linear gamma0, for example OPERA RTC-S1 `*_VV.tif`):

```bash
uv run python src/despeckle_cli.py path/to/folder outputs/my_run                   # Noise2Noise
uv run python src/despeckle_cli.py path/to/folder outputs/my_dct --method dct      # classical baseline
```

Outputs keep the input's map projection and size; no-data pixels stay NaN.

**Test:** `uv run pytest`. One known-answer test on the core function, `evaluate()`: on pure
simulated speckle, the 1% false-alarm threshold must match the value from theory (the ratio of two
L-look passes follows an F(2L, 2L) distribution).

### Full pipeline from scratch

Needs a free [NASA Earthdata login](https://urs.earthdata.nasa.gov/) in `~/.netrc` and about
430 MB of downloads. Keep `--group learning` on every command that needs PyTorch; a bare
`uv sync` removes it again.

```bash
uv sync --group learning
uv run python src/fetch_s1_rtc.py --bbox -123.14 44.96 -123.06 45.02 --start 2025-01-01 --end 2025-12-31 \
    --burst T013-026582-IW2 --max-dates 40 --tag 2025          # download the burst, crop the test box
uv run python src/make_box_stack.py --burst T013-026582-IW2 --site val --bbox -123.228 44.943 -123.147 45.004
uv run python src/tune_dct.py                                  # pick the DCT threshold on val
uv run python src/n2n_data.py                                  # training pairs (burst minus held-out boxes)
uv run --group learning python src/n2n.py --steps 4000         # train (~30 min CPU)
uv run --group learning python src/export_onnx.py              # ONNX export + check against PyTorch
```

## Repository layout

```
reproduce.py          one-command reproduction on the sample
src/
  despeckle_cli.py    the deployed tool (onnxruntime)
  filters.py          the DCT-threshold baseline
  evaluate.py         reference, operating point, error, bias, bootstrap
  fabrication.py      flat-field and point-target check
  failure.py          the missed-changes failure crop
  n2n.py, n2n_data.py Noise2Noise model, loss, training data
  tune_dct.py         tuning on the validation box
  export_onnx.py      ONNX export and parity check
  fetch_s1_rtc.py, make_box_stack.py   data download and cropping
tests/test_evaluate.py
sample/current/       the 7 test passes (1.2 MB)
models/n2n_unet16.onnx
results/, figures/    the committed run behind every number above
docs/                 proposal source, project log, references, data licence
exploration/          scripts behind the exploratory figures (noise, references, filters)
```

## References

* Lehtinen, J. et al. (2018). Noise2Noise: Learning image restoration without clean data. *Proc. ICML*,
  PMLR 80, 2965-2974.
* Dabov, K., Foi, A., Katkovnik, V. & Egiazarian, K. (2007). Image denoising by sparse 3-D
  transform-domain collaborative filtering. *IEEE Trans. Image Processing* 16(8), 2080-2095.
  doi:10.1109/TIP.2007.901238
* OPERA L2 RTC-S1 v1 (NASA/JPL), distributed by the ASF DAAC. doi:10.5067/SNWG/OPERA_L2_RTC-S1_V1

## Data and licence

**Contains modified Copernicus Sentinel data 2025.** OPERA L2 RTC-S1 v1 (NASA/JPL), distributed by the
ASF DAAC: <https://doi.org/10.5067/SNWG/OPERA_L2_RTC-S1_V1>. Burst T013-026582-IW2, VV, all 31
acquisitions of 2025. The raw data is not in this repository; the commands above download it.
Licence terms: `docs/ASF_TERMS_OF_SERVICE.md`.
