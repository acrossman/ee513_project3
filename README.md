# Self-supervised despeckling of Sentinel-1 radar over farmland

EE 513 Project 3, Track C (scientific imaging without clean targets). Crow Crossman, Fall 2026.

![Before and after: one radar pass, the 5x5 boxcar, the DCT-threshold baseline, the Noise2Noise output and the 6-pass reference](figures/before_after.png)

*Farmland west of Salem, OR, 2025-11-13, 3.4 km across. From left: one radar pass, a 5×5
boxcar, the DCT-threshold baseline, Noise2Noise (the deployed ONNX model), and the mean of six
other passes (the reference).*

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
  30 minutes on a laptop CPU.
* **Classical baseline: DCT hard thresholding** (EE 513 Lecture 10, slide 25), on log-intensity,
  where speckle is additive with a known spread (σ = 0.37 for L = 7.8 looks). Every overlapping
  8×8 patch is transformed with a 2-D DCT, coefficients below k·σ are zeroed, and the overlapping
  estimates are averaged; the log bias is removed at the end. The threshold k is tuned on a
  separate validation area for the metric below: 2.7σ won (`results/dct_tuning.csv`).
* **Plain averaging:** a boxcar filter, window tuned the same way (5×5, `results/boxcar_tuning.csv`).
  It is the simplest despeckler and shows the trade-off most clearly.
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
| boxcar 5×5 | **14.4** [11.2, 17.8] | **41.6** [39.0, 44.3] | **2.59** | 1.43 [1.32, 1.53] | 0.00 |
| DCT threshold 2.7σ | 10.5 [8.1, 13.0] | 32.6 [29.9, 35.4] | 3.24 | 1.16 [1.07, 1.26] | 0.33 [0.32, 0.35] |
| Noise2Noise | 6.0 [4.9, 7.1] | 18.5 [16.7, 20.4] | 3.56 | **1.13** [1.05, 1.21] | -0.03 [-0.06, 0.00] |

Full table: `results/results.md`. 1 dB changes are out of reach for every method (at most 2.8%).

**What this says:**

* **Noise2Noise and the DCT baseline are closest to the truth** (error 1.13 and 1.16 dB against
  1.43 dB for the boxcar), and Noise2Noise is the only one that is not biased: the DCT output is
  0.33 dB too dark, because it erases bright points (below).
* **At the operating point Noise2Noise loses to both classical filters.** The boxcar catches 41.6%
  of 3 dB changes, the DCT baseline 32.6%, Noise2Noise 18.5%. Noise2Noise keeps real field texture,
  so its output still varies from pass to pass and its 1% false-alarm threshold sits at 3.6 dB.
  Filters that average texture away along with the speckle need a lower threshold, which is exactly
  what per-pixel change detection on uniform patches rewards.
* **The lesson:** recovering the reflectivity and detecting change are different objectives. The
  "better-looking" despeckler is the worse change detector.

### Failure crop: the changes Noise2Noise misses

![Flagged pixels for raw, boxcar, DCT threshold and Noise2Noise over injected changes](figures/failure_missed_changes.png)

One date pair with the injected patches, each method at its own 1% false-alarm threshold. Most
3 dB patches light up after the boxcar (43%) and the DCT baseline (38%); after Noise2Noise (22%)
many stay dark. This is the operating-point loss in one picture.

### Fabrication check

![A flat field and injected point targets through boxcar and Noise2Noise](figures/fabrication.png)

Two inputs where the answer is known (`src/fabrication.py`), all 7 passes, 116 point targets each:

| method | flat field: pixels > 1 dB off (%) | +20 dB point target: power kept (%) |
|---|---|---|
| boxcar 5×5 | 2.9 [1.8, 4.0] | 100, spread into a 5×5 square |
| DCT threshold 2.7σ | **1.7** [0.9, 2.6] | **14.0** [13.7, 14.3]: erased |
| Noise2Noise | 8.3 [6.8, 10.0] | 70.7 [70.6, 70.7], kept sharp |

* **Flat field (top row):** a constant scene carrying this pass's real speckle, so any structure in
  the output was invented. Noise2Noise turns isolated bright speckle peaks into **fake point
  targets**. The DCT baseline invents faint vertical streaks: it assumes white noise, but the
  speckle is correlated between neighbouring pixels, most strongly down columns.
* **Point targets (bottom row):** the DCT baseline **erases** them. A single bright pixel spreads
  over all 64 DCT coefficients of its patch, each too small to pass the threshold. That lost power
  is why its output is 0.33 dB too dark. Noise2Noise keeps points sharp; the boxcar keeps their
  power but blurs them into squares.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                     # core environment: no PyTorch needed
uv run python reproduce.py  # ~15 s
```

`reproduce.py` runs on the committed sample (`sample/current`, the 7 winter test passes). It
despeckles the folder with the command-line tool, scores raw, boxcar, the DCT baseline and Noise2Noise, runs the
fabrication check, writes all three figures and `outputs/results.md`, and checks its numbers
against the committed run in `results/results.json`.

**Despeckle your own GeoTIFFs** (single-band, linear gamma0, for example OPERA RTC-S1 `*_VV.tif`):

```bash
uv run python src/despeckle_cli.py path/to/folder outputs/my_run                   # Noise2Noise
uv run python src/despeckle_cli.py path/to/folder outputs/my_dct --method dct      # classical baseline
uv run python src/despeckle_cli.py path/to/folder outputs/my_box --method boxcar   # plain averaging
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
uv run python src/tune_boxcar.py                               # pick the boxcar window on val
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
  filters.py          the DCT-threshold baseline and the boxcar
  evaluate.py         reference, operating point, error, bias, bootstrap
  fabrication.py      flat-field and point-target check
  failure.py          the missed-changes failure crop
  n2n.py, n2n_data.py Noise2Noise model, loss, training data
  tune_dct.py, tune_boxcar.py   tuning on the validation box
  export_onnx.py      ONNX export and parity check
  fetch_s1_rtc.py, make_box_stack.py   data download and cropping
tests/test_evaluate.py
sample/current/       the 7 test passes (1.2 MB)
models/n2n_unet16.onnx
results/, figures/    the committed run behind every number above
docs/                 proposal source, project log, references, data licence
exploration/          scripts behind the exploratory figures (noise, references, filters)
```

## Data and licence

**Contains modified Copernicus Sentinel data 2025.** OPERA L2 RTC-S1 v1 (NASA/JPL), distributed by the
ASF DAAC: <https://doi.org/10.5067/SNWG/OPERA_L2_RTC-S1_V1>. Burst T013-026582-IW2, VV, all 31
acquisitions of 2025. The raw data is not in this repository; the commands above download it.
Licence terms: `docs/ASF_TERMS_OF_SERVICE.md`.
