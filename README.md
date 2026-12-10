# Self-supervised despeckling of Sentinel-1 radar over farmland

EE 513 Project 3, Track C (scientific imaging without clean targets). Crow Crossman, Fall 2026.

![Before and after: one radar pass, the DCT-threshold baseline, the Noise2Noise output and the 6-pass reference](figures/before_after.png)

*Farmland west of Salem, OR, 2025-11-13, 3.4 km across. From left: one radar pass, the
DCT-threshold baseline, Noise2Noise (the deployed ONNX model), and the mean of six other passes
(the reference).*

## 1. Problem

Every synthetic aperture radar (SAR) image carries **speckle**: noise made by the radar itself,
from the random interference of the echoes of the many scatterers inside each pixel. It multiplies
the signal, $I = R\,n$, where $R$ is the reflectivity of the ground and $n$ is random with mean 1.
On this data it is about 1.6 dB per pixel, which swamps the 1-3 dB changes that rain, ploughing
and harvest make to a field.

No clean image of the same ground exists, so a despeckler can't be trained or tested against clean
targets. But Sentinel-1 revisits the same ground every 12 days with independent speckle, so two
passes are two noisy copies of nearly the same scene: the setting for **Noise2Noise**. This project
compares a Noise2Noise network against a tuned classical baseline (DCT hard thresholding) on one
question: **after despeckling, can a field-scale change between two passes be spotted, without
flagging changes that aren't there?** It also measures what each method invents or erases.

## 2. Results

Test box: 212 × 223 px (6.4 × 6.7 km) of farmland west of Salem, OR; the 7 winter passes of 2025,
21 pairs. Mean [95% bootstrap interval]. Definitions in [Methods](#3-methods).

**Table 1. Change detection at 1% false alarms, and closeness to the reference**

| method | 2 dB change caught (%) | 3 dB change caught (%) | 1% threshold (dB) | MAE vs reference (dB) | output too dark by (dB) |
|---|---|---|---|---|---|
| no filter | 3.3 [2.8, 3.7] | 7.7 [6.9, 8.4] | 6.19 [6.03, 6.34] | 1.47 [1.35, 1.62] | 0.00 |
| DCT threshold, $\kappa = 2.7$ | **10.5** [8.1, 13.0] | **32.6** [29.9, 35.4] | **3.24** [3.05, 3.39] | 1.16 [1.07, 1.26] | 0.33 [0.32, 0.33] |
| Noise2Noise | 6.0 [4.9, 7.1] | 18.5 [16.7, 20.4] | 3.56 [3.43, 3.66] | **1.13** [1.05, 1.21] | −0.03 [−0.06, 0.00] |

1 dB changes are out of reach for every method (at most 2.1% caught). Full table, including 1 dB:
`results/results.md`.

**Table 2. Fabrication check: known answers injected into the real passes** (all 7 passes, 116 point targets each)

| method | flat field: pixels more than 1 dB off (%) | +20 dB point target: power kept (%) |
|---|---|---|
| DCT threshold | **1.7** [0.9, 2.6] | 14.0 [13.7, 14.3]: **erased** |
| Noise2Noise | 8.3 [6.8, 10.0]: **invented points** | **70.7** [70.6, 70.7], kept sharp |

**What the tables say**

* **Both despecklers bring the image much closer to the reference** than doing nothing (MAE 1.16
  and 1.13 dB against 1.47 dB), and their intervals overlap almost completely: on closeness they are
  tied. Noise2Noise is unbiased; the DCT output is 0.33 dB too dark because it erases bright points.
* **At the operating point, Noise2Noise is the worse change detector:** it catches 18.5% of 3 dB
  change against 32.6% for the DCT. It keeps the real texture inside fields, so its output varies
  more from pass to pass and its 1% threshold has to sit higher. At that threshold the DCT flags
  33 [30, 35] times as many pixels per km² of changed ground as of unchanged ground; Noise2Noise
  19 [17, 20] times. The ranking holds at every false-alarm rate (Figure 2).
* **The two methods fail in opposite ways:** the DCT threshold erases point targets, and Noise2Noise
  invents them from speckle peaks.
* **The lesson:** recovering the ground and detecting change are different goals. The despeckler
  closest to the reference is the worse change detector.

![ROC curves zoomed to the strict end, in flagged pixels per km2](figures/roc.png)

*Figure 2. ROC curves at the strict end: flagged pixels per km² of changed ground against per km² of
unchanged ground, as the threshold moves from strict (left) to loose. The dashed line is the 1%
operating point, 11 false-alarm pixels per km². The full curves are in the
[supplement](#full-roc-curves).*

![Largest 1, 2 and 3 dB injected changes, pixel by pixel: caught by both methods, only the DCT, only Noise2Noise, or neither](figures/failure_missed_changes.png)

*Figure 3. Failure analysis: the largest injected change of each size in one pair (Oct 20 and
Nov 1), pixel by pixel, each method at its own 1% threshold. At 1 and 2 dB both methods miss nearly
everything. At 3 dB both catch 28% of the field, the DCT alone another 40%, Noise2Noise alone 1%:
when they disagree it is almost always the DCT that found the change. Both miss pixels along the
edge of a changed field, because both borrow from neighbouring pixels. These are the largest
objects of this one pair, not a random sample. Full map of every object:
`exploration/failure_agreement.py`.*

![A flat field and injected point targets through the DCT threshold and Noise2Noise](figures/fabrication.png)

*Figure 4. Fabrication check. Top: a flat field carrying a real pass's speckle; any structure is
invented. Noise2Noise turns isolated speckle peaks into fake points; the DCT invents faint vertical
streaks, because it treats the noise as independent between pixels while the real speckle is
correlated down the columns. Bottom: +20 dB point targets. The DCT spreads each over all 64
coefficients of its patch, each too weak to survive the threshold, so they fade; Noise2Noise keeps
them sharp.*

## 3. Methods

### Data and notation

* **Product:** OPERA L2 RTC-S1 v1 (NASA/JPL, via the ASF DAAC): radiometrically calibrated
  backscatter $\gamma^0$ in linear power, with no speckle filter. Burst T013-026582-IW2, **VV
  polarisation**, 30 m pixels on the same map grid for all 31 passes of 2025.
* **Boxes:** the *test box* (every reported number), a separate *validation box* (every tuning
  choice), and the rest of the burst for training, with both boxes and a 32 px buffer held out.
* **Test images:** the 7 passes of the quiet winter run, Oct 20 to Dec 31 ($T = 7$), giving 21
  pairs $(a, b)$. Why winter: [supplement](#why-the-winter-passes-are-the-test-images).
* **Decibels:** $\mathrm{dB}(x) = 10\log_{10} x$.

### Speckle model

For a pixel with reflectivity $R$, the measured intensity is $I = R\,n$, with fully developed
speckle following a unit-mean Gamma distribution with $L$ equivalent looks:

$$
p(n) = \frac{L^L n^{L-1} e^{-Ln}}{\Gamma(L)}, \qquad \mathbb{E}[n] = 1, \qquad \mathrm{Var}[n] = \frac{1}{L}.
$$

Taking logs makes the noise additive, $\ln I = \ln R + \ln n$, with a spread that does not depend on
$R$:

$$
\mathbb{E}[\ln n] = \psi(L) - \ln L, \qquad \mathrm{Var}[\ln n] = \psi'(L),
$$

where $\psi$ and $\psi'$ are the digamma and trigamma functions. For this data $L \approx 7.8$, so
$\sigma = \sqrt{\psi'(L)} = 0.37$ nepers (1.6 dB) and $\mathbb{E}[\ln n] = -0.065$ nepers (−0.28 dB):
averaging in the log domain comes out too dark unless that offset is added back.

### Reference

There is no ground truth, so each test pass $t$ is compared with the mean of the **other six** winter
passes, in linear power:

$$
\bar I_t = \frac{1}{T-1}\sum_{s \ne t} I_s .
$$

A pass is never part of its own reference, and no denoiser output is used as one. Averaging six
passes leaves an estimated $1.6/\sqrt 6 \approx 0.65$ dB of speckle.

### Classical baseline: DCT hard thresholding

On $z = \ln I$, every overlapping $8\times 8$ patch $P$ is transformed with the orthonormal 2-D
discrete cosine transform, $\Theta = C P C^{\top}$, where $C$ is the $8\times8$ DCT-II matrix. Each
coefficient smaller than $\kappa\sigma$ is set to zero, except the patch mean $\Theta_{00}$:

$$
\hat\Theta_{uv} =
\begin{cases}
\Theta_{uv}, & |\Theta_{uv}| > \kappa\sigma \ \text{or}\ (u, v) = (0, 0) \\
0, & \text{otherwise}
\end{cases}
\qquad \hat P = C^{\top}\hat\Theta\, C .
$$

Because the transform is orthonormal, white noise of spread $\sigma$ stays $\sigma$ in every
coefficient, while real structure concentrates in a few large ones. Each pixel then averages the
estimates of all the patches $p$ that cover it, weighted by how few coefficients each kept
($N_p$), and the log offset is removed:

$$
\hat z(x) = \frac{\sum_p w_p \hat P_p(x)}{\sum_p w_p}, \quad w_p = \frac{1}{N_p}, \qquad
\hat I(x) = \exp\!\big(\hat z(x) - (\psi(L) - \ln L)\big).
$$

This is the core step of BM3D (Dabov et al., 2007), without BM3D's grouping of similar patches.
**Tuning:** $\kappa \in \{1, 1.5, 2, 2.7, 3.5\}$ was scored on the validation box by 2 dB detection
at 1% false alarms; $\kappa = 2.7$ won, and the grid brackets the peak (`results/dct_tuning.csv`).

### Self-supervised method: Noise2Noise

Two passes $I_a, I_b$ of unchanged ground share $R$ and have independent speckle. A network
$f_\theta$ is trained to predict $I_b$ from $I_a$; it cannot predict $I_b$'s speckle, so the best it
can learn is $R$ (Lehtinen et al., 2018). The network works in the log domain and predicts a
correction $\delta_\theta$:

$$
\hat R = f_\theta(I_a) = \exp\!\big(\ln I_a + \delta_\theta(x)\big), \qquad x = \frac{\ln I_a - \mu}{s},
$$

with $\mu = -2.31$, $s = 1.06$ from the training data. The loss is the Gamma negative
log-likelihood of the target $t = I_b$ (constants dropped), averaged with a mask $m$ that removes
pixels that really changed between the two passes:

$$
\ell(\hat R, t) = \ln \hat R + \frac{t}{\hat R}, \qquad
\mathcal{L}(\theta) = \frac{\sum_x m(x)\,\ell\big(\hat R(x), t(x)\big)}{\sum_x m(x)} .
$$

For fixed input, $\mathbb{E}_t[\ell]$ is minimised at $\hat R = \mathbb{E}[t] = R$, so the output is
unbiased in linear power with no log offset to correct. The mask is 0 where the 7×7-averaged log
ratio $r = \ln(\bar I_a / \bar I_b)$ is more than 3.5 robust standard deviations
($1.4826 \times$ median absolute deviation) from its median, grown by 3 px. The network is a
2-level U-Net with 116,753 parameters; training data and settings are in the
[supplement](#noise2noise-training-details). For deployment it is exported to ONNX and run with
onnxruntime by `src/despeckle_cli.py`, which tiles large images (512 px tiles, 32 px overlap).

### Operating point: change detection at a constant false-alarm rate

For each pair $(a, b)$, known changes are injected into pass $a$ **before** filtering: rectangles
6-20 px (180-600 m) on a side, each with a gain $g \in \{\pm1, \pm2, \pm3\}$ dB, placed on stable
ground (about 10% of it):

$$
I'_a(x) = I_a(x)\,10^{g(x)/10}.
$$

Multiplying the intensity is the same as multiplying the reflectivity, because speckle is
multiplicative. With $F$ a despeckler, the change statistic is

$$
d(x) = \big|\,\mathrm{dB}(F(I'_a))(x) - \mathrm{dB}(F(I_b))(x)\,\big| .
$$

Each method's threshold $\tau_F$ is set so that, over all 21 pairs of the uninjected passes, exactly
$\alpha = 1\%$ of the unchanged pixels $U$ exceed it, and the score is the fraction of injected
pixels of size $|g|$ that do:

$$
\frac{1}{|U|}\sum_{x \in U} \mathbf{1}\big[d(x) > \tau_F\big] = \alpha, \qquad
P_D(|g|) = \frac{1}{|C_{|g|}|}\sum_{x \in C_{|g|}} \mathbf{1}\big[d(x) > \tau_F\big].
$$

Fixing $\alpha$ and maximising detection is the Neyman-Pearson criterion, the standard way radar
detectors are designed and compared (constant false alarm rate, CFAR). It is chosen because acting
on a change that is not there is assumed to cost more than missing one.

**Unchanged pixels** $U$ are pixels outside the injected rectangles that are also *stable*: the
variance over the 7 winter passes of the log of their 5×5 local mean, $v(x)$, is below the
$\chi^2_{T-1}$ 99% point relative to the box median,

$$
v(x) \le \frac{\chi^2_{T-1}(0.99)}{\chi^2_{T-1}(0.5)}\,\operatorname{median}_x v ,
$$

with the unstable set grown by 2 px. This keeps real winter change (about 1-1.5% of pixels) from
setting the threshold. It is built from the raw passes only, so every method is scored on the same
pixels: 82% of the test box, 34,613 unchanged pixels per pair.

**Known answer (the test):** for raw passes of unchanged ground, $I_a / I_b \sim F(2L, 2L)$, so the 1%
threshold has the closed form

$$
\tau_{\text{raw}} = \mathrm{dB}\!\left(F^{-1}_{2L,2L}(1 - \alpha/2)\right),
$$

which `tests/test_evaluate.py` checks `evaluate()` against on simulated speckle. On the real test
box the raw threshold is 6.19 dB, against 6.0 dB from theory.

### Closeness to the reference

$$
\mathrm{MAE} = \frac{1}{|V|}\sum_{x \in V}\big|\mathrm{dB}(\hat I_t(x)) - \mathrm{dB}(\bar I_t(x))\big|, \qquad
\mathrm{bias} = \mathrm{dB}\big(\langle I_t \rangle\big) - \mathrm{dB}\big(\langle \hat I_t \rangle\big),
$$

where $V$ is the valid pixels and $\langle\cdot\rangle$ the mean over the box. A positive bias means
the output is too dark.

### Uncertainty

95% percentile bootstrap intervals with 4,000 resamples: over the 21 pairs for detection and
thresholds, over the 7 dates for bias, and over dates and 32 × 32 px blocks at once (a two-way
bootstrap) for MAE. The pairs share passes, so they are not independent, and the intervals are
probably somewhat too narrow.

### Fabrication check

* **Flat field:** $\tilde n_t = (I_t / \bar I_t)$ divided by its own 15×15 local mean is this pass's
  real speckle with the scene removed; $c\,\tilde n_t$, with $c$ the box median, is a constant scene.
  Score: the share of output pixels more than 1 dB from the output's median.
* **Point targets:** single pixels $A = 100 \times$ (local 5×5 mean of the reference), i.e. +20 dB,
  are added on a jittered 14 px grid of stable sites. Score: the share of the added power still in
  the 7×7 window around each point,

$$
\rho = \frac{\sum_{7\times7}\big(F(I + A\,\delta) - F(I)\big)}{A},
$$

  so $\rho = 1$ keeps the target and $\rho = 0$ erases it.

## 4. Supplement

### Definitions

* **Pass:** one Sentinel-1 acquisition of the burst; the same ground is revisited every 12 days.
* **Equivalent number of looks ($L$):** how many independent speckle samples a pixel effectively
  averages. More looks means less speckle.
* **False alarm (false positive):** a pixel flagged as changed where the ground did not change.
  **Miss (false negative):** a changed pixel that isn't flagged. **Detection rate (true positive
  rate):** the share of changed pixels flagged.
* **ROC curve:** detection rate against false-alarm rate as the threshold sweeps from strict to
  loose; top left is perfect, the diagonal is guessing. The **elbow** is the point closest to the
  top-left corner, where a false alarm and a miss would cost the same.
* **Per km²:** one km² holds 1,111 pixels of 30 m, so the 1% operating point is 11 false-alarm pixels
  per km² of unchanged ground.
* **U-Net:** a neural network that shrinks the image to see wider context, then expands it back, with
  shortcuts that carry fine detail across.
* **ONNX / onnxruntime:** a standard file format for trained networks, and a small library that runs
  it without the training framework (PyTorch).
* **Fabrication:** detail in the output that isn't on the ground, either invented (fake points,
  streaks) or erased (real points removed).

### The noise, measured on this data

| property | value | how it was measured (`exploration/`) |
|---|---|---|
| speckle spread per pass | about 1.6 dB | residual of two unchanged passes ÷ √2 (2.08 / √2); matches $\sqrt{\psi'(7.8)}$ |
| spread against brightness | constant in dB (1.55-1.73 dB); grows 6.4× from dark to bright ground in linear units | 12 brightness groups against the 6-pass reference (`linear_vs_log.py`) |
| equivalent number of looks $L$ | 7.8 (9-10.5 from a Gamma fit to a stable pair's residual) | averages of the stable 5- and 7-pass runs (`residual_histogram.py`) |
| correlation between neighbours | 0.24 down columns, 0.10 along rows at 1 px; about 0.03 at 2 px | residual of two unchanged passes |

The correlation comes from image formation: each 30 m pixel is resampled from overlapping radar
measurements. It is strongest down the columns, likely because Sentinel-1's near-polar orbit runs
roughly north-south and its resolution is coarser along track. VV and VH are processed the same way,
so the same correlation is expected in VH. VV was chosen because it responds most to soil moisture
and surface roughness.

### Why the winter passes are the test images

![Change between consecutive passes over 2025, and the quietest winter pair beside the busiest pair](figures/winter_stability.png)

For each pair of passes 12 days apart, the bar is the share of test-box pixels that changed by more
than speckle alone explains (outside the 99% band of the $F(2L, 2L)$ ratio, so 1% by chance). Rain
on dry soil and the drying that follows make May, June-July and September jump to 9-18%. The winter run
(blue) stays at 0.8-1.9% for every pair, 1.2% on average against 4.6% for the rest of the year:
off-season fields, and soil already saturated so that even heavy winter rain changes little. Late
March and July-August are similarly quiet, but the winter run is the longest quiet stretch (7
passes), which the leave-one-out reference needs (`exploration/winter_stability.py`).

### Full ROC curves

![Full ROC curves, rates per pixel](figures/roc_full.png)

*Rates per pixel; the dots are each method's elbow. The DCT and Noise2Noise elbows sit at 17% and
21% false alarms (3 dB): about one unchanged pixel in six flagged, far too many for decisions, which
is why the operating point is set much stricter.*

At the 1% operating point the slope of each curve is about 17 (DCT) and 14 (Noise2Noise). With about
10% of the test ground changed, choosing 1% corresponds to treating a false alarm as about twice as
costly as a miss; if real change were rarer, the same 1% would be a stricter choice than the costs
alone justify (`exploration/elbow_methods.py`).

### Robustness checks

* **Reference choice:** against the mean of all 30 other passes of the year instead of the six other
  winter passes, every MAE moves by at most 0.05 dB (DCT 1.16 → 1.16, Noise2Noise 1.13 → 1.18, no
  filter 1.47 → 1.51) and DCT and Noise2Noise stay tied. The two references differ by 0.79 dB on
  average (`exploration/reference_choice.py`). Detection does not use the reference.
* **Another detection metric:** the intersection over union of the flagged and injected areas at the
  1% threshold gives the same ranking, 0.256 for the DCT against 0.145 for Noise2Noise on 3 dB
  changes (`exploration/iou_check.py`).
* **Brighter against darker changes:** over all 21 pairs the DCT catches +3 and −3 dB changes about
  equally (31.9% and 33.1%); Noise2Noise catches brighter ones slightly more (21.4% and 16.3%).

### Noise2Noise training details

One training run, on 2026-11-29, on a laptop CPU (`src/n2n_data.py`, `src/n2n.py`; log in
`results/n2n_unet16_train.log`, curve in `results/n2n_unet16_history.json`).

| training data | |
|---|---|
| source | burst T013-026582-IW2 (VV, 30 m), all 31 passes of 2025: ocean edge, Coast Range forest, Willamette Valley farmland |
| held out | the test box, the validation box and an earlier vineyard test box, each grown by a 32 px buffer |
| training area | 1.78 M pixels with data on all 31 dates (about 63% of the burst rectangle has no radar data) |
| pairs | the quietest 25% of the 465 pairs of passes: **117 pairs**, each with at most 4.1% of pixels changed (a fixed 2% cut kept only 6). All 31 dates appear |
| change masking | about 9% of pixels per patch (see [Methods](#self-supervised-method-noise2noise)) |
| augmentation | horizontal and vertical flips, and swapping input and target. No 90° rotations: the speckle is more correlated down columns than along rows |

| model and settings | |
|---|---|
| network | 2-level U-Net, 16 base channels (up to 64), ReLU, 116,753 parameters, about 44 px receptive field; the output layer starts at zero, so training starts from the identity |
| optimiser | Adam, peak learning rate 0.002, one-cycle schedule (5% warm-up) |
| batch | 16 patches of 96 × 96 px |
| length | 4,000 steps (64,000 patches, about 2.8 passes over the 117 pairs × 1.78 M pixels), 30 min on 4 CPU threads, seed 0 |
| checkpoint | chosen by validation loss (all 21 winter pairs of the validation box, both directions), every 250 steps: −1.081 with no filter, −1.136 at step 2,000, best −1.137 at step 4,000 |

**Compared with the original Noise2Noise network** (Lehtinen et al., 2018, appendix A):

| | original paper | this project |
|---|---|---|
| network | U-Net, 5 down-sampling levels, 48 channels in the encoder and 96 in the decoder, leaky ReLU; about 0.99 M parameters for one-channel images (a 30-layer RED30 network was used only for the first Gaussian-noise test) | U-Net, 2 levels, 16-64 channels, ReLU; 116,753 parameters (about 8.5× smaller) |
| training data | 256 × 256 crops from the 50,000 ImageNet validation photos, synthetic noise | 96 × 96 crops from 117 pairs of real radar passes, real speckle |
| noise | synthetic, independent from pixel to pixel | real, correlated over about one pixel |
| loss | matched to the noise: L2 (mean), L1 (median), annealed "L0" (mode) | Gamma likelihood, whose minimum is the mean in linear power |
| optimiser | Adam, learning rate 0.001, constant then a short ramp-down; batch of 4 | Adam, peak learning rate 0.002, one-cycle schedule; batch of 16 |

**Limits.** The hyperparameters were set once, not tuned (only the checkpoint was chosen on
validation), and there is a single run, so run-to-run spread is unknown. The training strip has few
bright reflectors (the brightest 0.1% of training pixels are 3.7 dB above the mean), which fits the
model's poor behaviour on cities in an earlier test. Training covers all seasons; the test is
winter only.

### Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                     # core environment: no PyTorch needed
uv run python reproduce.py  # ~15 s
```

`reproduce.py` runs on the committed sample (`sample/current`, the 7 winter test passes). It
despeckles the folder with the command-line tool, scores no filter, the DCT baseline and
Noise2Noise, runs the fabrication check, writes the figures and `outputs/results.md`, and checks its
numbers against the committed run in `results/results.json`. The ROC figures and the threshold
intervals come from `exploration/roc_standard_and_objects.py` and `exploration/threshold_ci.py`.

**Despeckle your own GeoTIFFs** (single-band, linear $\gamma^0$, for example OPERA RTC-S1 `*_VV.tif`):

```bash
uv run python src/despeckle_cli.py path/to/folder outputs/my_run                   # Noise2Noise
uv run python src/despeckle_cli.py path/to/folder outputs/my_dct --method dct      # classical baseline
```

Outputs keep the input's map projection and size; no-data pixels stay NaN.

**Test:** `uv run pytest`. One known-answer test on the core function, `evaluate()`: on simulated
speckle the 1% threshold must match the $F(2L, 2L)$ closed form, and the DCT threshold must lower
it.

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

### Repository layout

```
reproduce.py          one-command reproduction on the sample
src/
  despeckle_cli.py    the deployed tool (onnxruntime)
  filters.py          the DCT-threshold baseline
  evaluate.py         reference, operating point, error, bias, bootstrap
  fabrication.py      flat-field and point-target check
  failure.py          the failure-analysis figure
  n2n.py, n2n_data.py Noise2Noise model, loss, training data
  tune_dct.py         tuning on the validation box
  export_onnx.py      ONNX export and parity check
  fetch_s1_rtc.py, make_box_stack.py   data download and cropping
tests/test_evaluate.py
sample/current/       the 7 test passes (1.2 MB)
models/n2n_unet16.onnx
results/, figures/    the committed run behind every number above
docs/                 proposal source, project log, references, data licence
exploration/          scripts behind the exploratory figures and robustness checks
```

### Project history

A first version was built Nov 19-29, 2026, outside version control. This repository restarts from
Dec 5, 2026, rebuilding the project step by step from that version, with the DCT baseline added and
a bug in the fabrication check fixed (`docs/PROJECT_LOG.md`).

### References

* Lehtinen, J. et al. (2018). Noise2Noise: Learning image restoration without clean data. *Proc.
  ICML*, PMLR 80, 2965-2974.
* Dabov, K., Foi, A., Katkovnik, V. & Egiazarian, K. (2007). Image denoising by sparse 3-D
  transform-domain collaborative filtering. *IEEE Trans. Image Processing* 16(8), 2080-2095.
  doi:10.1109/TIP.2007.901238
* OPERA L2 RTC-S1 v1 (NASA/JPL), distributed by the ASF DAAC. doi:10.5067/SNWG/OPERA_L2_RTC-S1_V1

### Data and licence

**Contains modified Copernicus Sentinel data 2025.** OPERA L2 RTC-S1 v1 (NASA/JPL), distributed by
the ASF DAAC: <https://doi.org/10.5067/SNWG/OPERA_L2_RTC-S1_V1>. Burst T013-026582-IW2, VV, all 31
acquisitions of 2025. The raw data is not in this repository; the commands above download it.
Licence terms: `docs/ASF_TERMS_OF_SERVICE.md`.
