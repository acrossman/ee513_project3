"""
The evaluation every despeckler goes through (raw, DCT threshold, Noise2Noise).

Test images: the 7 dates of the stable winter run (Oct 20 - Dec 31 2025) of a box.
Reference:   for test date t, the mean of the OTHER six raw winter dates. A test image is
             never part of its own reference, and no denoiser output is used as a reference.

Metrics (inputs are LINEAR intensity; dB = 10 log10):
  * operating point: change detection between two winter dates. The threshold on
    |dB(date a) - dB(date b)| is set so that 1% of unchanged pixels are flagged (1% false
    alarms). Known +/-1, 2, 3 dB changes are injected into field-sized patches of date a
    BEFORE filtering; the score is the fraction of patch pixels flagged.
  * mae_db:  mean |dB(filtered) - dB(reference)|, fidelity to the reference.
  * bias_db: dB(mean input) - dB(mean output); positive means the filter darkens the image.

Uncertainty: 95% bootstrap intervals, over dates x 32 px blocks for MAE, over dates for bias,
and over the 21 date pairs for detection.
"""
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WINTER = ["20251020", "20251101", "20251113", "20251125", "20251207", "20251219", "20251231"]
FAR = 0.01
GAINS_DB = (-3, -2, -1, 1, 2, 3)

BOXES = {
    # name: (stack file in data/stacks, role)
    "val": ("T013-026582-IW2_VV_val", "validation: tune the DCT threshold, pick the Noise2Noise checkpoint"),
    "current": ("T013-026582-IW2_VV_2025", "test: farmland west of Salem, OR"),
}


# ----------------------------------------------------------------------------- data

def load_box(name, data=ROOT / "data"):
    """Winter-run stack of one box from data/stacks (needs the full download)."""
    z = np.load(data / "stacks" / f"{BOXES[name][0]}.npz")
    dates = [str(d) for d in z["dates"]]
    idx = [dates.index(d) for d in WINTER]
    return make_box(name, z["img"][idx], z["mask"][idx], WINTER)


def make_box(name, img, mask, dates):
    """The box dict evaluate() expects, from a (T, H, W) linear stack and its masks."""
    img = np.asarray(img, np.float64)
    valid = np.all(np.isfinite(img) & (img > 0), axis=0) & np.all(np.asarray(mask) == 0, axis=0)
    return {"name": name, "img": img, "valid": valid, "stable": stable_mask(img, valid), "dates": list(dates)}


def stable_mask(img, valid, win=5, q=0.99, dilate=2):
    """
    Pixels whose backscatter did not really change over the winter run.

    Even "stable" winter pairs have ~1-1.5% of pixels with real change (rain, ploughing),
    more than the 1% false-alarm budget, so without this mask the threshold would be set by
    real change instead of by speckle. Test: the variance over the T dates of log(5x5 local mean),
    against its median over the box (~ s^2 chi2(T-1)/(T-1) for a stable pixel); above the
    chi2 99% point the pixel is unstable, then the unstable set is grown by 2 px.
    Built from the raw data only, so every method is scored on the same pixels.
    """
    from scipy import ndimage, stats
    T = img.shape[0]
    x = np.where(valid, img, np.nanmedian(img))
    lg = np.log(np.stack([ndimage.uniform_filter(x[t], win, mode="reflect") for t in range(T)]))
    v = lg.var(axis=0, ddof=1)
    k = stats.chi2(T - 1).ppf(q) / stats.chi2(T - 1).median()
    unstable = ndimage.binary_dilation(v > k * np.median(v[valid]), iterations=dilate)
    return valid & ~unstable


def loo_reference(img):
    """For each date t, the mean of the other dates (linear power)."""
    T = img.shape[0]
    s = np.nansum(img, axis=0)
    return np.stack([(s - img[t]) / (T - 1) for t in range(T)])


# ----------------------------------------------------------------------------- statistics

def db(x):
    return 10.0 * np.log10(x)


def block_slices(shape, b=32):
    H, W = shape
    return [(slice(r, r + b), slice(c, c + b)) for r in range(0, H - b + 1, b) for c in range(0, W - b + 1, b)]


def bootstrap_mean(values, n=4000, seed=0):
    """Mean and 95% percentile interval of a 1-D sample."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_2way(cells, n=4000, seed=0):
    """Mean and 95% interval of a (dates, blocks) table, resampling rows and columns."""
    a = np.asarray(cells, float)
    rng = np.random.default_rng(seed)
    R, C = a.shape
    out = np.empty(n)
    for k in range(n):
        out[k] = np.nanmean(a[rng.integers(0, R, R)][:, rng.integers(0, C, C)])
    return float(np.nanmean(a)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ----------------------------------------------------------------------------- change injection

def make_patches(shape, valid, rng, frac=0.2, smin=6, smax=20, gap=3, gains=GAINS_DB):
    """
    Field-sized rectangles (6-20 px = 180-600 m a side), non-overlapping, covering about
    `frac` of the valid area, each given a gain cycling through `gains` (dB).
    Returns a dB-gain map (0 outside patches) and a patch-id map (-1 outside).
    """
    H, W = shape
    gain = np.zeros(shape)
    pid = -np.ones(shape, int)
    taken = ~valid.copy()
    target = frac * valid.sum()
    k = misses = covered = 0
    while covered < target and misses < 300:
        h, w = rng.integers(smin, smax + 1, 2)
        r, c = rng.integers(0, H - h), rng.integers(0, W - w)
        r0, r1, c0, c1 = max(0, r - gap), min(H, r + h + gap), max(0, c - gap), min(W, c + w + gap)
        if taken[r0:r1, c0:c1].any():
            misses += 1
            continue
        misses = 0
        covered += h * w
        taken[r0:r1, c0:c1] = True
        gain[r:r + h, c:c + w] = gains[k % len(gains)]
        pid[r:r + h, c:c + w] = k
        k += 1
    return gain, pid


def inject(img, gain_db):
    """Scale the reflectivity inside the patches. Speckle is multiplicative, so scaling the
    noisy intensity is the same as scaling the reflectivity underneath it."""
    return img * 10.0 ** (gain_db / 10.0)


# ----------------------------------------------------------------------------- one method, one box

def evaluate(box, method, seed=0, keep=False):
    """
    Score `method` (a function linear -> linear, or None for the raw images) on one box.
    Returns a dict of (mean, ci_low, ci_high) metrics; keep=True adds the filtered stack.
    """
    img, valid = box["img"], box["valid"]
    T = img.shape[0]
    f = (lambda x: x) if method is None else method
    filt = np.stack([f(img[t]) for t in range(T)]).astype(np.float64)
    ref = loo_reference(img)
    ok = valid & np.all(np.isfinite(filt) & (filt > 0), axis=0)

    # fidelity: error against the leave-one-out reference, per date x 32 px block
    err = np.abs(db(np.where(ok, filt, 1)) - db(np.where(ok, ref, 1)))
    blks = block_slices(img.shape[1:])
    cells = np.array([[err[t][b][ok[b]].mean() if ok[b].mean() > 0.5 else np.nan for b in blks] for t in range(T)])
    mae = bootstrap_2way(cells, seed=seed)
    bias = bootstrap_mean([db(img[t][ok].mean()) - db(filt[t][ok].mean()) for t in range(T)], seed=seed)

    # operating point: threshold at 1% false alarms over all clean winter pairs (stable pixels)
    st = ok & box.get("stable", ok)
    pairs = list(itertools.combinations(range(T), 2))
    clean = np.concatenate([np.abs(db(filt[a][st]) - db(filt[b][st])) for a, b in pairs])
    thr = float(np.quantile(clean, 1 - FAR))

    # inject known changes into date a, filter, and count how many patch pixels get flagged
    det = {g: [] for g in (1, 2, 3)}
    rng = np.random.default_rng(seed)
    for a, b in pairs:
        gain, _ = make_patches(img.shape[1:], st, rng)
        fa = f(inject(img[a], gain)).astype(np.float64)
        good = ok & np.isfinite(fa) & (fa > 0)
        flag = np.abs(db(np.where(good, fa, 1)) - db(np.where(good, filt[b], 1))) > thr
        for g in (1, 2, 3):
            det[g].append(flag[good & (np.abs(gain) == g)].mean())

    res = {"mae_db": mae, "bias_db": bias, "threshold_db": thr,
           **{f"det_{g}db": bootstrap_mean(det[g], seed=seed) for g in (1, 2, 3)},
           "n_dates": T, "n_pairs": len(pairs), "n_valid_px": int(ok.sum())}
    if keep:
        res["_filtered"] = filt
    return res


# ----------------------------------------------------------------------------- output helpers

NOTICE = "Contains modified Copernicus Sentinel data 2025 (OPERA L2 RTC-S1, NASA/JPL, via ASF DAAC)"


def add_notice(fig):
    """The licence notice every figure derived from the data must carry."""
    fig.text(0.995, 0.003, NOTICE, ha="right", va="bottom", fontsize=6, color="0.35")


def fmt(ci, nd=2, pct=False):
    m, lo, hi = ci
    k = 100 if pct else 1
    return f"{k*m:.{nd}f} [{k*lo:.{nd}f}, {k*hi:.{nd}f}]"


def save_json(obj, path):
    clean = {k: v for k, v in obj.items() if not k.startswith("_")} if isinstance(obj, dict) else obj
    Path(path).write_text(json.dumps(clean, indent=2, default=float))
