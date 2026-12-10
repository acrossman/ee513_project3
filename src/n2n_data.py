"""
Training data for Noise2Noise: the whole burst T013-026582-IW2, all 31 dates, minus the
test and validation boxes.

  * Held out: the test box (current) and the validation box (val), each grown by BUFFER px
    so no training patch even touches them. A third area (Eola Hills vineyards) was also held
    out for a test that is not part of this version; it stays out so the committed model
    can be rebuilt exactly.
  * Pairs: Noise2Noise needs two looks at the SAME reflectivity with independent noise.
    Speckle is independent between passes; reflectivity is not always the same (rain,
    ploughing). Each of the 465 date pairs is scored on the training area itself with
    the F(2L, 2L) ratio test (change_fraction below). Over the whole burst even the best
    pair has ~1.8% of pixels outside the band (vs 1% by chance; Coast Range slopes and
    forest don't match the farmland speckle calibration), so a fixed cut-off keeps almost
    nothing (6 pairs at 2%). Instead the quietest PAIR_QUANTILE of pairs is kept, and the
    remaining field-scale changes are masked pixel by pixel during training (n2n.py).

Usage (writes data/stacks/<burst>_train.npz, ~5 min):
  uv run python src/n2n_data.py
"""
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from scipy import stats  # noqa: E402

from evaluate import ROOT  # noqa: E402
from fetch_s1_rtc import parse_ur  # noqa: E402

BURST = "T013-026582-IW2"
BUFFER = 32
PAIR_QUANTILE = 0.25
L = 7.8  # equivalent number of looks of the speckle, measured on uniform winter fields

# held-out windows in burst pixels: (name, row0, row1, col0, col1), before the buffer
HELD_OUT = [("val", 912, 1140, 2484, 2698),
            ("current", 854, 1077, 2715, 2927),
            ("vineyard", 749, 973, 2269, 2483)]


def change_fraction(i1, i2, L, alpha=0.01):
    """
    Fraction of pixels whose ratio I1/I2 lies outside what speckle alone allows. With the
    same reflectivity and independent L-look speckle, I1/I2 ~ F(2L, 2L), so about `alpha`
    of pixels fall outside the two-sided band by chance; more than that means real change.
    """
    ok = np.isfinite(i1) & (i1 > 0) & np.isfinite(i2) & (i2 > 0)
    q = i1[ok] / i2[ok]
    f = stats.f(2 * L, 2 * L)
    lo, hi = f.ppf(alpha / 2), f.ppf(1 - alpha / 2)
    return float(np.mean((q < lo) | (q > hi))), alpha


def burst_files(raw_dir, pol="VV"):
    best = {}
    for p in sorted(Path(raw_dir).glob(f"*_{pol}.tif")):
        stem = p.name[: -len(f"_{pol}.tif")]
        info = parse_ur(stem)
        if info["date"] not in best or info["prod"] > parse_ur(best[info["date"]])["prod"]:
            best[info["date"]] = stem
    return dict(sorted(best.items()))


def main():
    import rasterio
    raw = ROOT / "data" / "raw" / BURST
    files = burst_files(raw)
    dates = list(files)
    imgs, masks = [], []
    for d, stem in files.items():
        with rasterio.open(raw / f"{stem}_VV.tif") as ds:
            imgs.append(ds.read(1).astype(np.float32))
            tr = ds.transform
        with rasterio.open(raw / f"{stem}_mask.tif") as ds:
            masks.append(ds.read(1))
    img = np.stack(imgs)
    valid = np.all(np.isfinite(img) & (img > 0), axis=0) & np.all(np.stack(masks) == 0, axis=0)

    allowed = valid.copy()
    held = HELD_OUT
    for name, r0, r1, c0, c1 in held:
        allowed[max(0, r0 - BUFFER):r1 + BUFFER, max(0, c0 - BUFFER):c1 + BUFFER] = False
        print(f"held out {name}: rows {r0}:{r1}, cols {c0}:{c1} (+{BUFFER} px buffer)")
    print(f"valid on all dates: {valid.sum():,} px; training area: {allowed.sum():,} px")

    # score every pair on (a subsample of) the training area
    sub = allowed.copy()
    sub[::2, :] = False  # every other row is plenty for a fraction
    rows = []
    for a, b in itertools.combinations(range(len(dates)), 2):
        fr, _ = change_fraction(np.where(sub, img[a], np.nan), np.where(sub, img[b], np.nan), L)
        rows.append((dates[a], dates[b], fr))
    cut = float(np.quantile([fr for _, _, fr in rows], PAIR_QUANTILE))
    good = [(a, b) for a, b, fr in rows if fr <= cut]
    print(f"{len(good)} of {len(rows)} pairs kept (changed fraction <= {100*cut:.2f}%, the quietest "
          f"{100*PAIR_QUANTILE:.0f}%; best pair {100*min(fr for *_, fr in rows):.2f}%)")

    out = ROOT / "data" / "stacks" / f"{BURST}_train.npz"
    np.savez(out, img=img, allowed=allowed, dates=np.array(dates),
             pairs=np.array([(dates.index(a), dates.index(b)) for a, b in good]),
             transform=np.array(tuple(tr)[:6]))
    with open(ROOT / "data" / "stacks" / f"{BURST}_train_pairs.csv", "w") as fh:
        fh.write("date_a,date_b,changed_fraction,used\n")
        for a, b, fr in rows:
            fh.write(f"{a},{b},{fr:.4f},{int(fr <= cut)}\n")
    (ROOT / "data" / "stacks" / f"{BURST}_train.json").write_text(json.dumps(
        {"burst": BURST, "buffer_px": BUFFER, "pair_quantile": PAIR_QUANTILE, "pair_cut": cut, "L": L,
         "heldout": held, "n_pairs_used": len(good), "train_px": int(allowed.sum())}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
