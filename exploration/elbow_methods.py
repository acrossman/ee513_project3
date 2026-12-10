import sys
import itertools
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))
from evaluate import db, make_patches, inject
from filters import dct_threshold
from despeckle_cli import DCT_K, OnnxDespeckler, despeckle_array
from reproduce import load_sample

box = load_sample()
onnx = OnnxDespeckler()
methods = {"DCT threshold": lambda x: dct_threshold(x, DCT_K), "Noise2Noise": lambda x: despeckle_array(onnx.run, x)}
img, valid = box["img"], box["valid"]
T = img.shape[0]
pairs = list(itertools.combinations(range(T), 2))
fpr = np.unique(np.concatenate([np.logspace(-5, -2.5, 80), np.linspace(0.0025, 1, 400)]))
px_per_km2 = 1 / 0.03 ** 2


def kneedle(x, y):
    xs = (x - x.min()) / (x.max() - x.min())
    ys = (y - y.min()) / (y.max() - y.min())
    return int(np.argmax(ys - xs))


for name, f in methods.items():
    filt = np.stack([f(img[t]) for t in range(T)]).astype(np.float64)
    ok = valid & np.all(np.isfinite(filt) & (filt > 0), axis=0)
    stable = ok & box["stable"]
    unchanged = np.concatenate([np.abs(db(filt[a][stable]) - db(filt[b][stable])) for a, b in pairs])
    rng = np.random.default_rng(0)
    changed = []
    for a, b in pairs:
        gain, _ = make_patches(img.shape[1:], stable, rng)
        fa = f(inject(img[a], gain)).astype(np.float64)
        good = ok & np.isfinite(fa) & (fa > 0)
        diff = np.abs(db(np.where(good, fa, 1)) - db(np.where(good, filt[b], 1)))
        changed.append(diff[good & (np.abs(gain) == 3)])
    values = np.concatenate(changed)
    thresholds = np.quantile(unchanged, 1 - fpr)
    tpr = np.array([np.mean(values > t) for t in thresholds])

    corner = int(np.argmin(np.hypot(fpr, 1 - tpr)))
    youden = int(np.argmax(tpr - fpr))
    zoom = fpr * px_per_km2 <= 100
    knee_zoom = kneedle(fpr[zoom] * px_per_km2, tpr[zoom] * px_per_km2)
    i1 = int(np.argmin(np.abs(fpr - 0.01)))
    slope_1pct = (tpr[i1 + 3] - tpr[i1 - 3]) / (fpr[i1 + 3] - fpr[i1 - 3])
    print(f"{name}, 3 dB changes:")
    print(f"  closest to the top-left corner:     {100 * fpr[corner]:5.1f}% false alarms, {100 * tpr[corner]:4.1f}% caught, threshold {thresholds[corner]:.2f} dB")
    print(f"  Youden (largest caught - false):    {100 * fpr[youden]:5.1f}% false alarms, {100 * tpr[youden]:4.1f}% caught, threshold {thresholds[youden]:.2f} dB")
    print(f"  knee of the zoomed Fig 2 (Kneedle): {fpr[zoom][knee_zoom] * px_per_km2:5.1f} false alarms per km2 "
          f"({100 * fpr[zoom][knee_zoom]:.2f}%), {100 * tpr[zoom][knee_zoom]:4.1f}% caught")
    print(f"  slope of the curve at our 1%:       {slope_1pct:.1f} (detections gained per false alarm added, per unit area)")
