import sys
import itertools
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))
from evaluate import db, make_patches, inject, bootstrap_mean
from filters import dct_threshold
from despeckle_cli import DCT_K, OnnxDespeckler, despeckle_array
from reproduce import load_sample

box = load_sample()
onnx = OnnxDespeckler()
methods = {
    "no filter": lambda x: x,
    "DCT threshold": lambda x: dct_threshold(x, DCT_K),
    "Noise2Noise": lambda x: despeckle_array(onnx.run, x),
}
img, valid = box["img"], box["valid"]
T = img.shape[0]
pairs = list(itertools.combinations(range(T), 2))
grid = np.linspace(0.5, 8, 76)

for name, f in methods.items():
    filt = np.stack([f(img[t]) for t in range(T)]).astype(np.float64)
    ok = valid & np.all(np.isfinite(filt) & (filt > 0), axis=0)
    stable = ok & box["stable"]
    unchanged = np.concatenate([np.abs(db(filt[a][stable]) - db(filt[b][stable])) for a, b in pairs])
    threshold_1pct = np.quantile(unchanged, 0.99)
    rng = np.random.default_rng(0)
    iou_1pct, iou_grid = {"all": [], 3: []}, {"all": np.zeros(len(grid)), 3: np.zeros(len(grid))}
    for a, b in pairs:
        gain, _ = make_patches(img.shape[1:], stable, rng)
        fa = f(inject(img[a], gain)).astype(np.float64)
        good = ok & np.isfinite(fa) & (fa > 0)
        diff = np.abs(db(np.where(good, fa, 1)) - db(np.where(good, filt[b], 1)))
        scored = good & (stable | (gain != 0))
        for key, truth in (("all", gain != 0), (3, np.abs(gain) == 3)):
            region = scored & ((gain == 0) | truth)
            t_region = truth & region

            def iou(th):
                flag = (diff > th) & region
                return (flag & t_region).sum() / max((flag | t_region).sum(), 1)
            iou_1pct[key].append(iou(threshold_1pct))
            iou_grid[key] += np.array([iou(th) for th in grid]) / len(pairs)
    for key, label in (("all", "all changes (1, 2, 3 dB)"), (3, "3 dB changes only")):
        m, lo, hi = bootstrap_mean(iou_1pct[key])
        k = int(np.argmax(iou_grid[key]))
        print(f"{name:14s} {label:26s} IoU at our 1% threshold ({threshold_1pct:.2f} dB): {m:.3f} [{lo:.3f}, {hi:.3f}]"
              f"   best IoU over thresholds: {iou_grid[key][k]:.3f} at {grid[k]:.1f} dB")
