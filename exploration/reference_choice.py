import sys
import glob
from pathlib import Path
import numpy as np
import rasterio

root = Path(sys.argv[1])
crops = Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))
from evaluate import WINTER, db, bootstrap_2way, block_slices
from filters import boxcar, dct_threshold
from despeckle_cli import BOXCAR_WIN, DCT_K, OnnxDespeckler, despeckle_array


def load(path):
    with rasterio.open(path) as src:
        img = src.read(1)
    return img


files = sorted(glob.glob(str(crops / "*_VV.tif")))
dates = [Path(f).name[:8] for f in files]
stack = np.array([load(f) for f in files], dtype=np.float64)
valid = np.all(np.isfinite(stack) & (stack > 0), axis=0)
winter_idx = [dates.index(d) for d in WINTER]
print(f"{len(files)} passes in 2025; test passes: the {len(winter_idx)} winter passes")

onnx = OnnxDespeckler()
methods = {
    "no filter": lambda x: x,
    "boxcar 5x5": lambda x: boxcar(x, BOXCAR_WIN),
    "DCT threshold": lambda x: dct_threshold(x, DCT_K),
    "Noise2Noise": lambda x: despeckle_array(onnx.run, x),
}


def references(t):
    winter_others = [i for i in winter_idx if i != t]
    all_others = [i for i in range(len(files)) if i != t]
    return {"6 other winter passes": stack[winter_others].mean(axis=0),
            "all 30 other passes": stack[all_others].mean(axis=0)}


blocks = block_slices(stack.shape[1:])
print("\nHow different are the two references themselves (mean |difference|, dB):")
gaps = [np.abs(db(references(t)["6 other winter passes"][valid]) - db(references(t)["all 30 other passes"][valid])).mean()
        for t in winter_idx]
print(f"  {np.mean(gaps):.2f} dB on average; the all-season mean is "
      f"{np.mean([db(references(t)['all 30 other passes'][valid].mean()) - db(references(t)['6 other winter passes'][valid].mean()) for t in winter_idx]):+.2f} dB (negative = all-season mean is darker)")

print("\nMAE against each reference (dB), mean [95% CI over dates x 32 px blocks]:")
for name, f in methods.items():
    out = {t: f(stack[t]) for t in winter_idx}
    row = []
    for ref_name in ["6 other winter passes", "all 30 other passes"]:
        cells = []
        for t in winter_idx:
            ref = references(t)[ref_name]
            err = np.abs(db(np.where(valid, out[t], 1)) - db(np.where(valid, ref, 1)))
            cells.append([err[b][valid[b]].mean() if valid[b].mean() > 0.5 else np.nan for b in blocks])
        m, lo, hi = bootstrap_2way(np.array(cells))
        row.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
    print(f"  {name:14s}  vs 6 winter: {row[0]:18s}  vs all 30: {row[1]}")
