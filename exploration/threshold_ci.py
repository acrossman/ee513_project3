import sys
import itertools
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))
from evaluate import db, FAR
from filters import dct_threshold
from despeckle_cli import DCT_K, OnnxDespeckler, despeckle_array
from reproduce import load_sample

box = load_sample()
onnx = OnnxDespeckler()
methods = {"no filter": lambda x: x, "DCT threshold": lambda x: dct_threshold(x, DCT_K),
           "Noise2Noise": lambda x: despeckle_array(onnx.run, x)}
img, valid = box["img"], box["valid"]
T = img.shape[0]
pairs = list(itertools.combinations(range(T), 2))
rng = np.random.default_rng(0)
resamples = [rng.integers(0, len(pairs), len(pairs)) for _ in range(1000)]

for name, f in methods.items():
    filt = np.stack([f(img[t]) for t in range(T)]).astype(np.float64)
    ok = valid & np.all(np.isfinite(filt) & (filt > 0), axis=0)
    stable = ok & box["stable"]
    per_pair = [np.abs(db(filt[a][stable]) - db(filt[b][stable])) for a, b in pairs]
    threshold = np.quantile(np.concatenate(per_pair), 1 - FAR)
    boot = [np.quantile(np.concatenate([per_pair[k] for k in idx]), 1 - FAR) for idx in resamples]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name:14s} 1% threshold {threshold:.2f} dB [{lo:.2f}, {hi:.2f}]")
