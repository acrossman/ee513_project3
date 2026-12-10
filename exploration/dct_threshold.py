import sys
import time
from functools import partial
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dctn, idctn
from scipy.ndimage import uniform_filter
from scipy.special import digamma, polygamma

v0_src = sys.argv[1]
sys.path.insert(0, v0_src)
from evaluate import load_box, evaluate, fmt
from filters import fill_nan

L = 7.8
N = 8
SIGMA = np.sqrt(polygamma(1, L))
BIAS = digamma(L) - np.log(L)


def dct_threshold(img, k=2.7):
    x, bad = fill_nan(img)
    z = np.log(x)
    patches = sliding_window_view(z, (N, N))
    coef = dctn(patches, axes=(2, 3), norm="ortho")
    keep = np.abs(coef) > k * SIGMA
    keep[:, :, 0, 0] = True
    back = idctn(coef * keep, axes=(2, 3), norm="ortho")
    weight = 1 / keep.sum(axis=(2, 3))
    rows, cols = weight.shape
    total = np.zeros_like(z)
    count = np.zeros_like(z)
    for i in range(N):
        for j in range(N):
            total[i:i + rows, j:j + cols] += weight * back[:, :, i, j]
            count[i:i + rows, j:j + cols] += weight
    out = np.exp(total / count - BIAS).astype(np.float32)
    out[bad] = np.nan
    return out


def boxcar(img, win=5):
    x, bad = fill_nan(img)
    out = uniform_filter(x, win).astype(np.float32)
    out[bad] = np.nan
    return out


if __name__ == "__main__":
    for name in ["val", "current"]:
        box = load_box(name)
        print(f"== {name} box")
        methods = [("boxcar 5x5", boxcar)] + [(f"DCT threshold {k} sigma", partial(dct_threshold, k=k))
                                               for k in (1.0, 1.5, 2.0, 2.7, 3.5)]
        for label, f in methods:
            start = time.time()
            r = evaluate(box, f)
            print(f"{label:22s} 2 dB {fmt(r['det_2db'], 1, True):>20s} %   3 dB {fmt(r['det_3db'], 1, True):>20s} %"
                  f"   MAE {fmt(r['mae_db'], 2):>18s} dB   darker by {r['bias_db'][0]:+.2f} dB   ({time.time() - start:.0f} s)")
