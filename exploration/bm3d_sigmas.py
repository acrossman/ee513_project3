import sys
import time
import numpy as np
import rasterio
import bm3d
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.special import digamma, polygamma

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

folder, out = sys.argv[1], sys.argv[2]
date = "20251113"
L = 7.8
scales = [0.25, 0.5, 1, 2, 4]
zoom = 48
r, c = 117, 77
river_r, river_c = 72, 164

with rasterio.open(f"{folder}/{date}_VV.tif") as src:
    img = src.read(1)
img = np.nan_to_num(img, nan=np.nanmedian(img))

z = np.log(img)
sigma_theory = np.sqrt(polygamma(1, L))
bias = digamma(L) - np.log(L)
print(f"L = {L}: log-speckle sigma {sigma_theory:.3f} (= {sigma_theory * 10 / np.log(10):.2f} dB), "
      f"mean {bias:.3f} (= {bias * 10 / np.log(10):.2f} dB)")

panels = [("one pass, no filter", 10 * np.log10(img))]
for s in scales:
    start = time.time()
    filtered = bm3d.bm3d(z, s * sigma_theory)
    out_db = (filtered - bias) * 10 / np.log(10)
    panels.append((f"BM3D, sigma = {s} x theory ({s * sigma_theory * 10 / np.log(10):.1f} dB)", out_db))
    print(f"scale {s}: {time.time() - start:.1f} s, output mean {out_db.mean():.2f} dB "
          f"vs input {np.mean(10 * np.log10(img)):.2f} dB (log-domain mean), "
          f"linear-power mean ratio {10 * np.log10(np.mean(10 ** (out_db / 10)) / img.mean()):+.2f} dB")

fig, axes = plt.subplots(3, len(panels), figsize=(3.4 * len(panels), 11.2))
for k, (title, db) in enumerate(panels):
    axes[0, k].imshow(db, cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
    axes[0, k].add_patch(Rectangle((c - 0.5, r - 0.5), zoom, zoom, fill=False, ec="orange", lw=1.2))
    axes[0, k].add_patch(Rectangle((river_c - 0.5, river_r - 0.5), zoom, zoom, fill=False, ec="deepskyblue", lw=1.2))
    axes[0, k].set_title(title, fontsize=9)
    axes[1, k].imshow(db[r:r + zoom, c:c + zoom], cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
    axes[1, k].set_title("zoom: orange box, bright reflector", fontsize=9)
    axes[2, k].imshow(db[river_r:river_r + zoom, river_c:river_c + zoom], cmap="gray", vmin=-20, vmax=-3,
                      interpolation="nearest")
    axes[2, k].set_title("zoom: blue box, river bank", fontsize=9)
    for ax in axes[:, k]:
        ax.axis("off")
fig.suptitle(f"Test box, {date[:4]}-{date[4:6]}-{date[6:]}: BM3D on ln(I), theory sigma from L = {L}, "
             "bias-corrected, shown in dB (-20 to -3)\nContains modified Copernicus Sentinel data 2025")
fig.tight_layout()
fig.savefig(out, dpi=100)
