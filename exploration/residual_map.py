# Residual map between two passes of the test box: pass B minus pass A, in dB.
# Left: raw pixels. Right: after a 5x5 average of each pass. Same colour scale on both.
import sys
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
import matplotlib.pyplot as plt

folder, out = sys.argv[1], sys.argv[2]
a_date, b_date = sys.argv[3], sys.argv[4]                                   # e.g. 20250821 20250902
label = sys.argv[5]                                                          # e.g. "most similar"

def load(d):
    with rasterio.open(f"{folder}/{d}_VV.tif") as src:
        img = src.read(1)
    return np.nan_to_num(img, nan=np.nanmedian(img))

a, b = load(a_date), load(b_date)
raw = 10 * np.log10(b) - 10 * np.log10(a)                                    # dB difference = ratio of the two passes
avg = 10 * np.log10(uniform_filter(b, 5)) - 10 * np.log10(uniform_filter(a, 5))

for name, r in [("raw", raw), ("5x5 average", avg)]:
    print(f"{name:12s} mean {r.mean():+.2f} dB   std {r.std():.2f} dB   |r| > 3 dB: {np.mean(np.abs(r) > 3) * 100:.1f}% of pixels")

fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
for ax, r, title in [(axes[0], raw, "raw pixels"), (axes[1], avg, "each pass averaged over 5x5 first")]:
    im = ax.imshow(r, cmap="RdBu_r", vmin=-6, vmax=6, interpolation="nearest")
    ax.set_title(f"{title}\nspread (std) {r.std():.2f} dB")
    ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.85, label=f"{b_date} minus {a_date} (dB):  red = brighter on {b_date},  blue = darker")
fig.suptitle(f"Test box: residual between the two {label} passes ({a_date} and {b_date})\n"
             "Contains modified Copernicus Sentinel data 2025")
fig.savefig(out, dpi=100, bbox_inches="tight")
