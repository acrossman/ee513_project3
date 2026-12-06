import sys
import glob
import numpy as np
import rasterio
import bm3d
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import uniform_filter
from scipy.special import digamma, polygamma

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

folder, out = sys.argv[1], sys.argv[2]
date = "20251113"
L = 7.8
bm3d_scale = 1.25
zoom = 48
crops = [("river bank", 72, 164), ("thin lines", 128, 96), ("lens-shaped field", 128, 152)]
brown_green = LinearSegmentedColormap.from_list("brown_green", ["#3b2410", "#a0763c", "#e8e0a0", "#6fbf3a", "#0b5d1e"])


def load(path):
    with rasterio.open(path) as src:
        img = src.read(1)
    return np.nan_to_num(img, nan=np.nanmedian(img))


def to_db(img):
    return 10 * np.log10(img)


img = load(f"{folder}/{date}_VV.tif")
others = [f for f in sorted(glob.glob(f"{folder}/*_VV.tif"))
          if f.split("/")[-1][:8] >= "20251020" and date not in f]
reference = np.mean([load(f) for f in others], axis=0)
bm3d_out = np.exp(bm3d.bm3d(np.log(img), bm3d_scale * np.sqrt(polygamma(1, L))) - (digamma(L) - np.log(L)))

gray_db = dict(cmap="gray", vmin=-20, vmax=-3)
columns = [
    ("one pass, log (dB)", to_db(img), gray_db),
    ("one pass, linear", img, dict(cmap="gray", vmin=0, vmax=np.percentile(img, 99))),
    ("one pass, false colour", to_db(img), dict(cmap=brown_green, vmin=-16, vmax=-6)),
    ("boxcar 3x3", to_db(uniform_filter(img, 3)), gray_db),
    ("boxcar 5x5", to_db(uniform_filter(img, 5)), gray_db),
    ("boxcar 11x11", to_db(uniform_filter(img, 11)), gray_db),
    (f"BM3D, sigma {bm3d_scale} x theory", to_db(bm3d_out), gray_db),
    ("6-pass reference", to_db(reference), gray_db),
]

fig, axes = plt.subplots(len(crops), len(columns) + 1, figsize=(2.3 * (len(columns) + 1), 2.6 * len(crops)))
for row, (name, r, c) in enumerate(crops):
    axes[row, 0].imshow(to_db(reference), interpolation="nearest", **gray_db)
    axes[row, 0].add_patch(Rectangle((c - 0.5, r - 0.5), zoom, zoom, fill=False, ec="orange", lw=1.5))
    axes[row, 0].set_title(f"where: {name}", fontsize=8)
    for k, (title, panel, style) in enumerate(columns):
        axes[row, k + 1].imshow(panel[r:r + zoom, c:c + zoom], interpolation="nearest", **style)
        axes[row, k + 1].set_title(title, fontsize=8)
    for ax in axes[row]:
        ax.axis("off")
fig.suptitle(f"Test box, {date[:4]}-{date[4:6]}-{date[6:]}: {zoom} x {zoom} px crops (1.4 km). "
             "What can each version show that the noisy pass hides?\nContains modified Copernicus Sentinel data 2025",
             fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=110)
