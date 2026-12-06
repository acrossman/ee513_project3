import sys
import glob
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

folder, out = sys.argv[1], sys.argv[2]
date = "20251113"
windows = [3, 5, 11]
zoom = 48


def load(path):
    with rasterio.open(path) as src:
        img = src.read(1)
    return np.nan_to_num(img, nan=np.nanmedian(img))


img = load(f"{folder}/{date}_VV.tif")
winter = [f for f in sorted(glob.glob(f"{folder}/*_VV.tif")) if f.split("/")[-1][:8] >= "20251020"]
winter_mean = np.mean([load(f) for f in winter], axis=0)
r, c = np.unravel_index(np.argmax(winter_mean[zoom:-zoom, zoom:-zoom]), winter_mean[zoom:-zoom, zoom:-zoom].shape)
r, c = r + zoom - zoom // 2, c + zoom - zoom // 2

panels = [("one pass, no filter", img)] + [(f"boxcar {w}x{w}", uniform_filter(img, w)) for w in windows]

fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
for k, (title, panel) in enumerate(panels):
    db = 10 * np.log10(panel)
    axes[0, k].imshow(db, cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
    axes[0, k].add_patch(Rectangle((c - 0.5, r - 0.5), zoom, zoom, fill=False, ec="orange", lw=1.2))
    axes[0, k].set_title(title)
    axes[1, k].imshow(db[r:r + zoom, c:c + zoom], cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
    axes[1, k].set_title(f"zoom: orange box, {zoom} x {zoom} px")
    for ax in axes[:, k]:
        ax.axis("off")
fig.suptitle(f"Test box, {date[:4]}-{date[4:6]}-{date[6:]}: boxcar window sizes. Gray scale -20 to -3 dB\n"
             "Contains modified Copernicus Sentinel data 2025")
fig.tight_layout()
fig.savefig(out, dpi=100)
