# Find the two passes of the test box that differ the most, then show them in gray and in false colour.
# To compare passes without the speckle deciding the answer, each image is first averaged over 5x5 pixels
# (a boxcar), and the change is the mean absolute difference in dB over the box.
import glob, sys
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

folder, out = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "most"   # "most" or "least" different
files = sorted(glob.glob(folder + "/*_VV.tif"))
dates = [f.split("/")[-1][:8] for f in files]
db = []
for f in files:
    with rasterio.open(f) as src:
        img = src.read(1)
    img = np.nan_to_num(img, nan=np.nanmedian(img))        # a handful of no-data pixels
    db.append(10 * np.log10(uniform_filter(img, 5)))       # 5x5 average, then dB
db = np.array(db)

n = len(files)
change = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        change[i, j] = np.mean(np.abs(db[i] - db[j]))
upper = np.array(np.triu_indices(n, 1)).T                # every pair once, never a pass with itself
scores = change[upper[:, 0], upper[:, 1]]
rank = np.argsort(scores)[::-1] if mode == "most" else np.argsort(scores)
i, j = upper[rank[0]]
i, j = min(i, j), max(i, j)
print(mode, "different pair:", dates[i], dates[j], f"mean |change| {change[i, j]:.2f} dB")
for a, b in upper[rank[:5]]:
    print("  ", dates[a], dates[b], f"{change[a, b]:.2f} dB")

# False colour: dark (low echo) = brown, bright (high echo) = green; narrower stretch exaggerates differences
brown_green = LinearSegmentedColormap.from_list("brown_green", ["#3b2410", "#a0763c", "#e8e0a0", "#6fbf3a", "#0b5d1e"])

def show(ax, k, cmap, lo, hi):
    with rasterio.open(files[k]) as src:
        raw = 10 * np.log10(src.read(1))                   # the raw pass, speckle and all
    im = ax.imshow(raw, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    d = dates[k]
    ax.set_title(f"{d[:4]}-{d[4:6]}-{d[6:]}")
    ax.axis("off")
    return im

fig, axes = plt.subplots(2, 2, figsize=(12, 13))
show(axes[0, 0], i, "gray", -20, -3)
im = show(axes[0, 1], j, "gray", -20, -3)
fig.colorbar(im, ax=axes[0, :], shrink=0.8, label="radar echo, VV (dB)")
show(axes[1, 0], i, brown_green, -16, -6)
im = show(axes[1, 1], j, brown_green, -16, -6)
fig.colorbar(im, ax=axes[1, :], shrink=0.8, label="radar echo, VV (dB): false colour, stretch -16 to -6 dB")
fig.suptitle(f"Test box: the two passes that differ {mode} (mean change {change[i, j]:.1f} dB after 5x5 averaging)\n"
             "Top: gray, -20 to -3 dB.  Bottom: same images, false colour (brown = weak echo, green = strong echo)\n"
             "Contains modified Copernicus Sentinel data 2025")
fig.savefig(out, dpi=100, bbox_inches="tight")
