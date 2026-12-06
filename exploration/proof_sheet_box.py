# Proof sheet: the test box (farmland west of Salem), 12 of 31 passes, evenly spaced in date.
# Shown at 2 screen pixels per image pixel with no smoothing, so the speckle is visible.
import glob, sys
import numpy as np
import rasterio
import matplotlib.pyplot as plt

folder, out = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(folder + "/*_VV.tif"))           # named YYYYMMDD_VV.tif, so sorted = date order
picks = np.round(np.linspace(0, len(files) - 1, 12)).astype(int)

fig, axes = plt.subplots(3, 4, figsize=(17.5, 14))
for ax, i in zip(axes.flat, picks):
    with rasterio.open(files[i]) as src:
        img = src.read(1)
    db = 10 * np.log10(img)                                # linear gamma0 -> dB
    ax.imshow(db, cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
    d = files[i].split("/")[-1][:8]
    ax.set_title(f"{d[:4]}-{d[4:6]}-{d[6:]}  (pass {i + 1} of {len(files)})")
    ax.axis("off")
fig.suptitle("Test box, farmland west of Salem OR: 212 x 223 px at 30 m = 6.4 x 6.7 km. VV, gray scale -20 to -3 dB\n"
             "Contains modified Copernicus Sentinel data 2025")
fig.tight_layout()
fig.savefig(out, dpi=100)
