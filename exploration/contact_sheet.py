# Contact sheet: 12 of the 31 passes of burst T013-026582-IW2 (VV), evenly spaced in date.
import glob, sys
import numpy as np
import rasterio
import matplotlib.pyplot as plt

folder = sys.argv[1]
out = sys.argv[2]
files = sorted(glob.glob(folder + "/*_VV.tif"))          # sorted = in date order
picks = np.round(np.linspace(0, len(files) - 1, 12)).astype(int)

# Find the part of the burst that has radar data, using the first image
with rasterio.open(files[0]) as src:
    first = src.read(1)
rows = np.where(np.any(np.isfinite(first) & (first > 0), axis=1))[0]
cols = np.where(np.any(np.isfinite(first) & (first > 0), axis=0))[0]
r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1

fig, axes = plt.subplots(6, 2, figsize=(18, 17))
for ax, i in zip(axes.flat, picks):
    with rasterio.open(files[i]) as src:
        img = src.read(1)[r0:r1, c0:c1]
    db = 10 * np.log10(img)                               # linear gamma0 -> dB
    ax.imshow(db, cmap="gray", vmin=-20, vmax=-3)         # same stretch for every date
    date = files[i].split("_")[-6][:8]                    # e.g. 20250105
    ax.set_title(f"{date[:4]}-{date[4:6]}-{date[6:]}  (pass {i + 1} of {len(files)})")
    ax.axis("off")
fig.suptitle("Sentinel-1 burst T013-026582-IW2, VV, 2025: 12 of 31 passes (gray scale -20 to -3 dB)\n"
             "Contains modified Copernicus Sentinel data 2025")
fig.tight_layout(h_pad=0.3, w_pad=0.5)
fig.savefig(out, dpi=110)
print("dates:", [files[i].split("_")[-6][:8] for i in picks], "crop", r0, r1, c0, c1)
