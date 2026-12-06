import sys
import glob
import numpy as np
import rasterio
import matplotlib.pyplot as plt

folder, out = sys.argv[1], sys.argv[2]
first_winter_date = "20251020"


def load(path):
    with rasterio.open(path) as src:
        img = src.read(1)
    return np.nan_to_num(img, nan=np.nanmedian(img))


files = [f for f in sorted(glob.glob(f"{folder}/*_VV.tif")) if f.split("/")[-1][:8] >= first_winter_date]
dates = [f.split("/")[-1][:8] for f in files]
passes = np.array([load(f) for f in files])
print(f"{len(files)} winter passes: {', '.join(dates)}")

fig, axes = plt.subplots(4, 4, figsize=(14, 15))
for k in range(len(files)):
    others = [j for j in range(len(files)) if j != k]
    reference = passes[others].mean(axis=0)
    ax_pass = axes.flat[2 * k]
    ax_ref = axes.flat[2 * k + 1]
    ax_pass.imshow(10 * np.log10(passes[k]), cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
    ax_ref.imshow(10 * np.log10(reference), cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
    d = dates[k]
    ax_pass.set_title(f"held out: {d[:4]}-{d[4:6]}-{d[6:]}", fontsize=10)
    ax_ref.set_title(f"its reference: mean of the other {len(others)}", fontsize=10)
    print(f"held out {d}: reference = mean of {', '.join(dates[j] for j in others)}")
for ax in axes.flat:
    ax.axis("off")
fig.suptitle("Test box, winter run: each pass (left) beside its leave-one-out reference (right). "
             "Gray scale -20 to -3 dB\nContains modified Copernicus Sentinel data 2025")
fig.tight_layout()
fig.savefig(out, dpi=100)
