import sys
import glob
import numpy as np
import rasterio
import matplotlib.pyplot as plt

folder, out = sys.argv[1], sys.argv[2]
date = "20251113"


def load(path):
    with rasterio.open(path) as src:
        img = src.read(1)
    return np.nan_to_num(img, nan=np.nanmedian(img))


img = load(f"{folder}/{date}_VV.tif")
others = [f for f in sorted(glob.glob(f"{folder}/*_VV.tif"))
          if f.split("/")[-1][:8] >= "20251020" and date not in f]
reference = np.mean([load(f) for f in others], axis=0)
db = 10 * np.log10(img)

edges = np.percentile(reference, np.linspace(1, 99, 13))
centers, std_linear, std_db = [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    inside = (reference >= lo) & (reference < hi)
    centers.append(10 * np.log10(np.median(reference[inside])))
    std_linear.append(np.std(img[inside] / np.median(reference[inside])) * np.median(reference[inside]))
    std_db.append(np.std(db[inside] - 10 * np.log10(reference[inside])))
    print(f"reference {centers[-1]:6.1f} dB: spread linear {std_linear[-1]:.4f}, spread dB {std_db[-1]:.2f}")

fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=np.percentile(img, 99), interpolation="nearest")
axes[0, 0].set_title("linear: power, I")
axes[0, 1].imshow(db, cmap="gray", vmin=-20, vmax=-3, interpolation="nearest")
axes[0, 1].set_title("log: 10 log10(I), in dB")
for ax in axes[0, :2]:
    ax.axis("off")

axes[0, 2].plot(centers, np.array(std_linear) / std_linear[0], "o-", label="linear: spread of I")
axes[0, 2].plot(centers, np.array(std_db) / std_db[0], "s-", label="log: spread of dB")
axes[0, 2].set_xlabel("brightness of the ground, from the 6-pass reference (dB)")
axes[0, 2].set_ylabel("speckle spread, relative to the darkest group")
axes[0, 2].set_title("speckle spread vs brightness")
axes[0, 2].legend()

axes[1, 0].hist(img.ravel(), bins=200, range=(0, np.percentile(img, 99.5)), color="gray")
axes[1, 0].set_title("histogram, linear")
axes[1, 0].set_xlabel("I (linear power)")
axes[1, 1].hist(db.ravel(), bins=200, range=(-25, 0), color="gray")
axes[1, 1].set_title("histogram, log")
axes[1, 1].set_xlabel("dB")
ratio = (db - 10 * np.log10(reference)).ravel()
axes[1, 2].hist(ratio, bins=200, range=(-12, 8), color="gray")
axes[1, 2].set_title("speckle alone: pass minus reference, in dB")
axes[1, 2].set_xlabel("dB")
for ax in axes[1]:
    ax.set_yticks([])

fig.suptitle(f"Test box, {date[:4]}-{date[4:6]}-{date[6:]}: the same pass in linear and log units\n"
             "Contains modified Copernicus Sentinel data 2025")
fig.tight_layout()
fig.savefig(out, dpi=100)
