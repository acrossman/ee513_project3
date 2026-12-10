import sys
import csv
from pathlib import Path
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn

root = Path(sys.argv[1])
out = Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
from filters import log_speckle_moments

out.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


box = read_csv(root / "results" / "boxcar_tuning.csv")
dct = read_csv(root / "results" / "dct_tuning.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, rows, key, label, best in [(axes[0], box, "win", "boxcar window (pixels)", 5),
                                   (axes[1], dct, "k_sigma", "DCT threshold (multiples of sigma)", 2.7)]:
    x = [float(r[key]) for r in rows]
    ax.plot(x, [100 * float(r["det_2db"]) for r in rows], "o-", color="tab:blue")
    ax.set_xlabel(label)
    ax.set_ylabel("2 dB changes detected (%)", color="tab:blue")
    ax.axvline(best, color="gray", ls="--", lw=1)
    ax2 = ax.twinx()
    ax2.plot(x, [float(r["mae_db"]) for r in rows], "s-", color="tab:orange")
    ax2.set_ylabel("error vs reference (dB)", color="tab:orange")
    ax.set_title(f"chosen: {best}" + (" x 5" if key == "win" else " sigma"), fontsize=10)
fig.suptitle("Tuning on the validation box (never the test box)", fontsize=11)
fig.tight_layout()
fig.savefig(out / "tuning.png", dpi=130)

dates = ["20251020", "20251101", "20251113", "20251125", "20251207", "20251219", "20251231"]
passes = []
for d in dates:
    with rasterio.open(root / "sample" / "current" / f"{d}_VV.tif") as src:
        img = src.read(1)
    passes.append(np.nan_to_num(img, nan=np.nanmedian(img)))
passes = np.array(passes)
reference = passes[[0, 1, 3, 4, 5, 6]].mean(axis=0)
bias, sigma = log_speckle_moments(7.8)
tau = 2.7 * sigma

r, c = 60, 40
patch = np.log(passes[2][r:r + 8, c:c + 8])
coef = dctn(patch, norm="ortho")
keep = np.abs(coef) > tau
keep[0, 0] = True
filtered = idctn(coef * keep, norm="ortho")
ref_patch = np.log(reference[r:r + 8, c:c + 8])
print(f"patch at ({r}, {c}): {keep.sum()} of 64 coefficients kept, threshold {tau:.2f}")

to_db = 10 / np.log(10)
lo, hi = (ref_patch.mean() - 0.9) * to_db, (ref_patch.mean() + 0.9) * to_db
fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
axes[0].imshow(patch * to_db, cmap="gray", vmin=lo - 4, vmax=hi + 4)
axes[0].set_title("1. one 8x8 patch of a pass (dB)", fontsize=9)
im = axes[1].imshow(np.abs(coef), cmap="magma", vmin=0, vmax=1.5)
for (i, j), k in np.ndenumerate(keep):
    if k:
        axes[1].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="cyan", lw=2))
axes[1].set_title(f"2. its DCT: {keep.sum()} of 64 above 2.7 sigma (cyan)", fontsize=9)
fig.colorbar(im, ax=axes[1], fraction=0.046)
axes[2].imshow(filtered * to_db, cmap="gray", vmin=lo - 4, vmax=hi + 4)
axes[2].set_title("3. keep those, zero the rest, invert", fontsize=9)
axes[3].imshow(ref_patch * to_db, cmap="gray", vmin=lo - 4, vmax=hi + 4)
axes[3].set_title("4. same patch in the 6-pass reference", fontsize=9)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("DCT hard thresholding on one real patch (Lecture 10, slide 25). "
             "Contains modified Copernicus Sentinel data 2025", fontsize=10)
fig.tight_layout()
fig.savefig(out / "dct_patch.png", dpi=130)
