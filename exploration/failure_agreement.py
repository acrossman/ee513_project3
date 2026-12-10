import sys
import itertools
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import ndimage

root = Path(sys.argv[1])
out = Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))
from evaluate import FAR, db, inject, make_patches, add_notice
from filters import dct_threshold
from despeckle_cli import DCT_K, OnnxDespeckler, despeckle_array
from reproduce import load_sample

box = load_sample()
img, ok = box["img"], box["valid"]
stable = box["stable"] & ok
T = img.shape[0]
pairs = list(itertools.combinations(range(T), 2))
gain, patch_id = make_patches(img.shape[1:], stable, np.random.default_rng(0))
a, b = pairs[0]

onnx = OnnxDespeckler()
methods = {"DCT": lambda x: dct_threshold(x, DCT_K), "N2N": lambda x: despeckle_array(onnx.run, x)}
flags = {}
for name, f in methods.items():
    filt = np.stack([f(img[t]) for t in range(T)]).astype(np.float64)
    unchanged = np.concatenate([np.abs(db(filt[i][stable]) - db(filt[j][stable])) for i, j in pairs])
    threshold = np.quantile(unchanged, 1 - FAR)
    flags[name] = np.abs(db(f(inject(img[a], gain))) - db(filt[b])) > threshold

inside = (gain != 0) & ok
both = inside & flags["DCT"] & flags["N2N"]
neither = inside & ~flags["DCT"] & ~flags["N2N"]
dct_only = inside & flags["DCT"] & ~flags["N2N"]
n2n_only = inside & ~flags["DCT"] & flags["N2N"]

colours = {"both caught": "#009E73", "both missed": "#D55E00",
           "only the DCT caught": "#0072B2", "only Noise2Noise caught": "#F0E442"}
rgb = np.ones(gain.shape + (3,)) * 0.94
for mask, hexcode in zip((both, neither, dct_only, n2n_only), colours.values()):
    rgb[mask] = [int(hexcode[i:i + 2], 16) / 255 for i in (1, 3, 5)]
edge = inside & ~ndimage.binary_erosion(gain != 0)
rgb[edge] = 0

for g in (1, 2, 3):
    m = inside & (np.abs(gain) == g)
    n = m.sum()
    print(f"{g} dB: both {100 * (both & m).sum() / n:4.1f}%  neither {100 * (neither & m).sum() / n:4.1f}%  "
          f"DCT only {100 * (dct_only & m).sum() / n:4.1f}%  N2N only {100 * (n2n_only & m).sum() / n:4.1f}%")

fig, ax = plt.subplots(figsize=(7.2, 7.6))
ax.imshow(rgb, interpolation="nearest")
for i in np.unique(patch_id[patch_id >= 0]):
    rows, cols = np.nonzero(patch_id == i)
    g = gain[rows[0], cols[0]]
    ax.text(cols.mean(), rows.min() - 1.2, f"{g:+.0f}", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks([])
ax.set_yticks([])
ax.legend(handles=[Patch(facecolor=c, edgecolor="black", label=k) for k, c in colours.items()],
          loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9, frameon=False)
d1, d2 = box["dates"][a], box["dates"][b]
ax.set_title(f"Injected changes, {d1[4:6]}/{d1[6:]} vs {d2[4:6]}/{d2[6:]}: where the DCT threshold and Noise2Noise "
             "agree\n(label = injected change in dB; each method at its own 1% false-alarm threshold)", fontsize=9)
fig.tight_layout()
add_notice(fig)
fig.savefig(out, dpi=150)

from matplotlib.patches import Rectangle

rgb_plain = np.ones(gain.shape + (3,)) * 0.94
for mask, hexcode in zip((both, neither, dct_only, n2n_only), colours.values()):
    rgb_plain[mask] = [int(hexcode[i:i + 2], 16) / 255 for i in (1, 3, 5)]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
margin = 4
for ax, g in zip(axes, (1, 2, 3)):
    ids = [i for i in np.unique(patch_id[patch_id >= 0]) if abs(gain[patch_id == i][0]) == g]
    biggest = max(ids, key=lambda i: (patch_id == i).sum())
    rows, cols = np.nonzero(patch_id == biggest)
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, gain.shape[0])
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, gain.shape[1])
    ax.imshow(rgb_plain[r0:r1, c0:c1], interpolation="nearest")
    ax.add_patch(Rectangle((cols.min() - c0 - 0.5, rows.min() - r0 - 0.5), cols.max() - cols.min() + 1,
                           rows.max() - rows.min() + 1, fill=False, ec="black", lw=2))
    m = patch_id == biggest
    sign = gain[m][0]
    ax.set_title(f"{sign:+.0f} dB ({m.sum()} px): both {100 * both[m].mean():.0f}%, DCT only {100 * dct_only[m].mean():.0f}%,\n"
                 f"N2N only {100 * n2n_only[m].mean():.0f}%, both missed {100 * neither[m].mean():.0f}%", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.legend(handles=[Patch(facecolor=c, edgecolor="black", label=k) for k, c in colours.items()],
           loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.suptitle(f"Largest injected change of each size, {d1[4:6]}/{d1[6:]} vs {d2[4:6]}/{d2[6:]}", fontsize=10)
fig.tight_layout(rect=(0, 0.08, 1, 1))
add_notice(fig)
fig.savefig(out.with_name(out.stem + "_zoom.png"), dpi=150)
