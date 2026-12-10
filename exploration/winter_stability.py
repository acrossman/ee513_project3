import sys
import glob
from pathlib import Path
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from datetime import datetime
from scipy import stats
from scipy.ndimage import uniform_filter

root = Path(sys.argv[1])
crops = Path(sys.argv[2])
out = Path(sys.argv[3])
sys.path.insert(0, str(root / "src"))
from evaluate import WINTER, add_notice

L = 7.8
band = 10 * np.log10(stats.f(2 * L, 2 * L).ppf(0.995))

files = sorted(glob.glob(str(crops / "*_VV.tif")))
dates = [Path(f).name[:8] for f in files]
stack = []
for f in files:
    with rasterio.open(f) as src:
        stack.append(src.read(1))
stack = np.array(stack, dtype=np.float64)
valid = np.all(np.isfinite(stack) & (stack > 0), axis=0)

changed = []
for k in range(len(files) - 1):
    ratio_db = 10 * np.log10(stack[k + 1][valid] / stack[k][valid])
    changed.append(100 * np.mean(np.abs(ratio_db) > band))
changed = np.array(changed)
mid = [datetime.strptime(dates[k], "%Y%m%d") + (datetime.strptime(dates[k + 1], "%Y%m%d")
       - datetime.strptime(dates[k], "%Y%m%d")) / 2 for k in range(len(files) - 1)]
winter_pairs = [k for k in range(len(files) - 1) if dates[k] in WINTER and dates[k + 1] in WINTER]
print(f"band +/-{band:.2f} dB (1% of pixels outside by chance)")
for k in range(len(files) - 1):
    print(f"{dates[k]} -> {dates[k + 1]}: {changed[k]:5.1f}% changed{'  (winter run)' if k in winter_pairs else ''}")
print(f"winter run: {changed[winter_pairs].mean():.1f}% on average; rest of the year: "
      f"{np.delete(changed, winter_pairs).mean():.1f}%")

quiet = winter_pairs[int(np.argmin(changed[winter_pairs]))]
busy = int(np.argmax(changed))


def residual(k):
    a, b = stack[k], stack[k + 1]
    a = uniform_filter(np.where(valid, a, np.nanmedian(a)), 5)
    b = uniform_filter(np.where(valid, b, np.nanmedian(b)), 5)
    return 10 * np.log10(b / a)


def label(k):
    return f"{dates[k][4:6]}/{dates[k][6:]} to {dates[k + 1][4:6]}/{dates[k + 1][6:]}"


fig = plt.figure(figsize=(13, 4.2))
ax = fig.add_axes([0.06, 0.16, 0.43, 0.68])
ax.bar(mid, changed, width=9, color=["tab:blue" if k in winter_pairs else "lightgray" for k in range(len(changed))])
ax.axhline(1, color="black", ls="--", lw=0.8)
ax.text(mid[0], 1.3, "1% expected from speckle alone", fontsize=8)
ax.xaxis.set_major_formatter(DateFormatter("%b"))
ax.set_ylabel("pixels changed between consecutive passes (%)")
ax.set_title("Test box, 2025: change between passes 12 days apart (blue = winter test run)", fontsize=10)
for i, (k, title) in enumerate([(quiet, "quietest winter pair"), (busy, "busiest pair of the year")]):
    ax2 = fig.add_axes([0.53 + 0.2 * i, 0.1, 0.18, 0.75])
    im = ax2.imshow(residual(k), cmap="RdBu_r", vmin=-6, vmax=6, interpolation="nearest")
    ax2.set_title(f"{title}\n{label(k)}: {changed[k]:.1f}% changed", fontsize=9)
    ax2.axis("off")
cax = fig.add_axes([0.92, 0.15, 0.01, 0.65])
fig.colorbar(im, cax=cax, label="change (dB), 5x5 average")
add_notice(fig)
fig.savefig(out, dpi=120)
