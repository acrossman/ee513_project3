import sys
import itertools
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
out = Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))
from evaluate import db, make_patches, inject, add_notice
from filters import boxcar, dct_threshold
from despeckle_cli import BOXCAR_WIN, DCT_K, OnnxDespeckler, despeckle_array
from reproduce import load_sample

box = load_sample()
onnx = OnnxDespeckler()
methods = {
    "no filter": lambda x: x,
    f"boxcar {BOXCAR_WIN}x{BOXCAR_WIN}": lambda x: boxcar(x, BOXCAR_WIN),
    f"DCT threshold {DCT_K} sigma": lambda x: dct_threshold(x, DCT_K),
    "Noise2Noise": lambda x: despeckle_array(onnx.run, x),
}
colors = ["gray", "tab:orange", "tab:green", "tab:blue"]

img, valid = box["img"], box["valid"]
T = img.shape[0]
pairs = list(itertools.combinations(range(T), 2))
false_alarm_levels = np.unique(np.concatenate([np.logspace(-3.3, -1, 100), np.linspace(0.1, 0.995, 400)]))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5.4))
mode = sys.argv[3] if len(sys.argv) > 3 else "roc"
for (name, f), color in zip(methods.items(), colors):
    filt = np.stack([f(img[t]) for t in range(T)]).astype(np.float64)
    ok = valid & np.all(np.isfinite(filt) & (filt > 0), axis=0)
    stable = ok & box["stable"]
    unchanged = np.concatenate([np.abs(db(filt[a][stable]) - db(filt[b][stable])) for a, b in pairs])

    changed = {2: [], 3: []}
    rng = np.random.default_rng(0)
    for a, b in pairs:
        gain, _ = make_patches(img.shape[1:], stable, rng)
        fa = f(inject(img[a], gain)).astype(np.float64)
        good = ok & np.isfinite(fa) & (fa > 0)
        diff = np.abs(db(np.where(good, fa, 1)) - db(np.where(good, filt[b], 1)))
        for g in changed:
            changed[g].append(diff[good & (np.abs(gain) == g)])

    thresholds = np.quantile(unchanged, 1 - false_alarm_levels)
    for ax, g in zip(axes, (3, 2)):
        values = np.concatenate(changed[g])
        detected = [np.mean(values > t) for t in thresholds]
        ax.plot(100 * false_alarm_levels, 100 * np.array(detected), color=color, label=name)
        at_1 = np.mean(values > np.quantile(unchanged, 0.99))
        ax.plot(1, 100 * at_1, "o", color=color)
        print(f"{name:22s} {g} dB: {100 * at_1:5.1f}% detected at 1% false alarms")
        fpr = 100 * false_alarm_levels
        fnr = 100 - 100 * np.array(detected)
        k = np.argmin(np.hypot(fpr, fnr))
        j = np.argmin(fpr + fnr)
        ax2 = axes2[0 if g == 3 else 1]
        ax2.plot(fpr, fnr, color=color, label=name)
        ax2.plot(fpr[k], fnr[k], "o", color=color, ms=7)
        print(f"   elbow (closest to 0,0): false positives {fpr[k]:.1f}%, false negatives {fnr[k]:.1f}%, "
              f"threshold {thresholds[k]:.2f} dB;  min(FPR+FNR): {fpr[j]:.1f}% + {fnr[j]:.1f}% = {fpr[j] + fnr[j]:.1f}%")

for ax, g in zip(axes, (3, 2)):
    ax.set_xscale("log")
    ax.axvline(1, color="black", ls="--", lw=0.8)
    ax.text(1.1, 2, "our operating point: 1% false alarms", fontsize=8)
    ax.set_xlabel("false alarms: unchanged pixels flagged (%)")
    ax.set_ylabel(f"{g} dB changes detected (%)")
    ax.set_title(f"{g} dB changes")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper left", fontsize=9)
for ax2, g in zip(axes2, (3, 2)):
    ax2.plot([0, 100], [100, 0], ":", color="black", lw=0.8)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.set_aspect("equal")
    ax2.set_xlabel("false positive rate: unchanged pixels flagged (%)")
    ax2.set_ylabel(f"false negative rate: {g} dB changes missed (%)")
    ax2.set_title(f"{g} dB changes: dot = elbow (point closest to 0, 0)")
    ax2.grid(alpha=0.3)
axes2[0].legend(loc="upper right", fontsize=9)
fig2.suptitle("False positives vs false negatives on the test box (dotted line: guessing)")
fig2.tight_layout(rect=(0, 0.03, 1, 1))
add_notice(fig2)
if mode == "fpr_fnr":
    fig2.savefig(out, dpi=120)
    sys.exit()
fig.suptitle("ROC curves on the test box: 7 winter passes, 21 pairs, injected field-sized changes")
fig.tight_layout(rect=(0, 0.03, 1, 1))
add_notice(fig)
fig.savefig(out, dpi=120)
