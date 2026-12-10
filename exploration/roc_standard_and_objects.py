import sys
import itertools
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

root = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))
from evaluate import db, make_patches, inject, add_notice
from filters import dct_threshold
from despeckle_cli import DCT_K, OnnxDespeckler, despeckle_array
from reproduce import load_sample

box = load_sample()
onnx = OnnxDespeckler()
methods = {
    "no filter": lambda x: x,
    f"DCT threshold {DCT_K} sigma": lambda x: dct_threshold(x, DCT_K),
    "Noise2Noise": lambda x: despeckle_array(onnx.run, x),
}
from matplotlib import colormaps
colors = [colormaps["viridis"](v) for v in (0.0, 0.6, 0.3)]

img, valid = box["img"], box["valid"]
T = img.shape[0]
pairs = list(itertools.combinations(range(T), 2))
box_km2 = img.shape[1] * img.shape[2] * 0.03 * 0.03
fpr_levels = np.unique(np.concatenate([np.logspace(-5, -2.5, 80), np.linspace(0.0025, 1, 400)]))
blob_thresholds = np.linspace(0.2, 9, 150)
eight_connected = np.ones((3, 3))

fig1, axes1 = plt.subplots(1, 2, figsize=(12, 5.6))
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.8))
fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4.8))
fig4, axes4 = plt.subplots(1, 2, figsize=(12, 4.8))
fig5, axes5 = plt.subplots(2, 2, figsize=(12, 9))
fig6, axes6 = plt.subplots(2, 2, figsize=(10, 10))
fig7, axes7 = plt.subplots(1, 2, figsize=(12, 4.6))
px_per_km2 = 1 / (0.03 * 0.03)
for (name, f), color in zip(methods.items(), colors):
    filt = np.stack([f(img[t]) for t in range(T)]).astype(np.float64)
    ok = valid & np.all(np.isfinite(filt) & (filt > 0), axis=0)
    stable = ok & box["stable"]
    unchanged = np.concatenate([np.abs(db(filt[a][stable]) - db(filt[b][stable])) for a, b in pairs])

    threshold_1pct = np.quantile(unchanged, 0.99)
    blobs_1pct = 0
    found_1pct = {2: 0, 3: 0}
    rng = np.random.default_rng(0)
    changed = {2: [], 3: []}
    false_blobs = np.zeros(len(blob_thresholds))
    fields_found = {2: np.zeros(len(blob_thresholds)), 3: np.zeros(len(blob_thresholds))}
    fields_total = {2: 0, 3: 0}
    for a, b in pairs:
        gain, patch_id = make_patches(img.shape[1:], stable, rng)
        fa = f(inject(img[a], gain)).astype(np.float64)
        good = ok & np.isfinite(fa) & (fa > 0)
        diff = np.where(good, np.abs(db(np.where(good, fa, 1)) - db(np.where(good, filt[b], 1))), 0)
        for g in changed:
            changed[g].append(diff[good & (np.abs(gain) == g)])
        ids = {g: [i for i in np.unique(patch_id[np.abs(gain) == g]) if i >= 0] for g in (2, 3)}
        for g in (2, 3):
            fields_total[g] += len(ids[g])
        outside = stable & (patch_id < 0)
        flagged = diff > threshold_1pct
        blobs_1pct += ndimage.label(flagged & outside, structure=eight_connected)[1] / len(pairs)
        for g in (2, 3):
            found_1pct[g] += sum(flagged[patch_id == i].mean() >= 0.5 for i in ids[g])
        for k, t in enumerate(blob_thresholds):
            flagged = diff > t
            _, n_blobs = ndimage.label(flagged & outside, structure=eight_connected)
            false_blobs[k] += n_blobs
            for g in (2, 3):
                fields_found[g][k] += sum(flagged[patch_id == i].mean() >= 0.5 for i in ids[g])
    false_blobs /= len(pairs)

    thresholds = np.quantile(unchanged, 1 - fpr_levels)
    for ax1, ax2, g in zip(axes1, axes2, (3, 2)):
        values = np.concatenate(changed[g])
        tpr = 100 * np.array([np.mean(values > t) for t in thresholds])
        fpr = 100 * fpr_levels
        k = np.argmin(np.hypot(fpr, 100 - tpr))
        ax1.plot(fpr / 100, tpr / 100, color=color, label=name)
        ax1.plot(fpr[k] / 100, tpr[k] / 100, "o", color=color, ms=7)
        ax3 = axes3[0 if g == 3 else 1]
        ax3.plot(fpr / 100 * px_per_km2, tpr / 100, color=color, label=name)
        axes4[0 if g == 3 else 1].plot(fpr / 100 * px_per_km2, tpr / 100 * px_per_km2, color=color, label=name)
        for row in (0, 1):
            axes5[row, 0 if g == 3 else 1].plot(fpr / 100 * px_per_km2, tpr / 100 * px_per_km2, color=color, label=name)
            axes6[row, 0 if g == 3 else 1].plot(fpr / 100 * px_per_km2, tpr / 100 * px_per_km2, color=color, label=name)
        axes7[0 if g == 3 else 1].plot(fpr / 100 * px_per_km2, tpr / 100 * px_per_km2, color=color, label=name)
        tpr_1pct = 100 * np.mean(values > threshold_1pct)
        found = 100 * fields_found[g] / fields_total[g]
        peak = np.argmax(false_blobs)
        ax2.plot(np.maximum(false_blobs[peak:], 0.05), found[peak:], color=color, label=name)
        ax2.plot(false_blobs[peak], found[peak], "x", color=color)
        found_at_1pct = 100 * found_1pct[g] / fields_total[g]
        ax2.plot(blobs_1pct, found_at_1pct, "*", color=color, ms=13, mec="black", mew=0.6)
        print(f"{name:22s} {g} dB  at 1% false positives (threshold {threshold_1pct:.2f} dB): {tpr_1pct:.1f}% of pixels, "
              f"{blobs_1pct:.0f} false blobs per box, {found_at_1pct:.0f}% of fields found")
        print(f"{name:22s} {g} dB  elbow: {fpr[k]:.0f}% false positives, {tpr[k]:.0f}% detected")
        for target in (1, 10, 100):
            j = peak + np.argmin(np.abs(np.log(np.maximum(false_blobs[peak:], 1e-3)) - np.log(target)))
            print(f"      ~{target:>3} false blobs per box ({false_blobs[j]:.1f}): {found[j]:.0f}% of {g} dB fields found "
                  f"(threshold {blob_thresholds[j]:.1f} dB)")

for ax1, g in zip(axes1, (3, 2)):
    ax1.plot([0, 1], [0, 1], ":", color="black", lw=0.8)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_aspect("equal")
    ax1.set_xlabel("false positive rate (flags per unchanged pixel)")
    ax1.set_ylabel("true positive rate (flags per changed pixel)")
    ax1.axvline(0.01, color="black", ls="--", lw=0.8)
    ax1.set_title(f"{g} dB change")
    ax1.grid(alpha=0.3)
axes1[0].legend(loc="lower right", fontsize=9)
for ax3, g in zip(axes3, (3, 2)):
    ax3.set_xscale("log")
    ax3.set_xlim(0.5, 1200)
    ax3.set_ylim(0, 1)
    ax3.axvline(0.01 * px_per_km2, color="black", ls="--", lw=0.8)
    ax3.set_xlabel("false alarms (flagged pixels per km$^2$ of unchanged ground)")
    ax3.set_ylabel("true positive rate (flags per changed pixel)")
    ax3.set_title(f"{g} dB change")
    ax3.grid(alpha=0.3, which="both")
axes3[0].legend(loc="upper left", fontsize=9)
fig3.suptitle("ROC on Test Box")
fig3.tight_layout(rect=(0, 0.03, 1, 1))
add_notice(fig3)
fig3.savefig(out_dir / "roc_per_km2.png", dpi=120)
for ax4, g in zip(axes4, (3, 2)):
    ax4.set_xscale("log")
    ax4.set_xlim(0.5, 1200)
    ax4.set_ylim(0, px_per_km2)
    ax4.axvline(0.01 * px_per_km2, color="black", ls="--", lw=0.8)
    ax4.set_xlabel("false alarms (flagged pixels per km$^2$ of unchanged ground)")
    ax4.set_ylabel("detections (flagged pixels per km$^2$ of changed ground)")
    ax4.set_title(f"{g} dB change")
    ax4.grid(alpha=0.3, which="both")
axes4[0].legend(loc="upper left", fontsize=9)
fig4.suptitle("ROC on Test Box")
fig4.tight_layout(rect=(0, 0.03, 1, 1))
add_notice(fig4)
fig4.savefig(out_dir / "roc_per_km2_both.png", dpi=120)
for row, xmax, note in ((0, px_per_km2, "full range"), (1, 100, "zoomed to 0-100 false alarms per km$^2$")):
    for col, g in enumerate((3, 2)):
        ax5 = axes5[row, col]
        ax5.set_xlim(0, xmax)
        ax5.set_ylim(0, px_per_km2)
        ax5.axvline(0.01 * px_per_km2, color="black", ls="--", lw=0.8)
        if row == 0:
            ax5.plot([0, px_per_km2], [0, px_per_km2], ":", color="black", lw=0.8)
        ax5.set_xlabel("false alarms (flagged pixels per km$^2$ of unchanged ground)")
        ax5.set_ylabel("detections (flagged pixels per km$^2$ of changed ground)")
        ax5.set_title(f"{g} dB change, {note}", fontsize=10)
        ax5.grid(alpha=0.3)
axes5[0, 0].legend(loc="lower right", fontsize=9)
fig5.suptitle("ROC on Test Box")
fig5.tight_layout(rect=(0, 0.02, 1, 1))
add_notice(fig5)
fig5.savefig(out_dir / "roc_per_km2_linear.png", dpi=110)
for row, top, note in ((0, px_per_km2, "full range"), (1, 100, "zoomed to 0-100 on both axes")):
    for col, g in enumerate((3, 2)):
        ax6 = axes6[row, col]
        ax6.set_xlim(0, top)
        ax6.set_ylim(0, top)
        ax6.set_aspect("equal")
        ax6.plot([0, top], [0, top], ":", color="black", lw=0.8)
        ax6.axvline(0.01 * px_per_km2, color="black", ls="--", lw=0.8)
        ax6.set_xlabel("false alarms per km$^2$ (unchanged ground)", fontsize=9)
        ax6.set_ylabel("detections per km$^2$ (changed ground)", fontsize=9)
        ax6.set_title(f"{g} dB change, {note}", fontsize=10)
        ax6.grid(alpha=0.3)
axes6[0, 0].legend(loc="lower right", fontsize=8)
fig6.suptitle("ROC on Test Box (same spacing on both axes)")
fig6.tight_layout(rect=(0, 0.02, 1, 1))
add_notice(fig6)
fig6.savefig(out_dir / "roc_per_km2_equal.png", dpi=110)
for ax7, g in zip(axes7, (3, 2)):
    ax7.set_xlim(0, 100)
    ax7.set_ylim(0, px_per_km2)
    ax7.axvline(0.01 * px_per_km2, color="black", ls="--", lw=0.8)
    ax7.set_xlabel("false alarms (flagged pixels per km$^2$ of unchanged ground)")
    ax7.set_ylabel("detections (flagged pixels per km$^2$ of changed ground)")
    ax7.set_title(f"{g} dB change")
    ax7.grid(alpha=0.3)
axes7[0].legend(loc="lower right", fontsize=9)
fig7.suptitle("ROC on Test Box")
fig7.tight_layout(rect=(0, 0.03, 1, 1))
add_notice(fig7)
fig7.savefig(out_dir / "roc_zoomed.png", dpi=120)
fig1.suptitle("ROC on Test Box")
fig1.tight_layout(rect=(0, 0.03, 1, 1))
add_notice(fig1)
fig1.savefig(out_dir / "roc_standard.png", dpi=120)

for ax2, g in zip(axes2, (3, 2)):
    ax2.set_xscale("log")
    ax2.set_xlim(0.1, 3000)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel(f"false alarms per test box per pass pair (blobs; box = {box_km2:.0f} km2)")
    ax2.set_ylabel(f"changed fields found (%), {g} dB")
    ax2.set_title(f"{g} dB changes")
    ax2.grid(alpha=0.3, which="both")
axes2[0].legend(loc="upper left", fontsize=9)
fig2.suptitle("In counts: false-alarm blobs an analyst would have to check vs changed fields found\n"
              "(a field is found when at least half of its pixels are flagged; star = our 1% threshold; x = most blobs, beyond it they merge)")
fig2.tight_layout(rect=(0, 0.03, 1, 1))
add_notice(fig2)
fig2.savefig(out_dir / "roc_counts.png", dpi=120)
