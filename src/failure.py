"""
Failure crop: the changes Noise2Noise misses at the operating point.

One winter pair of the box (the first date pair, with the same injected patches and the same
1% false-alarm thresholds as evaluate.evaluate). For each method, the figure shows which
pixels get flagged as changed, over the injected patches.
"""
import itertools

import numpy as np

from evaluate import FAR, add_notice, db, inject, make_patches


def missed_changes(box, methods, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img, ok = box["img"], box["valid"]
    st = box["stable"] & ok
    T = img.shape[0]
    pairs = list(itertools.combinations(range(T), 2))
    gain, _ = make_patches(img.shape[1:], st, np.random.default_rng(0))   # evaluate()'s layout for pair 0
    a, b = pairs[0]
    res, panels = {}, []
    for name, f in methods.items():
        g = (lambda x: x) if f is None else f
        filt = np.stack([g(img[t]) for t in range(T)]).astype(np.float64)
        clean = np.concatenate([np.abs(db(filt[i][st]) - db(filt[j][st])) for i, j in pairs])
        thr = float(np.quantile(clean, 1 - FAR))
        flag = np.abs(db(g(inject(img[a], gain))) - db(filt[b])) > thr
        res[name] = {"threshold_db": thr,
                     **{f"det_{k}db": float(flag[ok & (np.abs(gain) == k)].mean()) for k in (1, 2, 3)}}
        panels.append((f"{name}: threshold {thr:.1f} dB\n3 dB patches caught: {100*res[name]['det_3db']:.0f}%", flag))

    fig, axs = plt.subplots(1, len(panels) + 1, figsize=(3.0 * (len(panels) + 1), 3.5))
    axs[0].imshow(gain, cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
    axs[0].set_title("injected change (dB)\nred = brighter, blue = darker", fontsize=8)
    for ax, (title, fl) in zip(axs[1:], panels):
        ax.imshow(np.where(gain != 0, 0.35, 0) + fl, cmap="magma", vmin=0, vmax=1.35, interpolation="nearest")
        ax.set_title(title, fontsize=8)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{box['name']} box, {box['dates'][a]} vs {box['dates'][b]}, each method at its own 1% false-alarm "
                 "threshold.\nPurple: injected patch. Yellow: patch pixel caught. Orange: flagged outside a patch.",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    add_notice(fig)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return res
