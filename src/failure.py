"""
Failure crop: the changes Noise2Noise misses at the operating point.

One winter pair of the box (the first date pair, with the same injected patches and the same
1% false-alarm thresholds as evaluate.evaluate). For the largest injected change of each size
(1, 2 and 3 dB), the figure shows, pixel by pixel, whether the DCT threshold and Noise2Noise
caught it: both, only one of them, or neither.
"""
import itertools

import numpy as np

from evaluate import FAR, add_notice, db, inject, make_patches

AGREEMENT = {"both missed": (0.0, 0.0, 0.0)}


def agreement_colours():
    from matplotlib import colormaps
    viridis = colormaps["viridis"]
    return {"both caught": viridis(0.95)[:3], "only the DCT caught": viridis(0.6)[:3],
            "only Noise2Noise caught": viridis(0.3)[:3], **AGREEMENT}


def missed_changes(box, methods, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    img, ok = box["img"], box["valid"]
    st = box["stable"] & ok
    T = img.shape[0]
    pairs = list(itertools.combinations(range(T), 2))
    gain, patch_id = make_patches(img.shape[1:], st, np.random.default_rng(0))   # evaluate()'s layout for pair 0
    a, b = pairs[0]
    res, flags = {}, {}
    for name, f in methods.items():
        g = (lambda x: x) if f is None else f
        filt = np.stack([g(img[t]) for t in range(T)]).astype(np.float64)
        clean = np.concatenate([np.abs(db(filt[i][st]) - db(filt[j][st])) for i, j in pairs])
        thr = float(np.quantile(clean, 1 - FAR))
        flags[name] = np.abs(db(g(inject(img[a], gain))) - db(filt[b])) > thr
        res[name] = {"threshold_db": thr,
                     **{f"det_{k}db": float(flags[name][ok & (np.abs(gain) == k)].mean()) for k in (1, 2, 3)}}

    inside = (gain != 0) & ok
    dct, n2n = flags["dct"], flags["n2n"]
    classes = {"both caught": inside & dct & n2n, "only the DCT caught": inside & dct & ~n2n,
               "only Noise2Noise caught": inside & ~dct & n2n, "both missed": inside & ~dct & ~n2n}
    colours = agreement_colours()
    rgb = np.ones(gain.shape + (3,)) * 0.92
    for key, mask in classes.items():
        rgb[mask] = colours[key]

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    margin = 4
    for ax, size in zip(axs, (1, 2, 3)):
        ids = [i for i in np.unique(patch_id[patch_id >= 0]) if abs(gain[patch_id == i][0]) == size]
        biggest = max(ids, key=lambda i: (patch_id == i).sum())
        m = patch_id == biggest
        rows, cols = np.nonzero(m)
        r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, gain.shape[0])
        c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, gain.shape[1])
        ax.imshow(rgb[r0:r1, c0:c1], interpolation="nearest")
        ax.add_patch(Rectangle((cols.min() - c0 - 0.5, rows.min() - r0 - 0.5), cols.max() - cols.min() + 1,
                               rows.max() - rows.min() + 1, fill=False, ec="gray", lw=1.5))
        share = {k: 100 * v[m].mean() for k, v in classes.items()}
        ax.set_title(f"{gain[m][0]:+.0f} dB change ({m.sum()} px)\nboth {share['both caught']:.0f}%, "
                     f"DCT only {share['only the DCT caught']:.0f}%, N2N only {share['only Noise2Noise caught']:.0f}%, "
                     f"both missed {share['both missed']:.0f}%", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.legend(handles=[Patch(facecolor=c, edgecolor="gray", label=k) for k, c in colours.items()],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    add_notice(fig)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return res
