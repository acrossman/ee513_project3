"""
Fabrication check: does a despeckler invent detail, or erase real detail?

Two tests on the real winter images, where the right answer is known:

1. Flat field (invention). n = I_t / reference_t is this date's real speckle with the scene
   divided out (its spatial correlation included). Dividing n by its own 15x15 local mean
   removes leftover field-to-field change; speckle is correlated over only 2-3 px, so it
   survives. c * n is then a CONSTANT scene: any structure a filter puts into F(c * n) was
   invented. Score: fraction of output pixels more than 1 dB from the median.
2. Point targets (erasure). Single bright pixels (+20 dB over the local mean, like a corner
   reflector or a pylon) are added on a 14 px grid: I' = I + A. Score: the fraction of the
   added power still present in the 7x7 window around the point,
       sum over 7x7 of (F(I') - F(I)) / A     (1 = kept, 0 = erased).
   Subtracting F(I) leaves only what the filter did to the target.
"""
import numpy as np
from scipy import ndimage

from evaluate import add_notice, bootstrap_mean, db, loo_reference
from filters import fill_nan

POINT_GAIN_DB = 20
SPACING = 14


def flat_field(img_t, ref_t, valid):
    """A constant scene (the box median) times this date's real speckle."""
    n = np.where(valid, img_t / ref_t, 1.0)
    n = n / ndimage.uniform_filter(n, 15)
    return float(np.median(img_t[valid])) * n


def point_sites(stable, rng, spacing=SPACING, margin=10):
    """Jittered grid of sites whose 7x7 neighbourhood is all stable pixels."""
    H, W = stable.shape
    sites = []
    for r in range(margin, H - margin, spacing):
        for c in range(margin, W - margin, spacing):
            rr, cc = r + rng.integers(-2, 3), c + rng.integers(-2, 3)
            if stable[rr - 3:rr + 4, cc - 3:cc + 4].all():
                sites.append((rr, cc))
    return sites


def add_points(img_t, ref_t, sites):
    """img_t plus +20 dB single-pixel targets at `sites`; returns (new image, added power)."""
    A = np.zeros_like(img_t)
    loc = ndimage.uniform_filter(fill_nan(ref_t)[0], 5)
    for r, c in sites:
        A[r, c] = 10 ** (POINT_GAIN_DB / 10) * loc[r, c]
    if not all(np.isfinite(A[r, c]) and A[r, c] > 0 for r, c in sites):
        raise ValueError("a point target was not injected")
    return img_t + A, A


def check(box, f, seed=0):
    """Both tests for one filter f over all dates of the box; mean [95% CI] per test."""
    img, valid = box["img"], box["valid"]
    stable = box["stable"] & valid
    ref = loo_reference(img)
    sites = point_sites(stable, np.random.default_rng(seed))
    kept, flat_off = [], []
    for t in range(img.shape[0]):
        out = db(f(flat_field(img[t], ref[t], valid))[stable])
        flat_off.append(np.mean(np.abs(out - np.median(out)) > 1.0))
        with_pts, A = add_points(img[t], ref[t], sites)
        d = f(with_pts).astype(np.float64) - f(img[t]).astype(np.float64)
        kept += [d[r - 3:r + 4, c - 3:c + 4].sum() / A[r, c] for r, c in sites]
    if not np.all(np.isfinite(kept)):
        raise ValueError("a point-target score is not finite")
    return {"flat_field_off_1db": bootstrap_mean(flat_off, seed=seed),
            "point_power_kept": bootstrap_mean(kept, seed=seed),
            "n_points": len(kept)}


def figure(box, methods, out, size=64, t=2):
    """Top row: the flat field through each method. Bottom row: injected point targets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img, valid = box["img"], box["valid"]
    ref = loo_reference(img)
    H, W = img.shape[1:]
    r0, c0 = (H - size) // 2, (W - size) // 2
    sl = (slice(r0, r0 + size), slice(c0, c0 + size))
    flat = flat_field(img[t], ref[t], valid)
    sites = [(r, c) for r in range(r0 + 8, r0 + size - 4, 16) for c in range(c0 + 8, c0 + size - 4, 16)]
    pts, _ = add_points(img[t], ref[t], sites)
    level = db(float(np.median(img[t][valid])))
    lo_p, hi_p = np.nanpercentile(db(ref[t][sl]), [2, 99.5])
    cols = [("input", None)] + list(methods.items())
    fig, axs = plt.subplots(2, len(cols), figsize=(2.5 * len(cols), 5.2))
    for j, (name, f) in enumerate(cols):
        g = (lambda x: x) if f is None else f
        axs[0, j].imshow(db(g(flat)[sl]), cmap="viridis", vmin=level - 6, vmax=level + 6, interpolation="nearest")
        axs[1, j].imshow(db(g(pts)[sl]), cmap="viridis", vmin=lo_p - 2, vmax=hi_p + 12, interpolation="nearest")
        axs[0, j].set_title(name, fontsize=9)
        for a in axs[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    axs[0, 0].set_ylabel("flat field\n(any structure is invented)", fontsize=8)
    axs[1, 0].set_ylabel("+20 dB point targets\n(16 px grid)", fontsize=8)
    fig.suptitle(f"Fabrication check, {box['name']} box, {box['dates'][t]}, {size} x {size} px", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    add_notice(fig)
    fig.savefig(out, dpi=140)
    plt.close(fig)
