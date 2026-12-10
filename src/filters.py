"""
The classical baseline: a boxcar (moving-average) speckle filter.

Takes and returns LINEAR intensity (gamma0 power), shape (H, W).
Speckle model: I = R * n with n ~ Gamma(L, 1/L), E[n] = 1. Averaging N independent pixels of
the same reflectivity R divides the speckle variance by N, at the cost of resolution.

NaN / non-positive pixels (no data) are filled for the pass and set back to NaN afterwards.
"""
import numpy as np
from scipy import ndimage


def fill_nan(img):
    """
    Replace non-finite / non-positive pixels by the mean of their valid 5x5 neighbours;
    pixels with no valid neighbour (the no-data area outside a burst) get the global median.
    Returns the filled float64 image and the boolean mask of pixels that were bad.
    """
    bad = ~(np.isfinite(img) & (img > 0))
    if not bad.any():
        return img.astype(np.float64), bad
    w = (~bad).astype(np.float64)
    x = np.where(bad, 0.0, img).astype(np.float64)
    s = ndimage.uniform_filter(x, 5, mode="reflect")
    n = ndimage.uniform_filter(w, 5, mode="reflect")
    local = np.divide(s, n, out=np.zeros_like(s), where=n > 1e-6)
    out = np.where(bad, local, x)
    hole = bad & (n <= 1e-6)
    if hole.any():
        out[hole] = np.median(x[~bad])
    return out, bad


def boxcar(img, win=5):
    """Mean over a win x win window (win odd)."""
    x, bad = fill_nan(img)
    out = ndimage.uniform_filter(x, win, mode="reflect").astype(np.float32)
    out[bad] = np.nan
    return out
