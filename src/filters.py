"""
The classical filters: a boxcar (moving-average) speckle filter, and DCT hard thresholding
(the tuned classical baseline).

Takes and returns LINEAR intensity (gamma0 power), shape (H, W).
Speckle model: I = R * n with n ~ Gamma(L, 1/L), E[n] = 1. Averaging N independent pixels of
the same reflectivity R divides the speckle variance by N, at the cost of resolution.

NaN / non-positive pixels (no data) are filled for the pass and set back to NaN afterwards.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from scipy.fft import dctn, idctn
from scipy.special import digamma, polygamma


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


def log_speckle_moments(L):
    """Mean and standard deviation of ln(n) for n ~ Gamma(L, 1/L): psi(L) - ln L and sqrt(psi'(L))."""
    return float(digamma(L) - np.log(L)), float(np.sqrt(polygamma(1, L)))


def dct_threshold(img, k=2.7, L=7.8, n=8):
    """
    DCT hard thresholding on ln(I) (Lecture 10, slide 25): BM3D without the block matching.
    Every overlapping n x n patch is transformed with an orthonormal 2-D DCT; coefficients with
    |c| <= k * sigma are set to 0 (the patch mean, (0,0), is always kept); patches are inverted
    and each pixel's estimates averaged with weight 1 / (coefficients kept).
    In the log domain speckle is additive with standard deviation sigma = sqrt(psi'(L)) and mean
    psi(L) - ln L; that mean is removed at the end so the output is not biased dark.
    """
    x, bad = fill_nan(img)
    bias, sigma = log_speckle_moments(L)
    z = np.log(x)
    patches = sliding_window_view(z, (n, n))
    coef = dctn(patches, axes=(2, 3), norm="ortho")
    keep = np.abs(coef) > k * sigma
    keep[:, :, 0, 0] = True
    back = idctn(coef * keep, axes=(2, 3), norm="ortho")
    weight = 1.0 / keep.sum(axis=(2, 3))
    rows, cols = weight.shape
    total = np.zeros_like(z)
    count = np.zeros_like(z)
    for i in range(n):
        for j in range(n):
            total[i:i + rows, j:j + cols] += weight * back[:, :, i, j]
            count[i:i + rows, j:j + cols] += weight
    out = np.exp(total / count - bias).astype(np.float32)
    out[bad] = np.nan
    return out
