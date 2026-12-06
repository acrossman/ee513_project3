import sys
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from scipy.special import gammaln, polygamma
from scipy.optimize import brentq
from scipy.stats import norm

folder, out = sys.argv[1], sys.argv[2]
a_date, b_date = sys.argv[3], sys.argv[4]


def load(d):
    with rasterio.open(f"{folder}/{d}_VV.tif") as src:
        return src.read(1)


a, b = load(a_date), load(b_date)
ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
z = np.log(b[ok] / a[ok])
db = 10 / np.log(10)


def log_ratio_pdf(z, L):
    return np.exp(gammaln(2 * L) - 2 * gammaln(L) + L * z - 2 * L * np.log1p(np.exp(z)))


L_var = brentq(lambda L: 2 * polygamma(1, L) - z.var(), 0.3, 200)
mad_sigma = 1.4826 * np.median(np.abs(z - np.median(z)))
L_mad = brentq(lambda L: 2 * polygamma(1, L) - mad_sigma ** 2, 0.3, 200)

r = np.log(load(b_date) / load(a_date))
r = np.nan_to_num(r - np.nanmean(r))
def corr(dy, dx):
    p = r[:r.shape[0] - dy, :r.shape[1] - dx]
    q = r[dy:, dx:]
    return np.corrcoef(p.ravel(), q.ravel())[0, 1]

print(f"pixels {z.size}, mean {z.mean() * db:+.2f} dB, std {z.std() * db:.2f} dB, robust std {mad_sigma * db:.2f} dB")
print(f"ENL from variance: L = {L_var:.1f};  from robust spread: L = {L_mad:.1f}")
print(f"excess kurtosis: data {((z - z.mean()) ** 4).mean() / z.var() ** 2 - 3:.2f}, "
      f"log-ratio model {polygamma(3, L_mad) * 2 / (2 * polygamma(1, L_mad)) ** 2:.2f}, Gaussian 0")
for k in [1, 2, 3]:
    print(f"correlation at lag {k}: along a row {corr(0, k):.2f}, down a column {corr(k, 0):.2f}")
for t in [3, 6, 9]:
    zt = t / db
    model = 2 * np.trapezoid(log_ratio_pdf(np.linspace(zt, 15, 20000), L_mad), np.linspace(zt, 15, 20000))
    print(f"|residual| > {t} dB: data {np.mean(np.abs(z) > zt) * 100:.2f}%, model {model * 100:.2f}%, "
          f"Gaussian {2 * norm.sf(zt, 0, np.sqrt(2 * polygamma(1, L_mad))) * 100:.2f}%")

grid = np.linspace(-14, 14, 600)
zg = grid / db
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for ax, log_y in [(axes[0], False), (axes[1], True)]:
    ax.hist(z * db, bins=np.arange(-14, 14.25, 0.25), density=True, color="lightgray", label="data")
    ax.plot(grid, log_ratio_pdf(zg, L_mad) / db, color="tab:blue",
            label=f"Gamma speckle model, L = {L_mad:.1f}")
    ax.plot(grid, norm.pdf(zg, 0, np.sqrt(2 * polygamma(1, L_mad))) / db, "--", color="tab:orange",
            label="Gaussian, same spread")
    ax.set_xlabel(f"residual, {b_date} minus {a_date} (dB)")
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 0.5)
        ax.set_title("log scale: the tails")
    else:
        ax.set_title("linear scale: the core")
ax.legend(fontsize=8)
fig.suptitle(f"Test box: histogram of the raw residual, {z.size} pixels\nContains modified Copernicus Sentinel data 2025")
fig.tight_layout()
fig.savefig(out, dpi=110)
