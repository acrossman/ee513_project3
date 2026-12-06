import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dctn, idctn

SIGMA = 0.1
N = 8
COUNT = 16
HALF = 19
STEP = 3
LAM = 2.7
REF = (20, 12)
K = 5


def scene(size, seed):
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 0.3)
    for _ in range(size // 8):
        r, c = rng.integers(0, size, 2)
        h, w = rng.integers(6, size // 3, 2)
        img[r:r + h, c:c + w] = rng.uniform(0.15, 0.7)
    return img


def test_scene():
    img = np.full((64, 64), 0.3)
    img[8:40, 4:30] = 0.6
    img[36:60, 34:60] = 0.45
    img[44:47, :] = 0.8
    img[14, 46] = 1.0
    return img


def psnr(estimate, clean):
    return -10 * np.log10(np.mean((estimate - clean) ** 2))


def match(img, i, j):
    rows, cols = img.shape
    patches = sliding_window_view(img, (N, N))
    i0, i1 = max(0, i - HALF), min(rows - N, i + HALF)
    j0, j1 = max(0, j - HALF), min(cols - N, j + HALF)
    d2 = ((patches[i0:i1 + 1, j0:j1 + 1] - patches[i, j]) ** 2).mean(axis=(2, 3))
    best = np.argsort(d2, axis=None)[:COUNT]
    ii, jj = np.unravel_index(best, d2.shape)
    return np.stack([ii + i0, jj + j0], axis=1), d2.ravel()[best]


def haar_matrix(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.vstack([np.kron(h, [1, 1]), np.kron(np.eye(h.shape[0]), [1, -1])]) / np.sqrt(2)
    return h


def filter_stack(stack):
    haar = haar_matrix(COUNT)
    coef = np.tensordot(haar, dctn(stack, axes=(1, 2), norm="ortho"), axes=(1, 0))
    keep = np.abs(coef) > LAM * SIGMA
    coef = coef * keep
    back = idctn(np.tensordot(haar.T, coef, axes=(1, 0)), axes=(1, 2), norm="ortho")
    return back, keep.sum()


def bm3d_pass1(noisy):
    rows, cols = noisy.shape
    total = np.zeros_like(noisy)
    weight = np.zeros_like(noisy)
    refs_i = list(range(0, rows - N, STEP)) + [rows - N]
    refs_j = list(range(0, cols - N, STEP)) + [cols - N]
    for i in refs_i:
        for j in refs_j:
            pos, _ = match(noisy, i, j)
            stack = np.stack([noisy[a:a + N, b:b + N] for a, b in pos])
            back, kept = filter_stack(stack)
            w = 1 / max(kept, 1)
            for (a, b), patch in zip(pos, back):
                total[a:a + N, b:b + N] += w * patch
                weight[a:a + N, b:b + N] += w
    return total / weight


def patch_rows(img):
    return sliding_window_view(np.pad(img, K // 2, mode="reflect"), (K, K)).reshape(-1, K * K)


def learn_filter(noisy_input, target):
    w, *_ = np.linalg.lstsq(patch_rows(noisy_input), target.ravel(), rcond=None)
    return w.reshape(K, K)


def apply_filter(img, w):
    return (patch_rows(img) @ w.ravel()).reshape(img.shape)


rng = np.random.default_rng(20261205)
x = test_scene()
y = x + SIGMA * rng.standard_normal(x.shape)

pos, d2 = match(y, *REF)
stack = np.stack([y[a:a + N, b:b + N] for a, b in pos])
clean_stack = np.stack([x[a:a + N, b:b + N] for a, b in pos])
back, kept = filter_stack(stack)
basic = bm3d_pass1(y)

train_clean = scene(256, 7)
y1 = train_clean + SIGMA * rng.standard_normal(train_clean.shape)
y2 = train_clean + SIGMA * rng.standard_normal(train_clean.shape)
w_n2c = learn_filter(y1, train_clean)
w_n2n = learn_filter(y1, y2)
out_n2c = apply_filter(y, w_n2c)
out_n2n = apply_filter(y, w_n2n)

pixel = 0.6
targets = pixel + SIGMA * rng.standard_normal(1000)
guesses = np.linspace(0.4, 0.8, 4001)
losses = [np.mean((g - targets) ** 2) for g in guesses]
best_guess = guesses[np.argmin(losses)]

tau = LAM * SIGMA
haar = haar_matrix(COUNT)
dct_stack = dctn(stack, axes=(1, 2), norm="ortho")
coef3d = np.tensordot(haar, dct_stack, axes=(1, 0))
clean_coef3d = np.tensordot(haar, dctn(clean_stack, axes=(1, 2), norm="ortho"), axes=(1, 0))
dc_column = dct_stack[:, 0, 0]
dc_haar = coef3d[:, 0, 0]
noise_coefs = np.delete(coef3d.ravel(), 0)
alone_kept = [(np.abs(dct_stack[k]) > tau).sum() for k in range(COUNT)]
second_ref = np.sort(np.abs(dct_stack[0]).ravel())[::-1][1]

numbers = {
    "Tau": f"{tau:.2f}",
    "RefMean": f"{stack[0].mean():.3f}",
    "RefDC": f"{dct_stack[0, 0, 0]:.2f}",
    "RefSecond": f"{second_ref:.2f}",
    "DctNoiseStd": f"{np.delete(dct_stack.reshape(COUNT, -1), 0, axis=1).std():.3f}",
    "AloneMin": f"{min(alone_kept)}",
    "AloneMax": f"{max(alone_kept)}",
    "AloneTotal": f"{sum(alone_kept)}",
    "DcMin": f"{dc_column.min():.2f}",
    "DcMax": f"{dc_column.max():.2f}",
    "DcHaarFirst": f"{dc_haar[0]:.2f}",
    "DcHaarRestMax": f"{np.abs(dc_haar[1:]).max():.2f}",
    "DcAfter": f"{dc_haar[0] / 4:.2f}",
    "MeanAfter": f"{dc_haar[0] / 4 / 8:.3f}",
    "ThreeDNoiseStd": f"{noise_coefs.std():.3f}",
    "CleanKept": f"{(np.abs(clean_coef3d) > tau).sum()}",
    "CleanFirst": f"{clean_coef3d[0, 0, 0]:.1f}",
    "NoiseKept": f"{kept - 1}",
    "NoiseExpected": f"{1023 * 0.007:.0f}",
    "NoiseSigma": f"{SIGMA}",
    "TwoSigmaSq": f"{2 * SIGMA ** 2:.3f}",
    "DtwoSecond": f"{d2[1]:.3f}",
    "DtwoWorst": f"{d2[-1]:.3f}",
    "Kept": f"{kept}",
    "KeptPct": f"{100 * kept / stack.size:.1f}",
    "StackErrIn": f"{np.sqrt(np.mean((stack - clean_stack) ** 2)):.3f}",
    "StackErrOut": f"{np.sqrt(np.mean((back - clean_stack) ** 2)):.3f}",
    "PsnrNoisy": f"{psnr(y, x):.1f}",
    "PsnrBasic": f"{psnr(basic, x):.1f}",
    "PsnrNtwoC": f"{psnr(out_n2c, x):.1f}",
    "PsnrNtwoN": f"{psnr(out_n2n, x):.1f}",
    "WeightDiff": f"{np.abs(w_n2n - w_n2c).max():.3f}",
    "WeightCenter": f"{w_n2c[K // 2, K // 2]:.3f}",
    "WeightSum": f"{w_n2c.sum():.3f}",
    "TrainPixels": f"{train_clean.size:,}".replace(",", "{,}"),
    "BestGuess": f"{best_guess:.3f}",
    "TargetMean": f"{targets.mean():.3f}",
    "LossAtTruth": f"{np.mean((pixel - targets) ** 2):.4f}",
    "SigmaSq": f"{SIGMA ** 2:.4f}",
}
with open("numbers.tex", "w") as f:
    for name, value in numbers.items():
        f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")
for name, value in numbers.items():
    print(f"{name:13s} {value}")


def show(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
show(axes[0], x, "clean scene")
show(axes[1], y, f"noisy, sigma = {SIGMA}: {psnr(y, x):.1f} dB")
for k, (a, b) in enumerate(pos):
    axes[1].add_patch(Rectangle((b - 0.5, a - 0.5), N, N, fill=False,
                                ec="orange" if k == 0 else "deepskyblue", lw=1.4 if k == 0 else 0.6))
show(axes[2], basic, f"BM3D pass 1: {psnr(basic, x):.1f} dB")
fig.tight_layout()
fig.savefig("bm3d_example.png", dpi=200)

fig, axes = plt.subplots(2, COUNT, figsize=(9, 1.5))
for k in range(COUNT):
    show(axes[0, k], stack[k], "ref" if k == 0 else f"{k}")
    show(axes[1, k], back[k], "")
fig.text(0.005, 0.70, "noisy", fontsize=8, rotation=90, va="center")
fig.text(0.005, 0.25, "filtered", fontsize=8, rotation=90, va="center")
fig.subplots_adjust(left=0.02, right=1, top=0.82, bottom=0, wspace=0.08, hspace=0.05)
fig.savefig("bm3d_stack.png", dpi=200)

fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
lim = np.abs(w_n2c).max()
for ax, w, title in [(axes[0], w_n2c, "weights, clean targets"), (axes[1], w_n2n, "weights, noisy targets")]:
    ax.imshow(w, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for (r, c), v in np.ndenumerate(w):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
show(axes[2], out_n2c, f"clean targets: {psnr(out_n2c, x):.1f} dB")
show(axes[3], out_n2n, f"noisy targets: {psnr(out_n2n, x):.1f} dB")
fig.tight_layout()
fig.savefig("n2n_example.png", dpi=200)

fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
im = axes[0].imshow(np.abs(dct_stack[0]), cmap="magma", norm=plt.matplotlib.colors.LogNorm(0.01, 5))
axes[0].set_title("|2-D DCT| of the reference patch", fontsize=9)
axes[0].set_xlabel("horizontal frequency", fontsize=8)
axes[0].set_ylabel("vertical frequency", fontsize=8)
axes[0].set_xticks([])
axes[0].set_yticks([])
fig.colorbar(im, ax=axes[0], fraction=0.046)

idx = np.arange(1, COUNT)
axes[1].axhspan(-tau, tau, color="tab:orange", alpha=0.3, label="zeroed: |value| < 2.7 sigma")
axes[1].plot(idx, dc_haar[1:], "s", ms=4, color="tab:blue", label="Haar outputs 1-15")
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylim(-0.4, 0.4)
axes[1].set_xticks(idx)
axes[1].set_xlabel("Haar output (differences between patches)", fontsize=8)
axes[1].set_title(f"DCT (0,0), down the stack: output 0 = {dc_haar[0]:.2f}, kept", fontsize=9)
axes[1].legend(fontsize=6, loc="upper right")
axes[1].tick_params(labelsize=7)

mags = np.sort(np.abs(coef3d).ravel())[::-1]
clean_mags = np.sort(np.abs(clean_coef3d).ravel())[::-1]
axes[2].semilogy(np.arange(1, mags.size + 1), mags, color="tab:blue", label="noisy stack")
axes[2].semilogy(np.arange(1, clean_mags.size + 1), np.maximum(clean_mags, 1e-4), color="black", lw=1, label="clean stack")
axes[2].axhline(tau, color="tab:orange", ls="--", label="threshold 2.7 sigma")
axes[2].set_ylim(1e-3, 50)
axes[2].set_xscale("log")
axes[2].set_xlabel("coefficient rank (of 1024)", fontsize=8)
axes[2].set_title("all 3-D coefficients, largest first", fontsize=9)
axes[2].legend(fontsize=6)
axes[2].tick_params(labelsize=7)
fig.tight_layout()
fig.savefig("bm3d_transform.png", dpi=200)
