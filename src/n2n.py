"""
Noise2Noise despeckler for Sentinel-1 RTC backscatter.

Training pairs are two passes over the same ground (12+ days apart): speckle is
independent between passes, the reflectivity R is (mostly) the same. The network sees
pass A and is scored against pass B.

Model: Despeckler(I) -> R_hat, both LINEAR intensity, so the exported ONNX file takes
raw gamma0. Inside: x = (ln I - mu) / sd  ->  small U-Net
-> delta;  R_hat = exp(ln I + delta)  (residual in the log domain).

Loss: Gamma negative log-likelihood of the target intensity t given mean R_hat,
    l = ln R_hat + t / R_hat     (constants dropped).
For fixed input, E_t[l] is minimised at R_hat = E[t | input] = R, because the target's
speckle has mean 1 and is independent of the input's. So the network estimates R itself,
unbiased in linear power, with no log-domain bias correction (unlike BM3D on ln I), and
the loss is scale-free (a 10 dB brighter field weighs the same as a dark one).

Change masking: pixels where the 7x7-averaged pair ratio shows a field-scale change
(> CHANGE_K robust sigmas of the batch), grown by 3 px, are left out of the loss.

Usage:
  uv run --group learning python src/n2n.py --steps 4000 --tag unet16
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ROOT, WINTER, load_box  # noqa: E402

CHANGE_K = 3.5


# ----------------------------------------------------------------------------- networks

def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Two-level U-Net; receptive field ~ 44 px (1.3 km), enough for field-scale context."""

    def __init__(self, base=16):
        super().__init__()
        b = base
        self.e1, self.e2, self.mid = conv_block(1, b), conv_block(b, 2 * b), conv_block(2 * b, 4 * b)
        self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2)
        self.d2 = conv_block(4 * b, 2 * b)
        self.u1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2)
        self.d1 = conv_block(2 * b, b)
        self.out = nn.Conv2d(b, 1, 1)
        nn.init.zeros_(self.out.weight)   # start as the identity (delta = 0)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(tF.max_pool2d(e1, 2))
        m = self.mid(tF.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(m), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


class Despeckler(nn.Module):
    """Linear intensity in, linear reflectivity estimate out. H and W must be multiples of 4
    for the U-Net (despeckle() pads)."""

    def __init__(self, arch="unet", base=16, mu=-2.3, sd=1.0):
        super().__init__()
        self.net = UNet(base)  # arch is kept in the checkpoint; only "unet" is used
        self.register_buffer("mu", torch.tensor(float(mu)))
        self.register_buffer("sd", torch.tensor(float(sd)))

    def log_out(self, intensity):
        li = torch.log(torch.clamp(intensity, min=1e-6))
        return li + self.net((li - self.mu) / self.sd)

    def forward(self, intensity):
        return torch.exp(self.log_out(intensity))


def gamma_nll(log_mu, target, weight):
    l = log_mu + target * torch.exp(-log_mu)
    return (l * weight).sum() / weight.sum().clamp(min=1)


def change_weight(a, b):
    """1 where the pair looks unchanged at field scale, 0 at (grown) changes."""
    ma = tF.avg_pool2d(a, 7, 1, 3, count_include_pad=False)
    mb = tF.avg_pool2d(b, 7, 1, 3, count_include_pad=False)
    lr = torch.log(ma / mb)
    med = lr.median()
    sig = 1.4826 * (lr - med).abs().median()
    changed = ((lr - med).abs() > CHANGE_K * sig).float()
    changed = tF.max_pool2d(changed, 7, 1, 3)
    return 1.0 - changed


# ----------------------------------------------------------------------------- inference

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Despeckler(ck["arch"], ck["base"], ck["mu"], ck["sd"])
    m.load_state_dict(ck["weights"])
    m.eval()
    return m, ck


def despeckle(model, img):
    """numpy linear (H, W) -> numpy linear (H, W); NaNs filled for the pass and restored."""
    from filters import fill_nan
    x, bad = fill_nan(img)
    H, W = x.shape
    ph, pw = (-H) % 4, (-W) % 4
    xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    with torch.no_grad():
        y = model(torch.from_numpy(xp.astype(np.float32))[None, None])[0, 0, :H, :W].numpy()
    y = y.astype(np.float32)
    y[bad] = np.nan
    return y


# ----------------------------------------------------------------------------- training

class PatchSampler:
    def __init__(self, data_path, patch, seed):
        z = np.load(data_path)
        self.img = z["img"]
        self.pairs = z["pairs"]
        allowed = z["allowed"]
        self.P = patch
        # top-left corners whose whole patch is in the training area (integral image)
        ii = np.pad(allowed.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        P = patch
        full = ii[P:, P:] - ii[:-P, P:] - ii[P:, :-P] + ii[:-P, :-P]
        self.corners = np.argwhere(full == P * P)
        self.rng = np.random.default_rng(seed)
        li = np.log(self.img[:, allowed][:, ::50])
        self.mu, self.sd = float(li.mean()), float(li.std())

    def batch(self, n):
        P = self.P
        cs = self.corners[self.rng.integers(0, len(self.corners), n)]
        ps = self.pairs[self.rng.integers(0, len(self.pairs), n)]
        a = np.empty((n, 1, P, P), np.float32)
        b = np.empty_like(a)
        for k, ((r, c), (i, j)) in enumerate(zip(cs, ps)):
            if self.rng.random() < 0.5:
                i, j = j, i                          # either pass can be the input
            pa, pb = self.img[i, r:r + P, c:c + P], self.img[j, r:r + P, c:c + P]
            if self.rng.random() < 0.5:
                pa, pb = pa[:, ::-1], pb[:, ::-1]    # flips keep the row/column speckle
            if self.rng.random() < 0.5:              # correlation; 90-degree turns would not
                pa, pb = pa[::-1], pb[::-1]
            a[k, 0], b[k, 0] = pa, pb
        return torch.from_numpy(a), torch.from_numpy(b)


def val_loss(model, pairs_t):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for a, b, w in pairs_t:
            tot += gamma_nll(model.log_out(a), b, w).item()
    model.train()
    return tot / len(pairs_t)


def val_pairs():
    """All 21 winter pairs of the validation box, both directions, cropped to /4."""
    box = load_box("val")
    img = box["img"]
    H, W = (s - s % 4 for s in img.shape[1:])
    v = torch.from_numpy(box["valid"][:H, :W].astype(np.float32))[None, None]
    out = []
    for i in range(len(WINTER)):
        for j in range(len(WINTER)):
            if i != j:
                a = torch.from_numpy(img[i, :H, :W].astype(np.float32))[None, None]
                b = torch.from_numpy(img[j, :H, :W].astype(np.float32))[None, None]
                out.append((a, b, v * change_weight(a, b)))
    return out


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    data = ROOT / "data" / "stacks" / "T013-026582-IW2_train.npz"
    samp = PatchSampler(data, args.patch, args.seed)
    model = Despeckler(args.arch, args.base, samp.mu, samp.sd)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"{args.arch} base {args.base}: {nparam:,} parameters; {len(samp.pairs)} pairs, "
          f"{len(samp.corners):,} patch corners; mu {samp.mu:.3f} sd {samp.sd:.3f}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    vp = val_pairs()
    out = ROOT / "models" / f"n2n_{args.tag}.pt"
    out.parent.mkdir(exist_ok=True)
    hist = {"step": [], "train": [], "val": [], "masked_frac": []}
    best, run, frac, t0 = np.inf, [], [], time.time()
    v0 = val_loss(model, vp)
    print(f"step 0: val {v0:.4f} (identity = raw image)", flush=True)
    for step in range(1, args.steps + 1):
        a, b = samp.batch(args.batch)
        w = change_weight(a, b)
        loss = gamma_nll(model.log_out(a), b, w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run.append(loss.item())
        frac.append(1 - w.mean().item())
        if step % args.every == 0 or step == args.steps:
            v = val_loss(model, vp)
            hist["step"].append(step); hist["train"].append(float(np.mean(run)))
            hist["val"].append(v); hist["masked_frac"].append(float(np.mean(frac)))
            tag = ""
            if v < best:
                best = v
                torch.save({"weights": model.state_dict(), "arch": args.arch, "base": args.base,
                            "mu": samp.mu, "sd": samp.sd, "step": step, "val": v, "args": vars(args)}, out)
                tag = "  *saved"
            el = time.time() - t0
            print(f"step {step}: train {np.mean(run):.4f}  val {v:.4f}  masked {100*np.mean(frac):.1f}%  "
                  f"{el/60:.1f} min ({el/step:.2f} s/step){tag}", flush=True)
            run, frac = [], []
    ck = torch.load(out, weights_only=False)
    ck["history"] = hist
    ck["seconds"] = time.time() - t0
    ck["val_identity"] = v0
    torch.save(ck, out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"n2n_{args.tag}_history.json").write_text(json.dumps(
        {**hist, "val_identity": v0, "best_val": best, "best_step": ck["step"],
         "seconds": ck["seconds"], "params": nparam, "args": vars(args)}, indent=2))
    print(f"done: best val {best:.4f} at step {ck['step']} -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="unet", choices=["unet"])
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="unet16")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
