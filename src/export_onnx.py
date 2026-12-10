"""
Export the trained Noise2Noise despeckler to ONNX and check it against PyTorch.

The ONNX graph takes LINEAR gamma0 (1, 1, H, W), H and W multiples of 4, and returns the linear
reflectivity estimate: the log, normalisation and exp are inside the graph. The check runs both
on a real 512 x 512 tile from the training burst and reports the largest difference in dB.

Writes models/n2n_<tag>.onnx.
Usage:  uv run --group learning python src/export_onnx.py --tag unet16
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="unet16")
    args = ap.parse_args()

    import onnx
    import onnxruntime as ort
    import torch
    import n2n

    model, _ = n2n.load_model(ROOT / "models" / f"n2n_{args.tag}.pt")
    path = ROOT / "models" / f"n2n_{args.tag}.onnx"
    example = torch.rand(1, 1, 64, 64) * 0.2 + 0.01
    h, w = torch.export.Dim("h4", min=1), torch.export.Dim("w4", min=1)
    prog = torch.onnx.export(model, (example,), dynamo=True, input_names=["gamma0"],
                             output_names=["despeckled"],
                             dynamic_shapes={"intensity": {2: 4 * h, 3: 4 * w}})
    prog.save(str(path))
    onnx.checker.check_model(str(path))

    # a real, fully valid 512 x 512 tile of the training burst
    z = np.load(ROOT / "data" / "stacks" / "T013-026582-IW2_train.npz")
    img, S = z["img"][0], 512
    ok = np.isfinite(img) & (img > 0)
    ii = np.pad(ok.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    full = ii[S:, S:] - ii[:-S, S:] - ii[S:, :-S] + ii[:-S, :-S]
    r, c = np.argwhere(full == S * S)[0]
    x = np.ascontiguousarray(img[r:r + S, c:c + S])[None, None].astype(np.float32)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    with torch.no_grad():
        yt = model(torch.from_numpy(x)).numpy()
    diff_db = float(np.max(np.abs(10 * np.log10(y / yt))))
    print(f"{path.name}: {path.stat().st_size/1e3:.0f} kB; max |ONNX - PyTorch| on a {S}x{S} tile = {diff_db:.1e} dB")


if __name__ == "__main__":
    main()
