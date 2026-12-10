"""
Despeckle a folder of Sentinel-1 RTC GeoTIFFs. Runs on onnxruntime: no PyTorch needed.

Input:  single-band GeoTIFFs of LINEAR gamma0 (e.g. OPERA L2 RTC-S1 *_VV.tif, or crops of
        them). Files ending in _mask.tif are skipped. NaN / non-positive pixels are
        filled for the pass and set back to NaN in the output.
Output: <out>/<name>_despeckled.tif, float32 linear gamma0, same CRS, transform and size.

Large images are processed in overlapping tiles (default 512 px, 32 px overlap; the U-Net
sees ~44 px, so the kept centre of each tile is unaffected by tile edges).

Examples:
  uv run python src/despeckle_cli.py sample/current outputs/current
  uv run python src/despeckle_cli.py data/raw/T013-026582-IW2 outputs/full --tile 1024
  uv run python src/despeckle_cli.py sample/current outputs/dct --method dct         # the classical baseline
  uv run python src/despeckle_cli.py sample/current outputs/boxcar --method boxcar   # plain averaging
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from filters import fill_nan  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "n2n_unet16.onnx"


class OnnxDespeckler:
    def __init__(self, path=DEFAULT_MODEL, threads=0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def run(self, x):
        """x: float32 (H, W), H and W multiples of 4, all finite and > 0."""
        return self.sess.run(None, {self.name: x[None, None].astype(np.float32)})[0][0, 0]


def tiled(fn, x, tile=512, overlap=32):
    """Apply fn to overlapping tiles of x and stitch the tile centres back together."""
    H, W = x.shape
    if H <= tile and W <= tile:
        ph, pw = (-H) % 4, (-W) % 4
        return fn(np.pad(x, ((0, ph), (0, pw)), mode="reflect"))[:H, :W]
    out = np.empty_like(x, dtype=np.float32)
    step = tile - 2 * overlap
    for r in range(0, H, step):
        for c in range(0, W, step):
            r0, c0 = max(r - overlap, 0), max(c - overlap, 0)
            r1, c1 = min(r + step + overlap, H), min(c + step + overlap, W)
            blk = x[r0:r1, c0:c1]
            ph, pw = (-blk.shape[0]) % 4, (-blk.shape[1]) % 4
            y = fn(np.pad(blk, ((0, ph), (0, pw)), mode="reflect"))[:blk.shape[0], :blk.shape[1]]
            rr1, cc1 = min(r + step, H), min(c + step, W)
            out[r:rr1, c:cc1] = y[r - r0:rr1 - r0, c - c0:cc1 - c0]
    return out


BOXCAR_WIN = 5  # tuned on the validation box (results/boxcar_tuning.csv)
DCT_K = 2.7  # tuned on the validation box (results/dct_tuning.csv)


def make_fn(method, model=DEFAULT_MODEL, threads=0):
    if method == "n2n":
        return OnnxDespeckler(model, threads).run
    import filters
    if method == "dct":
        return lambda x: filters.dct_threshold(x, DCT_K)
    return lambda x: filters.boxcar(x, BOXCAR_WIN)


def despeckle_array(fn, img, tile=512, overlap=32):
    x, bad = fill_nan(img)
    y = tiled(fn, x.astype(np.float32), tile, overlap).astype(np.float32)
    y[bad] = np.nan
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="a GeoTIFF or a folder of them")
    ap.add_argument("output", help="output folder")
    ap.add_argument("--method", default="n2n", choices=["n2n", "dct", "boxcar"])
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="ONNX file (method n2n)")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0, help="onnxruntime threads (0 = its default)")
    args = ap.parse_args()

    import rasterio
    src = Path(args.input)
    files = [src] if src.is_file() else sorted(p for p in src.glob("*.tif") if not p.name.endswith("_mask.tif"))
    if not files:
        sys.exit(f"no GeoTIFFs in {src}")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    fn = make_fn(args.method, args.model, args.threads)
    total_px, total_s = 0, 0.0
    for p in files:
        with rasterio.open(p) as ds:
            img = ds.read(1).astype(np.float32)
            profile = ds.profile.copy()
        t0 = time.perf_counter()
        y = despeckle_array(fn, img, args.tile, args.overlap)
        dt = time.perf_counter() - t0
        profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate", driver="GTiff")
        for k in ("blockxsize", "blockysize", "tiled", "interleave"):
            profile.pop(k, None)
        dst = out / f"{p.stem}_despeckled.tif"
        with rasterio.open(dst, "w", **profile) as ds:
            ds.write(y, 1)
            ds.update_tags(despeckled_by=f"s1_despeckle {args.method}",
                           notice="Contains modified Copernicus Sentinel data")
        total_px += img.size
        total_s += dt
        print(f"{p.name}: {img.shape[0]}x{img.shape[1]} in {dt*1000:.0f} ms -> {dst}")
    print(f"{len(files)} file(s), {total_px/1e6:.2f} Mpx in {total_s:.2f} s "
          f"({total_px/1e6/max(total_s, 1e-9):.2f} Mpx/s, {args.method})")


if __name__ == "__main__":
    main()
