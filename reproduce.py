"""
One-command reproduction on the committed sample (no download, no PyTorch, ~30 s on a laptop CPU):

    uv sync
    uv run python reproduce.py

The sample (sample/current) is the test box itself: 7 winter dates of farmland west of Salem.

1. Despeckles the sample folder with the command-line tool (Noise2Noise, ONNX).
2. Scores raw, boxcar, DCT threshold and Noise2Noise: change detection at 1% false alarms, MAE against the
   6-date reference, radiometric bias.                       -> outputs/results.md, results.json
3. Fabrication check: flat field and point targets.         -> outputs/fabrication.png
4. Failure crop: the changes Noise2Noise misses.            -> outputs/failure_missed_changes.png
5. Before/after figure.                                     -> outputs/before_after.png
6. If results/results.json exists (the committed run), checks the new numbers against it.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import fabrication  # noqa: E402
from despeckle_cli import BOXCAR_WIN, DCT_K, OnnxDespeckler, despeckle_array  # noqa: E402
from evaluate import NOTICE, WINTER, add_notice, db, evaluate, fmt, loo_reference, make_box  # noqa: E402
from failure import missed_changes  # noqa: E402
from filters import boxcar, dct_threshold  # noqa: E402

SAMPLE = ROOT / "sample" / "current"
OUT = ROOT / "outputs"


def load_sample():
    import rasterio
    imgs, masks = [], []
    for d in WINTER:
        with rasterio.open(SAMPLE / f"{d}_VV.tif") as ds:
            imgs.append(ds.read(1))
        with rasterio.open(SAMPLE / f"{d}_mask.tif") as ds:
            masks.append(ds.read(1))
    return make_box("current", np.stack(imgs), np.stack(masks), WINTER)


def before_after(box, methods, out, size=112, t=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img, ref = box["img"][t], loo_reference(box["img"])[t]
    H, W = img.shape
    r0, c0 = (H - size) // 2, (W - size) // 2
    sl = (slice(r0, r0 + size), slice(c0, c0 + size))
    lo, hi = np.nanpercentile(db(ref[sl]), [2, 98])
    lo, hi = lo - 2, hi + 2
    panels = [(f"before: one pass ({box['dates'][t]})", img),
              (f"boxcar {BOXCAR_WIN}x{BOXCAR_WIN}", methods["boxcar"](img)),
              (f"DCT threshold {DCT_K} sigma", methods["dct"](img)),
              ("after: Noise2Noise", methods["n2n"](img)),
              ("reference: mean of the other 6 passes", ref)]
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.9))
    for ax, (title, im) in zip(axs, panels):
        ax.imshow(db(im[sl]), cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Farmland west of Salem, OR: {size} x {size} px at 30 m ({size*0.03:.1f} km), "
                 f"{lo:.0f} to {hi:.0f} dB", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    add_notice(fig)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    t_start = time.perf_counter()
    OUT.mkdir(exist_ok=True)

    print("== 1. despeckling the sample folder with the command-line tool")
    subprocess.run([sys.executable, str(ROOT / "src" / "despeckle_cli.py"), str(SAMPLE), str(OUT / "despeckled")],
                   check=True)

    box = load_sample()
    onnx = OnnxDespeckler()
    methods = {"boxcar": lambda x: boxcar(x, BOXCAR_WIN),
               "dct": lambda x: dct_threshold(x, DCT_K),
               "n2n": lambda x: despeckle_array(onnx.run, x)}

    print("\n== 2. scoring raw, boxcar, DCT threshold and Noise2Noise (7 dates, 21 date pairs)")
    results = {}
    for name, m in {"raw": None, **methods}.items():
        results[name] = evaluate(box, m)
        r = results[name]
        print(f"  {name:7s} 2 dB detected {fmt(r['det_2db'], 1, True):20s} 3 dB detected {fmt(r['det_3db'], 1, True):20s}"
              f" MAE {fmt(r['mae_db'], 2)} dB  bias {r['bias_db'][0]:+.2f} dB  threshold {r['threshold_db']:.2f} dB")

    print("\n== 3. fabrication check")
    fab = {name: fabrication.check(box, m) for name, m in methods.items()}
    for name, r in fab.items():
        print(f"  {name:7s} flat field: {fmt(r['flat_field_off_1db'], 1, True)} % of pixels > 1 dB off;  "
              f"+20 dB point: {fmt(r['point_power_kept'], 1, True)} % of power kept in 7x7")
    fabrication.figure(box, methods, OUT / "fabrication.png")

    print("\n== 4. failure crop: missed changes")
    fail = missed_changes(box, {"raw": None, **methods}, OUT / "failure_missed_changes.png")
    for name, r in fail.items():
        print(f"  {name:7s} threshold {r['threshold_db']:.2f} dB, 3 dB patch pixels caught {100*r['det_3db']:.0f}%")

    before_after(box, methods, OUT / "before_after.png")

    all_res = {"results": results, "fabrication": fab, "failure_pair": fail, "boxcar_win": BOXCAR_WIN, "dct_k": DCT_K}
    (OUT / "results.json").write_text(json.dumps(all_res, indent=2, default=float))
    lines = [f"Test box `current` (farmland west of Salem, OR), 7 winter dates, 21 date pairs. {NOTICE}.", "",
             "Each cell: mean [95% bootstrap CI]. Detection: % of injected-change pixels flagged, at a threshold "
             "that flags 1% of unchanged pixels. MAE: against the mean of the other 6 winter dates. "
             "Bias: dB(mean input) - dB(mean output).", "",
             "| method | 1 dB detected (%) | 2 dB detected (%) | 3 dB detected (%) | threshold (dB) | MAE (dB) | bias (dB) |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {fmt(r['det_1db'], 1, True)} | {fmt(r['det_2db'], 1, True)} | "
                     f"{fmt(r['det_3db'], 1, True)} | {r['threshold_db']:.2f} | {fmt(r['mae_db'], 2)} | "
                     f"{fmt(r['bias_db'], 2)} |")
    lines += ["", "Fabrication check (all 7 dates):", "",
              "| method | flat field: pixels > 1 dB off (%) | +20 dB point: power kept in 7x7 (%) |", "|---|---|---|"]
    for name, r in fab.items():
        lines.append(f"| {name} | {fmt(r['flat_field_off_1db'], 1, True)} | {fmt(r['point_power_kept'], 1, True)} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")

    print("\n== 5. check against the committed run (results/results.json)")
    ok = True
    committed = ROOT / "results" / "results.json"
    if committed.exists():
        old = json.loads(committed.read_text())["results"]
        for name in [n for n in results if n in old]:
            for key, tol in (("det_3db", 0.005), ("mae_db", 0.002)):
                a, b = results[name][key][0], old[name][key][0]
                good = abs(a - b) <= tol
                ok &= good
                print(f"  {name:7s} {key:7s} now {a:.4f}  committed {b:.4f}  {'OK' if good else 'MISMATCH'}")
    else:
        print("  no committed results; skipped")
    print(f"\nwrote outputs/ ({time.perf_counter() - t_start:.0f} s)")
    if not ok:
        sys.exit("numbers differ from the committed run")


if __name__ == "__main__":
    main()
