"""
Tune the DCT-threshold baseline: pick the threshold k (in units of sigma) on the VALIDATION box only.

Each threshold is scored with the operating-point metric (fraction of injected 2 dB changes
detected at 1% false alarms); the best one is frozen and used on the test box.
Needs the full download (data/stacks). Writes results/dct_tuning.csv.

Usage:  uv run python src/tune_dct.py
"""
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ROOT, evaluate, fmt, load_box  # noqa: E402
from filters import dct_threshold  # noqa: E402

THRESHOLDS = (1.0, 1.5, 2.0, 2.7, 3.5)


def main():
    box = load_box("val")
    rows = ["k_sigma,det_2db,det_3db,mae_db,bias_db"]
    best = None
    for k in THRESHOLDS:
        r = evaluate(box, partial(dct_threshold, k=k))
        rows.append(f"{k},{r['det_2db'][0]:.4f},{r['det_3db'][0]:.4f},{r['mae_db'][0]:.4f},{r['bias_db'][0]:.4f}")
        print(f"DCT threshold {k} sigma: 2 dB detected {fmt(r['det_2db'], 1, True)} %, MAE {fmt(r['mae_db'], 3)} dB")
        if best is None or r["det_2db"][0] > best[1]:
            best = (k, r["det_2db"][0])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "dct_tuning.csv").write_text("\n".join(rows) + "\n")
    print(f"best threshold: {best[0]} sigma (set DCT_K in src/despeckle_cli.py)")

if __name__ == "__main__":
    main()
