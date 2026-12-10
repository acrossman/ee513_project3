"""
Tune the baseline: pick the boxcar window on the VALIDATION box only.

Each window size is scored with the operating-point metric (fraction of injected 2 dB changes
detected at 1% false alarms); the best one is frozen and used on the test box.
Needs the full download (data/stacks). Writes results/boxcar_tuning.csv.

Usage:  uv run python src/tune_boxcar.py
"""
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import ROOT, evaluate, fmt, load_box  # noqa: E402
from filters import boxcar  # noqa: E402

WINDOWS = (3, 5, 7, 9, 11)


def main():
    box = load_box("val")
    rows = ["win,det_2db,det_3db,mae_db"]
    best = None
    for w in WINDOWS:
        r = evaluate(box, partial(boxcar, win=w))
        rows.append(f"{w},{r['det_2db'][0]:.4f},{r['det_3db'][0]:.4f},{r['mae_db'][0]:.4f}")
        print(f"boxcar {w}x{w}: 2 dB detected {fmt(r['det_2db'], 1, True)} %, MAE {fmt(r['mae_db'], 3)} dB")
        if best is None or r["det_2db"][0] > best[1]:
            best = (w, r["det_2db"][0])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "boxcar_tuning.csv").write_text("\n".join(rows) + "\n")
    print(f"best window: {best[0]}x{best[0]} (set BOXCAR_WIN in src/despeckle_cli.py)")


if __name__ == "__main__":
    main()
