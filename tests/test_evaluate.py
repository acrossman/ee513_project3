"""
Known-answer test for the core function, evaluate.evaluate(), which produces every number in
the report.

On a static scene with pure Gamma speckle (L looks, independent between dates), the ratio of
two dates follows an F(2L, 2L) distribution. So the threshold that flags 1% of unchanged pixels
is known in closed form: |dB difference| > 10 log10 of the F(2L, 2L) 99.5% point.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate as E  # noqa: E402
from filters import dct_threshold  # noqa: E402


def test_operating_point_on_pure_speckle():
    L, R = 8.0, 0.05
    img = R * np.random.default_rng(2).gamma(L, 1 / L, (7, 100, 100))
    box = {"img": img, "valid": np.ones((100, 100), bool)}

    raw = E.evaluate(box, None)
    expected = 10 * np.log10(stats.f(2 * L, 2 * L).ppf(1 - E.FAR / 2))
    assert abs(raw["threshold_db"] - expected) < 0.05                  # threshold matches theory
    assert raw["det_1db"][0] < raw["det_2db"][0] < raw["det_3db"][0]   # bigger changes, more detected
    assert abs(raw["bias_db"][0]) < 1e-9                               # doing nothing has no bias

    dct = E.evaluate(box, lambda x: dct_threshold(x, 2.7, L=L))
    assert dct["threshold_db"] < raw["threshold_db"]                   # despeckling tightens the threshold
    assert dct["det_2db"][0] > raw["det_2db"][0]                       # so it catches more changes
