# Sample data

**Contains modified Copernicus Sentinel data 2025.** OPERA L2 RTC-S1 v1 (NASA/JPL), from the
ASF DAAC, <https://doi.org/10.5067/SNWG/OPERA_L2_RTC-S1_V1>. Redistribution is allowed under the
Sentinel-1 licence (`docs/ASF_TERMS_OF_SERVICE.md`). Cropping counts as modification.

These are the seven dates of the stable winter run (2025-10-20 to 2025-12-31, every 12 days), cropped
from the full burst with `src/fetch_s1_rtc.py`. They are the test images used by the evaluation, so
`reproduce.py` scores the methods on exactly these files.

| folder | burst (track 13, VV) | box (lon/lat W, S, E, N) | size | scene |
|---|---|---|---|---|
| `current/` | T013-026582-IW2 | -123.14, 44.96, -123.06, 45.02 | 223 x 212 px | farmland west of Salem, OR (pasture, grass seed) |

* `<date>_VV.tif`: gamma0 RTC backscatter, **linear** power, float32, EPSG:32610, 30 m pixels.
* `<date>_mask.tif`: OPERA layover/shadow mask (0 = valid).

This box does not overlap the Noise2Noise training area: it is held out of burst 026582 with a 32 px
buffer.
