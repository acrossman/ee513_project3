Test box `current` (farmland west of Salem, OR), 7 winter dates, 21 date pairs. Contains modified Copernicus Sentinel data 2025 (OPERA L2 RTC-S1, NASA/JPL, via ASF DAAC).

Each cell: mean [95% bootstrap CI]. Detection: % of injected-change pixels flagged, at a threshold that flags 1% of unchanged pixels. MAE: against the mean of the other 6 winter dates. Bias: dB(mean input) - dB(mean output).

| method | 1 dB detected (%) | 2 dB detected (%) | 3 dB detected (%) | threshold (dB) | MAE (dB) | bias (dB) |
|---|---|---|---|---|---|---|
| raw | 1.4 [1.1, 1.7] | 3.3 [2.8, 3.7] | 7.7 [6.9, 8.4] | 6.19 | 1.47 [1.35, 1.62] | 0.00 [0.00, 0.00] |
| boxcar | 2.8 [1.2, 4.8] | 14.4 [11.2, 17.8] | 41.6 [39.0, 44.3] | 2.59 | 1.43 [1.32, 1.53] | 0.00 [0.00, 0.00] |
| dct | 2.1 [1.3, 3.0] | 10.5 [8.1, 13.0] | 32.6 [29.9, 35.4] | 3.24 | 1.16 [1.07, 1.26] | 0.33 [0.32, 0.33] |
| n2n | 1.7 [1.3, 2.1] | 6.0 [4.9, 7.1] | 18.5 [16.7, 20.4] | 3.56 | 1.13 [1.05, 1.21] | -0.03 [-0.06, 0.00] |

Fabrication check (all 7 dates):

| method | flat field: pixels > 1 dB off (%) | +20 dB point: power kept in 7x7 (%) |
|---|---|---|
| boxcar | 2.9 [1.8, 4.0] | 100.0 [100.0, 100.0] |
| dct | 1.7 [0.9, 2.6] | 14.0 [13.7, 14.3] |
| n2n | 8.3 [6.8, 10.0] | 70.7 [70.6, 70.7] |
