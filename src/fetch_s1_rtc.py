#!/usr/bin/env python3
"""
Download a short Sentinel-1 backscatter time series (OPERA RTC-S1, 30 m,
NASA Earthdata / ASF) over a small box and crop every date to the same grid.

Adapted from intro_to_grad/streamlined.py (same earthaccess login, same
"search -> download -> crop to an AOI" shape), but for radar:

  * Product: OPERA_L2_RTC-S1_V1. Radiometric-terrain-corrected gamma0
    backscatter in LINEAR power, float32, one GeoTIFF per polarization
    plus a mask layer. No speckle filter applied (POST_PROCESSING_FILTER =
    FALSE in the granule metadata), which is what a despeckling study needs.
  * Each granule is one Sentinel-1 *burst* with a fixed ID
    (e.g. T013-026581-IW2 = track 13). Repeat passes of the same burst are
    supposed to land on the same 30 m UTM grid (measured misregistration <= 0.05 px).
  * We pick ONE burst whose footprint fully contains the box, so every date
    in the stack has the same viewing geometry (same track, same incidence
    angle). Mixing tracks would mix geometries, which is a scene change,
    not noise.

Output (all under --out, default data/):
  raw/<burst>/...              the downloaded GeoTIFFs (whole bursts)
  crops/<burst>/<date>_<pol>.tif, <date>_mask.tif
  stacks/<burst>_<pol>.npz     arrays: img (T,H,W) float32 linear power,
                               mask (T,H,W) uint8, dates, transform, crs, bbox

Needs an Earthdata login for downloading (searching works without one).
One-time setup, in your own terminal:
  uv run python -c "import earthaccess; earthaccess.login(strategy='interactive', persist=True)"

Example (the test box west of Salem, all of 2025):
  uv run python src/fetch_s1_rtc.py --bbox -123.14 44.96 -123.06 45.02 --start 2025-01-01 \
      --end 2025-12-31 --burst T013-026582-IW2 --max-dates 40 --tag 2025
  uv run python src/fetch_s1_rtc.py ... --dry-run    # search and choose only
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SHORT_NAME = "OPERA_L2_RTC-S1_V1"
PIXEL = 30.0  # metres; OPERA RTC-S1 posting


def parse_ur(ur):
    """OPERA_L2_RTC-S1_<burst>_<acq>Z_<prod>Z_<sat>_30_v1.0 -> dict."""
    p = ur.split("_")
    return {"burst": p[3], "acq": p[4], "date": p[4][:8], "prod": p[5], "sat": p[6]}


def footprint(granule):
    pts = granule["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]["Boundary"]["Points"]
    return [(p["Longitude"], p["Latitude"]) for p in pts]


def point_in_polygon(x, y, poly):
    """Ray casting; poly is a list of (x, y). Fine for burst-sized polygons away from the antimeridian."""
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def contains_bbox(poly, bbox):
    w, s, e, n = bbox
    return all(point_in_polygon(x, y, poly) for x, y in [(w, s), (w, n), (e, s), (e, n)])


def choose(granules, bbox, burst=None):
    """Group by burst, keep the newest production per date, return (burst, [granules by date])."""
    by_burst = defaultdict(dict)
    covering = set()
    for g in granules:
        info = parse_ur(g["umm"]["GranuleUR"])
        if contains_bbox(footprint(g), bbox):
            covering.add(info["burst"])
        prev = by_burst[info["burst"]].get(info["date"])
        if prev is None or info["prod"] > parse_ur(prev["umm"]["GranuleUR"])["prod"]:
            by_burst[info["burst"]][info["date"]] = g
    print("Bursts touching the box (dates, fully contains box?):")
    for b in sorted(by_burst):
        print(f"  {b}: {len(by_burst[b])} dates, {'yes' if b in covering else 'no'}")
    if burst is None:
        if not covering:
            sys.exit("No single burst fully contains the box. Make the box smaller or move it.")
        burst = max(covering, key=lambda b: len(by_burst[b]))
    elif burst not in by_burst:
        sys.exit(f"Burst {burst} not found for this box and date range.")
    elif burst not in covering:
        print(f"Warning: {burst} doesn't fully contain the box; crops will have NaN edges.")
    dated = [by_burst[burst][d] for d in sorted(by_burst[burst])]
    return burst, dated


def snapped_bounds(bbox, crs):
    """Box -> dataset CRS, expanded outward to whole 30 m pixels so every date crops identically."""
    from rasterio.warp import transform_bounds
    l, b, r, t = transform_bounds("EPSG:4326", crs, *bbox, densify_pts=21)
    return (math.floor(l / PIXEL) * PIXEL, math.floor(b / PIXEL) * PIXEL,
            math.ceil(r / PIXEL) * PIXEL, math.ceil(t / PIXEL) * PIXEL)


def crop(path, bounds, out_path):
    """Crop one GeoTIFF to `bounds` (dataset CRS). Areas outside the file come back as nodata."""
    import rasterio
    from rasterio.windows import from_bounds, transform as win_transform
    with rasterio.open(path) as ds:
        win = from_bounds(*bounds, transform=ds.transform)
        win = rasterio.windows.Window(round(win.col_off), round(win.row_off), round(win.width), round(win.height))
        fill = np.nan if np.issubdtype(np.dtype(ds.dtypes[0]), np.floating) else (ds.nodata if ds.nodata is not None else 255)
        arr = ds.read(1, window=win, boundless=True, fill_value=fill)
        profile = ds.profile.copy()
        profile.update(width=win.width, height=win.height, transform=win_transform(win, ds.transform),
                       driver="GTiff", compress="deflate", tiled=False)
        for k in ("blockxsize", "blockysize", "interleave"):
            profile.pop(k, None)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(arr, 1)
        return arr, profile["transform"], ds.crs, ds.transform


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"), required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--burst", help="burst ID like T013-026581-IW2 (default: the covering burst with most dates)")
    ap.add_argument("--max-dates", type=int, default=5)
    ap.add_argument("--pol", default="VV", choices=["VV", "VH"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--tag", default="", help="suffix for the stack name, e.g. 2025 -> <burst>_VV_2025.npz")
    ap.add_argument("--dry-run", action="store_true", help="search and choose, don't download")
    args = ap.parse_args()

    import earthaccess
    bbox = tuple(args.bbox)
    granules = earthaccess.search_data(short_name=SHORT_NAME, bounding_box=bbox,
                                       temporal=(args.start, args.end), count=2000)
    print(f"{len(granules)} granules found")
    burst, dated = choose(granules, bbox, args.burst)
    dated = dated[:args.max_dates]
    dates = [parse_ur(g["umm"]["GranuleUR"])["date"] for g in dated]
    print(f"Using burst {burst}: {len(dated)} dates: {', '.join(dates)}")
    if args.dry_run:
        return

    out = Path(args.out)
    raw_dir = out / "raw" / burst
    crop_dir = out / "crops" / burst
    stack_dir = out / "stacks"
    for d in (raw_dir, crop_dir, stack_dir):
        d.mkdir(parents=True, exist_ok=True)

    earthaccess.login(strategy="netrc")
    urls = [u for g in dated for u in g.data_links()
            if u.endswith(f"_{args.pol}.tif") or u.endswith("_mask.tif")]
    paths = [Path(p) for p in earthaccess.download(sorted(set(urls)), local_path=str(raw_dir))]
    if not paths:
        sys.exit("Nothing downloaded. Check the Earthdata login and that the ASF data-access "
                 "application is approved in your Earthdata profile.")

    imgs, masks, transforms, src_transforms = [], [], [], []
    crs = bounds = None
    for g, date in zip(dated, dates):
        stem = g["umm"]["GranuleUR"]
        img_path = raw_dir / f"{stem}_{args.pol}.tif"
        mask_path = raw_dir / f"{stem}_mask.tif"
        if not img_path.exists():
            print(f"  missing {img_path.name}, skipping {date}")
            continue
        if bounds is None:
            import rasterio
            with rasterio.open(img_path) as ds:
                crs = ds.crs
            bounds = snapped_bounds(bbox, crs)
        img, tr, c, src_tr = crop(img_path, bounds, crop_dir / f"{date}_{args.pol}.tif")
        if c != crs:
            print(f"  {date}: CRS {c} differs from {crs}; skipping")
            continue
        m = crop(mask_path, bounds, crop_dir / f"{date}_mask.tif")[0] if mask_path.exists() else np.zeros(img.shape, np.uint8)
        imgs.append(img.astype(np.float32))
        masks.append(m.astype(np.uint8))
        transforms.append(tuple(tr)[:6])
        src_transforms.append(tuple(src_tr)[:6])
        print(f"  {date}: crop {img.shape}, source grid origin ({src_tr.c:.1f}, {src_tr.f:.1f})")

    name = f"{burst}_{args.pol}" + (f"_{args.tag}" if args.tag else "")
    stack_path = stack_dir / f"{name}.npz"
    np.savez_compressed(stack_path, img=np.stack(imgs), mask=np.stack(masks),
                        dates=np.array(dates[:len(imgs)]), transform=np.array(transforms),
                        source_transform=np.array(src_transforms), crs=str(crs.to_wkt()),
                        bbox=np.array(bbox), burst=burst, pol=args.pol)
    meta = {"burst": burst, "pol": args.pol, "dates": dates[:len(imgs)], "bbox": bbox,
            "bounds_in_crs": bounds, "crs": crs.to_string(), "shape": list(imgs[0].shape)}
    (stack_dir / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {stack_path} with shape {np.stack(imgs).shape}")


if __name__ == "__main__":
    main()
