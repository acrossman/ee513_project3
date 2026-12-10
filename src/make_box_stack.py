"""
Build a stack for a new test box from burst GeoTIFFs that are already downloaded.

fetch_s1_rtc.py searches, downloads and crops in one go, and names its outputs by
burst only. A second box in the same burst would overwrite the first box's crops,
so this script crops the existing raw files under a site name instead:

  data/crops/<burst>_<site>/<date>_<pol>.tif, <date>_mask.tif
  data/stacks/<burst>_<pol>_<site>.npz  (+ .json), same keys as fetch_s1_rtc.py

Example (the validation box):
  uv run python src/make_box_stack.py --burst T013-026582-IW2 --site val \
      --bbox -123.228 44.943 -123.147 45.004
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fetch_s1_rtc import crop, parse_ur, snapped_bounds  # noqa: E402


def newest_per_date(raw_dir, pol):
    """{date: stem}, keeping the newest production when a date was reprocessed."""
    best = {}
    for p in sorted(raw_dir.glob(f"*_{pol}.tif")):
        stem = p.name[: -len(f"_{pol}.tif")]
        info = parse_ur(stem)
        if info["date"] not in best or info["prod"] > parse_ur(best[info["date"]])["prod"]:
            best[info["date"]] = stem
    return dict(sorted(best.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--burst", required=True)
    ap.add_argument("--site", required=True, help="short name, e.g. val")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"), required=True)
    ap.add_argument("--pol", default="VV", choices=["VV", "VH"])
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    import rasterio
    data = Path(args.data)
    raw_dir = data / "raw" / args.burst
    stems = newest_per_date(raw_dir, args.pol)
    if not stems:
        sys.exit(f"No {args.pol} files in {raw_dir}; run fetch_s1_rtc.py for this burst first.")
    crop_dir = data / "crops" / f"{args.burst}_{args.site}"
    stack_dir = data / "stacks"
    crop_dir.mkdir(parents=True, exist_ok=True)

    bbox = tuple(args.bbox)
    with rasterio.open(raw_dir / f"{next(iter(stems.values()))}_{args.pol}.tif") as ds:
        crs = ds.crs
    bounds = snapped_bounds(bbox, crs)

    imgs, masks, trs, src_trs, dates = [], [], [], [], []
    for date, stem in stems.items():
        img, tr, c, src_tr = crop(raw_dir / f"{stem}_{args.pol}.tif", bounds, crop_dir / f"{date}_{args.pol}.tif")
        if c != crs:
            print(f"  {date}: CRS {c} differs from {crs}; skipping")
            continue
        mpath = raw_dir / f"{stem}_mask.tif"
        m = crop(mpath, bounds, crop_dir / f"{date}_mask.tif")[0] if mpath.exists() else np.zeros(img.shape, np.uint8)
        imgs.append(img.astype(np.float32)); masks.append(m.astype(np.uint8))
        trs.append(tuple(tr)[:6]); src_trs.append(tuple(src_tr)[:6]); dates.append(date)

    stack = np.stack(imgs)
    name = f"{args.burst}_{args.pol}_{args.site}"
    np.savez_compressed(stack_dir / f"{name}.npz", img=stack, mask=np.stack(masks), dates=np.array(dates),
                        transform=np.array(trs), source_transform=np.array(src_trs), crs=str(crs.to_wkt()),
                        bbox=np.array(bbox), burst=args.burst, pol=args.pol)
    meta = {"burst": args.burst, "pol": args.pol, "site": args.site, "dates": dates, "bbox": bbox,
            "bounds_in_crs": bounds, "crs": crs.to_string(), "shape": list(stack.shape[1:])}
    (stack_dir / f"{name}.json").write_text(json.dumps(meta, indent=2))
    nan = 100 * np.isnan(stack).mean()
    print(f"Wrote {stack_dir / name}.npz with shape {stack.shape}, {nan:.3f}% NaN")


if __name__ == "__main__":
    main()
