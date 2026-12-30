"""Count buildings on or near new water, using Google Open Buildings.

Example:
  python src/buildings.py outputs/phase3/dhubri_2026-07-15 --project my-id
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt

DATASET = "GOOGLE/Research/open-buildings/v3/polygons"
TILE = 512


def count_grid(buildings, transform, shape, cache):
    """Number of building centre points in each pixel of the flood map grid.

    Each finished tile is saved in the cache folder, so a stopped run can resume.
    """
    height, width = shape
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(origin):
        col, row = origin
        w, h = min(TILE, width - col), min(TILE, height - row)
        window = Window(col, row, w, h)
        saved = cache / f"{col}_{row}_{w}_{h}.npy"
        if saved.exists():
            return window, np.load(saved)
        west, north = transform * (col, row)
        east, south = transform * (col + w, row + h)
        # Search only this tile, not every building in the district.
        local = buildings.filterBounds(ee.Geometry.Rectangle([west, south, east, north], None, False))
        points = local.map(lambda f: ee.Feature(ee.Geometry(f.get("longitude_latitude")), {"one": 1}))
        image = points.reduceToImage(["one"], ee.Reducer.count()).unmask(0).toInt32().rename("count")
        data = ee.data.computePixels({
            "expression": image,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": w, "height": h},
                "affineTransform": {"scaleX": transform.a, "shearX": 0, "translateX": west,
                                    "shearY": 0, "scaleY": transform.e, "translateY": north},
                "crsCode": "EPSG:4326",
            },
        })["count"]
        partial = saved.with_suffix(".part")
        with open(partial, "wb") as handle:
            np.save(handle, data)
        partial.replace(saved)
        return window, data

    counts = np.zeros(shape, dtype="int32")
    origins = [(c, r) for r in range(0, height, TILE) for c in range(0, width, TILE)]
    print(f"{len(origins)} tiles to process", flush=True)
    started = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fetch, origin) for origin in origins]
        for done, job in enumerate(as_completed(jobs), 1):
            window, data = job.result()
            counts[window.toslices()] = data
            print(f"{done}/{len(origins)} tiles, {time.time() - started:.0f}s elapsed", flush=True)
    return counts


def near(mask, transform, distance_m):
    """Pixels within distance_m of a True pixel."""
    latitude = transform.f + transform.e * mask.shape[0] / 2
    dy = abs(transform.e) * 111320
    dx = abs(transform.a) * 111320 * np.cos(np.radians(latitude))
    return distance_transform_edt(~mask, sampling=(dy, dx)) <= distance_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="July scene folder that contains change.tif")
    parser.add_argument("--project", required=True)
    parser.add_argument("--building-distance", type=float, default=30, help="metres")
    parser.add_argument("--min-confidence", type=float, default=0.7)
    args = parser.parse_args()
    if args.building_distance <= 0:
        parser.error("--building-distance must be greater than 0")

    ee.Initialize(project=args.project)
    scene = json.loads((args.folder / "scene.json").read_text())
    change = json.loads((args.folder / "change.json").read_text())
    with rasterio.open(args.folder / "change.tif") as src:
        classes, transform, profile = src.read(1), src.transform, src.profile

    area = ee.Geometry(scene["geometry"])
    buildings = (ee.FeatureCollection(DATASET).filterBounds(area)
                 .filter(ee.Filter.gte("confidence", args.min_confidence)))
    expected = buildings.size().getInfo()
    print(f"Buildings reported by Earth Engine: {expected}")
    if not expected:
        raise SystemExit("No buildings found. Check the dataset and district.")

    cache = args.folder / f"building_tiles_{args.min_confidence}"
    counts = count_grid(buildings, transform, classes.shape, cache)
    inside = geometry_mask([scene["geometry"]], classes.shape, transform, invert=True)
    gridded = int(counts[inside].sum())
    difference = 100 * abs(gridded - expected) / expected
    if difference > 5:
        raise SystemExit(f"Count check failed: {gridded} on the grid, {expected} expected.")

    usable = classes != 255
    new = classes == 2
    close = near(new, transform, args.building_distance) & usable
    total = int(counts[usable].sum())
    on_water = int(counts[new].sum())
    nearby = int(counts[close].sum())

    result = {
        "district": change["district"],
        "image_time": change["image_time"],
        "baseline_time": change["baseline_time"],
        "buildings_in_mapped_area": total,
        "buildings_on_new_water": on_water,
        "building_distance_m": args.building_distance,
        "buildings_on_or_near_new_water": nearby,
        "percent_on_or_near": round(100 * nearby / total, 1) if total else None,
        "min_confidence": args.min_confidence,
        "count_check_difference_percent": round(difference, 2),
        "source": "Google Open Buildings v3 (CC BY 4.0), dataset dated May 2023",
        "limitations": [
            "Buildings are detected by a model and some are missed or wrong.",
            "The dataset is older than the flood.",
            "A building near water is not necessarily flooded.",
            "Radar often misses water between buildings.",
        ],
    }
    (args.folder / "buildings.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    profile.update(dtype="int32", nodata=0)
    with rasterio.open(args.folder / "buildings_affected.tif", "w", **profile) as dst:
        dst.write(np.where(close, counts, 0).astype("int32"), 1)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
