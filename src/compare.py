"""Find water that is in the monsoon scene but not in an earlier baseline scene.

Example: python src/compare.py outputs/phase3/dhubri_2026-07-15 outputs/phase3/dhubri_2026-03-01
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap

from map_water import area_km2


def read(folder):
    with rasterio.open(folder / "water.tif") as src:
        classes, transform, profile = src.read(1), src.transform, src.profile
    summary = json.loads((folder / "summary.json").read_text())
    return classes, transform, profile, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("flood", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()

    now, transform, profile, now_summary = read(args.flood)
    before, before_transform, _, before_summary = read(args.baseline)
    if now.shape != before.shape or not transform.almost_equals(before_transform):
        raise SystemExit("The two scenes are not on the same grid. Use the same district for both.")

    both = (now != 255) & (before != 255)
    new = both & (now == 2) & (before == 0)
    already = both & ((now == 1) | ((now == 2) & (before != 0)))

    classes = np.full(now.shape, 255, dtype="uint8")
    classes[both] = 0
    classes[already] = 1
    classes[new] = 2
    with rasterio.open(args.flood / "change.tif", "w", **profile) as dst:
        dst.write(classes, 1)

    result = {
        "district": now_summary["district"],
        "image_time": now_summary["image_time"],
        "baseline_time": before_summary["image_time"],
        "compared_area_km2": area_km2(both, transform),
        "water_also_in_baseline_or_permanent_km2": area_km2(already, transform),
        "new_water_since_baseline_km2": area_km2(new, transform),
        "note": "New water includes normal seasonal river rise as well as flooding.",
    }
    (args.flood / "change.json").write_text(json.dumps(result, indent=2))

    stride = max(1, max(now.shape) // 1800)
    shown = classes[::stride, ::stride]
    plt.figure(figsize=(9, 10))
    plt.imshow(np.ma.masked_equal(shown, 255), cmap=ListedColormap(["tan", "blue", "red"]),
               vmin=0, vmax=2, interpolation="nearest")
    plt.title("Blue: water already there. Red: new water since baseline")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(args.flood / "change.png", dpi=150)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
