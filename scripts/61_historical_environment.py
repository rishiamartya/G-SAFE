import sys
import json
import time
from pathlib import Path
from datetime import datetime

import ee
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.features import rasterize
from shapely.geometry import box
from scipy.ndimage import uniform_filter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 65)
print("FLOODWATCH GUWAHATI")
print("STEP 61 | HISTORICAL ENVIRONMENTAL DATA")
print("=" * 65)

ee.Initialize(project=GEE_PROJECT)

DEST = RAW / "historical_environment"
DB = PROCESSED / "spatial_database"

DEST.mkdir(parents=True, exist_ok=True)

with rasterio.open(DB / "09_predictor_stack.tif") as src:
    profile = src.profile.copy()
    transform = src.transform
    shape = (src.height, src.width)
    bounds = src.bounds
    crs = src.crs

region = ee.Geometry.Rectangle(
    list(bounds),
    proj=CRS_PROJECTED,
    geodesic=False
)

boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_boundary.gpkg"
).to_crs(crs)

municipal = rasterize(
    [(boundary.geometry.union_all(), 1)],
    out_shape=shape,
    transform=transform,
    dtype="uint8"
).astype(bool)

inventory = []
failures = []
statistics = []

session = requests.Session()

def download(name, image):

    path = DEST / f"{name}.tif"

    if path.exists():
        try:
            with rasterio.open(path) as src:
                assert src.shape == shape
                assert src.transform.almost_equals(transform)
                assert src.crs == crs
                assert src.count == 1

            print(f"[CACHE] {name}")
            return path

        except Exception:
            path.unlink()

    for attempt in range(3):

        temporary = path.with_suffix(".part")

        try:

            url = image.toFloat().getDownloadURL({
                "name": name,
                "crs": CRS_PROJECTED,
                "crs_transform": [
                    transform.a, transform.b, transform.c,
                    transform.d, transform.e, transform.f
                ],
                "dimensions": [
                    shape[1], shape[0]
                ],
                "format": "GEO_TIFF"
            })

            with session.get(
                url,
                stream=True,
                timeout=(30, 180)
            ) as response:

                if not response.ok:
                    raise RuntimeError(
                        response.text[:1000]
                    )

                with temporary.open("wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=65536
                    ):
                        if chunk:
                            file.write(chunk)

            with rasterio.open(temporary) as src:
                assert src.shape == shape
                assert src.crs == crs
                assert src.transform.almost_equals(transform)

            temporary.replace(path)

            return path

        except Exception as error:

            temporary.unlink(missing_ok=True)

            if attempt == 2:
                raise RuntimeError(str(error))

            time.sleep(3 * (attempt + 1))


def register(year, name, path, source):

    with rasterio.open(path) as src:

        array = src.read(
            1, masked=True
        ).astype(float).filled(np.nan)

    valid = municipal & np.isfinite(array)

    if name == "lulc":
        valid &= np.isin(array, np.arange(9))
    elif name == "ndvi":
        valid &= (array >= -1) & (array <= 1)
    elif name == "built_probability":
        valid &= (array >= 0) & (array <= 1)

    coverage = 100 * valid.sum() / municipal.sum()

    if not valid.any():
        raise ValueError("No valid municipal pixels")

    inventory.append({
        "year": year,
        "dataset": name,
        "source": source,
        "path": str(path),
        "coverage_pct": float(coverage),
        "minimum": float(array[valid].min()),
        "maximum": float(array[valid].max()),
        "mean": float(array[valid].mean())
    })

    print(f"[PASS] {name}_{year}: {coverage:.2f}%")

    if name == "lulc":

        labels = [
            "Water", "Trees", "Grass",
            "Flooded vegetation", "Crops",
            "Shrub and scrub", "Built",
            "Bare", "Snow and ice"
        ]

        for code, label in enumerate(labels):

            count = int(
                (valid & (array == code)).sum()
            )

            statistics.append({
                "year": year,
                "class_code": code,
                "class_name": label,
                "cells": count,
                "area_km2": count * 0.01,
                "valid_area_pct":
                    100 * count / valid.sum()
            })


# =====================================================
# 1. ANNUAL ENVIRONMENTAL DATA
# =====================================================

print("\n01 | ANNUAL ENVIRONMENTAL DATA")

def mask_s2(image):

    scl = image.select("SCL")

    valid = scl.eq(4).Or(
        scl.eq(5)
    ).Or(scl.eq(6))

    return image.updateMask(valid)


for year in tqdm(
    range(2017, 2027),
    desc="Historical years",
    unit="year"
):

    print(f"\nYEAR {year}")

    start = f"{year}-01-01"

    end = (
        f"{year+1}-01-01"
        if year < 2026
        else "2026-12-01"
    )

    if year == 2026:

        for name in [
            "lulc", "ndvi", "built_probability"
        ]:

            try:

                register(
                    year,
                    name,
                    DB / f"{name}_2026.tif",
                    "Existing Step 60 dataset"
                )

            except Exception as error:

                failures.append({
                    "year": year,
                    "dataset": name,
                    "error": str(error)
                })

        continue

    dw = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(region)
        .filterDate(start, end)
    )

    dw_count = dw.size().getInfo()

    print(f"Dynamic World scenes: {dw_count}")

    if dw_count > 0:

        datasets = [
            (
                "lulc",
                dw.select("label").mode().rename("lulc")
            ),
            (
                "built_probability",
                dw.select("built").mean()
                .rename("built_probability")
            )
        ]

        for name, image in datasets:

            try:

                path = download(
                    f"{name}_{year}",
                    image.unmask(-9999)
                )

                register(
                    year, name, path,
                    "Dynamic World annual composite at 100 m"
                )

            except Exception as error:

                failures.append({
                    "year": year,
                    "dataset": name,
                    "error": str(error)
                })

                print(f"[FAILED] {name}: {error}")

    else:

        failures.append({
            "year": year,
            "dataset": "Dynamic World",
            "error": "No available scenes"
        })

    # Sentinel-2 surface reflectance availability
    # can be limited in the earliest years.

    s2 = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(region)
        .filterDate(start, end)
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE", 80
            )
        )
        .map(mask_s2)
    )

    print(f"Sentinel-2 SR scenes: {s2.size().getInfo()}")

    try:

        if s2.size().getInfo() == 0:
            raise ValueError(
                "No Sentinel-2 SR scenes available"
            )

        def monthly_ndvi(month):

            beginning = ee.Date.fromYMD(
                year, month, 1
            )

            collection = s2.filterDate(
                beginning,
                beginning.advance(1, "month")
            )

            empty = (
                ee.Image.constant(0)
                .rename("ndvi")
                .selfMask()
            )

            image = ee.Image(
                ee.Algorithms.If(
                    collection.size().gt(0),
                    collection.map(
                        lambda im:
                        im.normalizedDifference(
                            ["B8", "B4"]
                        ).rename("ndvi")
                    ).median(),
                    empty
                )
            )

            return image.setDefaultProjection(
                CRS_PROJECTED, None, 100
            )

        monthly = ee.ImageCollection.fromImages(
            ee.List.sequence(1, 12).map(monthly_ndvi)
        )

        ndvi = monthly.median().rename("ndvi")

        path = download(
            f"ndvi_{year}",
            ndvi.unmask(-9999)
        )

        register(
            year, "ndvi", path,
            "Sentinel-2 SR median of monthly NDVI at 100 m"
        )

    except Exception as error:

        failures.append({
            "year": year,
            "dataset": "ndvi",
            "error": str(error)
        })

        print(f"[FAILED] NDVI: {error}")

    pd.DataFrame(inventory).to_csv(
        REPORTS / "61_environment_inventory.csv",
        index=False
    )

    pd.DataFrame(statistics).to_csv(
        REPORTS / "61_annual_land_cover.csv",
        index=False
    )


# =====================================================
# 2. RAINFALL BAND VERIFICATION
# =====================================================

print("\n02 | RAINFALL BAND VERIFICATION")

rainfall = (
    RAW / "spatial_rainfall"
    / "chirps_climatology_2017_2026.tif"
)

rainfall_script = (
    ROOT / "scripts/03_02_spatial_rainfall.py"
)

rainfall_status = "SOURCE_REVIEW_REQUIRED"

with rasterio.open(rainfall) as src:

    print("Climatology bands:", src.count)

    for band in range(1, src.count + 1):

        array = src.read(
            band, masked=True
        ).compressed()

        print(
            f"Band {band}: "
            f"min={array.min():.3f}, "
            f"max={array.max():.3f}, "
            f"mean={array.mean():.3f}"
        )

if rainfall_script.exists():

    lines = rainfall_script.read_text().splitlines()

    relevant = set()

    for i, line in enumerate(lines):

        if (
            "climatology" in line.lower()
            or "addbands" in line.lower()
        ):

            relevant.update(
                range(
                    max(0, i-5),
                    min(len(lines), i+12)
                )
            )

    text = "\n".join(
        f"{i+1}: {lines[i]}"
        for i in sorted(relevant)
    )

    (
        REPORTS /
        "61_rainfall_band_source.txt"
    ).write_text(text)

    print("\nOriginal rainfall source definition:")
    print(text[:10000])

# No automatic adoption of an unverified band.


# =====================================================
# 3. ACTUAL DRAINAGE LENGTH DENSITY
# =====================================================

print("\n03 | DRAINAGE LENGTH DENSITY")

drainage = gpd.read_file(
    RAW / "infrastructure/drainage.gpkg"
).to_crs(crs)

length_grid = np.zeros(
    shape, dtype=np.float32
)

# Calculate exact line length within each grid cell.

for geom in tqdm(
    drainage.geometry,
    desc="Drainage segments"
):

    if geom is None or geom.is_empty:
        continue

    gxmin, gymin, gxmax, gymax = geom.bounds

    c0 = max(
        0, int(np.floor(
            (gxmin - bounds.left) / 100
        ))
    )

    c1 = min(
        shape[1]-1, int(np.floor(
            (gxmax - bounds.left) / 100
        ))
    )

    r0 = max(
        0, int(np.floor(
            (bounds.top - gymax) / 100
        ))
    )

    r1 = min(
        shape[0]-1, int(np.floor(
            (bounds.top - gymin) / 100
        ))
    )

    for r in range(r0, r1+1):

        for c in range(c0, c1+1):

            x = bounds.left + c * 100
            y = bounds.top - r * 100

            cell = box(
                x, y-100, x+100, y
            )

            length_grid[r, c] += (
                geom.intersection(cell).length
            )

# Moving 1.1 km x 1.1 km window.
# Units: kilometres of drainage per square kilometre.

density = (
    uniform_filter(
        length_grid,
        size=11,
        mode="constant"
    ) * 121 / 1000 / 1.21
)

profile.update(
    count=1,
    dtype="float32",
    nodata=-9999.0,
    compress="deflate"
)

with rasterio.open(
    DB / "drainage_length_density_km_km2.tif",
    "w", **profile
) as dst:

    dst.write(
        density.astype(np.float32), 1
    )

    dst.set_band_description(
        1, "drainage_length_density_km_km2"
    )

print(
    f"Original drainage length: "
    f"{drainage.length.sum()/1000:.3f} km"
)

print(
    f"Raster allocated length: "
    f"{length_grid.sum()/1000:.3f} km"
)

print(
    f"Maximum density: "
    f"{density[municipal].max():.3f} km/km2"
)

# =====================================================
# 4. FINAL REPORT
# =====================================================

print("\n04 | FINAL REPORT")

pd.DataFrame(inventory).to_csv(
    REPORTS / "61_environment_inventory.csv",
    index=False
)

pd.DataFrame(statistics).to_csv(
    REPORTS / "61_annual_land_cover.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["year", "dataset", "error"]
).to_csv(
    REPORTS / "61_failed_datasets.csv",
    index=False
)

metadata = {
    "step": 61,
    "timestamp": datetime.now().astimezone().isoformat(),
    "years": list(range(2017, 2027)),
    "expected_environment_layers": 30,
    "available_environment_layers": len(inventory),
    "failures": failures,
    "resolution_m": 100,
    "rainfall_band_status": rainfall_status,
    "drainage_density_window_m": 1100,
    "drainage_density_units": "km/km2",
    "drainage_source": "Current OSM network",
    "outstanding": [
        "Lithology",
        "Geomorphology",
        "Official drainage network"
    ],
    "status": (
        "PARTIAL" if failures
        else "ENVIRONMENT_ARCHIVE_COMPLETE"
    )
}

(
    REPORTS / "61_environment_metadata.json"
).write_text(
    json.dumps(metadata, indent=2)
)

print("=" * 65)
print("STEP 61 | HISTORICAL ENVIRONMENT")
print(f"Available layers : {len(inventory)}/30")
print(f"Failed datasets  : {len(failures)}")
print(f"Rainfall status  : {rainfall_status}")
print(f"Status           : {metadata['status']}")
print(f"Outputs          : {DEST}")
print("=" * 65)

for failure in failures:
    print(f"[REVIEW] {failure}")

