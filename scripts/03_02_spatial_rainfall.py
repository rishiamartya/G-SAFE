import sys
import time
import json
from pathlib import Path

import ee
import requests
import pandas as pd
import geopandas as gpd
import rasterio
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 60)
print("FLOODWATCH GUWAHATI")
print("STEP 03_02 | SPATIAL RAINFALL EXTRACTION")
print("=" * 60)

ee.Initialize(project=GEE_PROJECT)

folder = RAW / "spatial_rainfall"
folder.mkdir(parents=True, exist_ok=True)

boundary = gpd.read_file(
    PROCESSED / "guwahati_extended_aoi.geojson"
).to_crs(4326)

geometry = boundary.geometry.union_all()

aoi = ee.Geometry(geometry.__geo_interface__)

chirps = (
    ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
    .filterBounds(aoi)
    .select("precipitation")
)

gpm = (
    ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
    .filterBounds(aoi)
    .select("precipitation")
)

session = requests.Session()
records = []
failed = []

def download(image, path, scale, bands):

    def valid_file():
        try:
            with rasterio.open(path) as src:
                data = src.read(masked=True)

                return (
                    src.count == bands
                    and src.crs is not None
                    and src.width > 0
                    and src.height > 0
                    and all(
                        np.isfinite(b.compressed()).any()
                        for b in data
                    )
                )
        except Exception:
            return False

    if path.exists() and valid_file():
        print(f"[CACHE] {path.name}")
        return

    for attempt in range(3):
        try:
            url = image.toFloat().getDownloadURL({
                "region": aoi,
                "scale": scale,
                "crs": CRS_PROJECTED,
                "format": "GEO_TIFF"
            })

            r = session.get(url, timeout=180)
            r.raise_for_status()

            path.write_bytes(r.content)

            if not valid_file():
                raise RuntimeError("Invalid raster output.")

            print(f"[SAVED] {path.name}")
            return

        except Exception as e:
            path.unlink(missing_ok=True)
            print(f"[RETRY] {e}")

            if attempt == 2:
                raise

            time.sleep(10)

for year in tqdm(HISTORICAL_YEARS, desc="STEP 03_02 | Monsoon rainfall years", unit="year"):

    print(f"\n[PROCESSING] MONSOON {year}")

    start = f"{year}-06-01"
    end = f"{year}-10-01"

    try:
        c = chirps.filterDate(start, end)
        g = gpm.filterDate(start, end)

        counts = ee.Dictionary({
            "chirps": c.size(),
            "gpm": g.size()
        }).getInfo()

        nc = counts["chirps"]
        ng = counts["gpm"]

        print(f"CHIRPS daily images: {nc}")
        print(f"GPM half-hourly images: {ng}")

        if nc != 122:
            raise RuntimeError(
                f"Expected 122 CHIRPS days, found {nc}"
            )

        if ng != 5856:
            raise RuntimeError(
                f"Expected 5856 GPM intervals, found {ng}"
            )

        # CHIRPS rainfall in mm
        total = c.sum().rename("monsoon_rainfall_mm")

        maximum = c.max().rename(
            "maximum_daily_rainfall_mm"
        )

        mean = c.mean().rename(
            "mean_daily_rainfall_mm"
        )

        rainy_days = c.map(
            lambda img: img.gte(2.5)
        ).sum().rename("rainy_days")

        heavy_days = c.map(
            lambda img: img.gte(64.5)
        ).sum().rename("heavy_rainfall_days")

        chirps_stack = ee.Image.cat([
            total,
            maximum,
            mean,
            rainy_days,
            heavy_days
        ]).clip(aoi)

        download(
            chirps_stack,
            folder / f"chirps_monsoon_{year}.tif",
            5566,
            5
        )

        # GPM precipitation rate: mm/hour
        # Each observation represents 30 minutes
        gpm_total = (
            g.sum()
            .multiply(0.5)
            .rename("monsoon_rainfall_mm")
        )

        gpm_max = g.max().rename(
            "maximum_intensity_mm_per_hour"
        )

        gpm_mean = g.mean().rename(
            "mean_intensity_mm_per_hour"
        )

        gpm_stack = ee.Image.cat([
            gpm_total,
            gpm_max,
            gpm_mean
        ]).clip(aoi)

        download(
            gpm_stack,
            folder / f"gpm_monsoon_{year}.tif",
            11132,
            3
        )

        stats = total.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=5566,
            maxPixels=1e8
        ).getInfo()

        rainfall = stats.get("monsoon_rainfall_mm")

        if rainfall is None or not np.isfinite(rainfall):
            raise RuntimeError("Invalid rainfall statistic.")

        records.append({
            "year": year,
            "start": start,
            "end_exclusive": end,
            "chirps_images": nc,
            "gpm_images": ng,
            "mean_monsoon_rainfall_mm": rainfall,
            "status": "complete"
        })

        print(
            f"[PASS] {year} | "
            f"CHIRPS rainfall: {rainfall:.2f} mm"
        )

    except Exception as e:
        failed.append(year)
        print(f"[FAILED] {year}: {e}")

pd.DataFrame(records).to_csv(
    REPORTS / "03_02_rainfall_inventory.csv",
    index=False
)

if failed:
    raise RuntimeError(
        f"Incomplete rainfall years: {failed}"
    )

# Ten-season CHIRPS climatology
annual_images = []

for year in tqdm(HISTORICAL_YEARS, desc="STEP 03_02 | Validate rainfall grids", unit="year"):

    annual = chirps.filterDate(
        f"{year}-06-01",
        f"{year}-10-01"
    ).sum()

    annual_images.append(
        annual.rename("rainfall")
    )

collection = ee.ImageCollection.fromImages(
    annual_images
)

climatology = ee.Image.cat([
    collection.mean().rename("mean_monsoon_mm"),
    collection.reduce(
        ee.Reducer.stdDev()
    ).rename("monsoon_stddev_mm"),
    collection.max().rename("maximum_monsoon_mm"),
    collection.min().rename("minimum_monsoon_mm")
]).clip(aoi)

download(
    climatology,
    folder / "chirps_climatology_2017_2026.tif",
    5566,
    4
)

metadata = {
    "years": list(range(2017, 2027)),
    "season": "June-September",
    "timezone": "UTC",
    "chirps": {
        "collection": "UCSB-CHG/CHIRPS/DAILY",
        "export_scale_m": 5566,
        "bands": [
            "monsoon_rainfall_mm",
            "maximum_daily_rainfall_mm",
            "mean_daily_rainfall_mm",
            "rainy_days_ge_2.5mm",
            "heavy_rainfall_days_ge_64.5mm"
        ]
    },
    "gpm": {
        "collection": "NASA/GPM_L3/IMERG_V07",
        "export_scale_m": 11132,
        "bands": [
            "monsoon_rainfall_mm",
            "maximum_intensity_mm_per_hour",
            "mean_intensity_mm_per_hour"
        ]
    },
    "climatology_bands": [
        "mean_monsoon_mm",
        "monsoon_stddev_mm",
        "maximum_monsoon_mm",
        "minimum_monsoon_mm"
    ]
}

(REPORTS / "03_02_rainfall_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n[VALIDATION]")
print(pd.DataFrame(records).to_string(index=False))

print("\nYears completed:", len(records))
print("Expected rainfall rasters: 21")
print("Failed years:", len(failed))

print("=" * 60)
print("STEP 03_02 COMPLETED SUCCESSFULLY")
print("=" * 60)
