import sys
import json
import time
from pathlib import Path

import ee
import pandas as pd
import geopandas as gpd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 60)
print("FLOODWATCH GUWAHATI")
print("STEP 04_01 | SENTINEL-1 ACQUISITION INVENTORY")
print("=" * 60)

ee.Initialize(project=GEE_PROJECT)

folder = RAW / "sentinel1"
folder.mkdir(parents=True, exist_ok=True)

boundary = gpd.read_file(
    PROCESSED / "guwahati_extended_aoi.geojson"
).to_crs(4326)

aoi = ee.Geometry(
    boundary.geometry.union_all().__geo_interface__
)

municipal = gpd.read_file(
    PROCESSED / "guwahati_boundary.geojson"
).to_crs(4326)

gmc = ee.Geometry(
    municipal.geometry.union_all().__geo_interface__
)

collection = (
    ee.ImageCollection("COPERNICUS/S1_GRD")
    .filterBounds(aoi)
    .filter(ee.Filter.eq("instrumentMode", "IW"))
    .filter(ee.Filter.eq("resolution_meters", 10))
    .filter(
        ee.Filter.listContains(
            "transmitterReceiverPolarisation", "VV"
        )
    )
    .filter(
        ee.Filter.listContains(
            "transmitterReceiverPolarisation", "VH"
        )
    )
)

def extract_metadata(image):

    image = ee.Image(image)
    date = ee.Date(image.get("system:time_start"))
    footprint = image.geometry()

    coverage = (
        footprint.intersection(gmc, 100)
        .area(100)
        .divide(gmc.area(100))
        .multiply(100)
    )

    extended_coverage = (
        footprint.intersection(aoi, 100)
        .area(100)
        .divide(aoi.area(100))
        .multiply(100)
    )

    return ee.Feature(None, {
        "image_id": image.id(),
        "date_utc": date.format("YYYY-MM-dd"),
        "datetime_utc": date.format(
            "YYYY-MM-dd HH:mm:ss"
        ),
        "timestamp": image.get("system:time_start"),
        "platform": image.get("platform_number"),
        "orbit_direction": image.get("orbitProperties_pass"),
        "relative_orbit": image.get("relativeOrbitNumber_start"),
        "absolute_orbit": image.get("orbitNumber_start"),
        "resolution_m": image.get("resolution_meters"),
        "municipal_coverage_pct": coverage,
        "extended_coverage_pct": extended_coverage
    })

frames = []
failed = []

for year in tqdm(HISTORICAL_YEARS, desc="STEP 04_01 | Sentinel-1 inventory years", unit="year"):

    seasons = {
        "reference": (
            f"{year}-01-01",
            f"{year}-05-01"
        ),
        "monsoon": (
            f"{year}-06-01",
            f"{year}-10-01"
        )
    }

    for season, (start, end) in seasons.items():

        cache = folder / f"inventory_{year}_{season}.csv"

        print(f"\n[PROCESSING] {year} | {season.upper()}")

        try:
            if cache.exists():
                df = pd.read_csv(cache)

                if not df.empty and {
                    "image_id",
                    "timestamp",
                    "relative_orbit",
                    "municipal_coverage_pct",
                    "extended_coverage_pct"
                }.issubset(df.columns):

                    frames.append(df)
                    print(f"[CACHE] {len(df)} acquisitions")
                    continue

            subset = collection.filterDate(start, end)
            count = subset.size().getInfo()

            print(f"[FOUND] {count} satellite scenes")

            if count == 0:
                raise RuntimeError("No acquisitions found.")

            features = None

            for attempt in range(3):
                try:
                    features = ee.FeatureCollection(
                        subset.map(extract_metadata)
                    ).getInfo()["features"]
                    break

                except Exception as e:
                    print(f"[RETRY] {e}")

                    if attempt == 2:
                        raise

                    time.sleep(10)

            df = pd.DataFrame([
                feature["properties"]
                for feature in features
            ])

            if len(df) != count:
                raise RuntimeError("Incomplete metadata extraction.")

            df["year"] = year
            df["season"] = season

            df["image_id"] = df["image_id"].apply(
                lambda x: x if x.startswith("COPERNICUS/")
                else f"COPERNICUS/S1_GRD/{x}"
            )

            df["municipal_coverage_pct"] = (
                df["municipal_coverage_pct"].clip(0, 100)
            )

            df["extended_coverage_pct"] = (
                df["extended_coverage_pct"].clip(0, 100)
            )

            df = df.sort_values("timestamp")

            df.to_csv(cache, index=False)
            frames.append(df)

            print(f"[SAVED] {cache.name}")
            print(f"[PASS] {len(df)} acquisitions")

        except Exception as e:
            failed.append(f"{year}_{season}")
            print(f"[FAILED] {e}")

if failed:
    raise RuntimeError(
        f"Incomplete inventories: {failed}"
    )

inventory = (
    pd.concat(frames, ignore_index=True)
    .drop_duplicates("image_id")
    .sort_values("timestamp")
    .reset_index(drop=True)
)

required = [
    "image_id",
    "timestamp",
    "platform",
    "orbit_direction",
    "relative_orbit",
    "municipal_coverage_pct",
    "extended_coverage_pct"
]

if inventory[required].isna().any().any():
    raise RuntimeError("Missing acquisition metadata.")

inventory["datetime_ist"] = (
    pd.to_datetime(
        inventory["timestamp"],
        unit="ms",
        utc=True
    )
    .dt.tz_convert("Asia/Kolkata")
)

inventory["orbit_group"] = (
    inventory["orbit_direction"].astype(str)
    + "_"
    + inventory["relative_orbit"].astype(str)
)

inventory["coverage_class"] = np.select(
    [
        inventory["municipal_coverage_pct"] >= 95,
        inventory["municipal_coverage_pct"] >= 50
    ],
    [
        "near_complete",
        "partial"
    ],
    default="limited"
)

inventory.to_csv(
    PROCESSED / "04_01_sentinel1_inventory.csv",
    index=False
)

inventory.to_parquet(
    PROCESSED / "04_01_sentinel1_inventory.parquet",
    index=False
)

# Group scenes belonging to the same orbit-date

acquisitions = (
    inventory.groupby(
        [
            "year",
            "season",
            "date_utc",
            "platform",
            "orbit_direction",
            "relative_orbit",
            "absolute_orbit"
        ],
        as_index=False
    )
    .agg(
        scene_count=("image_id", "size"),
        maximum_scene_coverage_pct=(
            "municipal_coverage_pct", "max"
        ),
        image_ids=(
            "image_id", lambda x: "|".join(x)
        )
    )
)

acquisitions.to_csv(
    PROCESSED / "04_01_orbit_date_inventory.csv",
    index=False
)

# Annual acquisition summary

summary = (
    acquisitions.groupby(["year", "season"])
    .size()
    .unstack(fill_value=0)
    .reindex(range(2017, 2027), fill_value=0)
)

summary["total"] = summary.sum(axis=1)

summary.to_csv(
    REPORTS / "04_01_annual_acquisition_summary.csv"
)

# Identify available same-orbit reference acquisitions

reference = acquisitions[
    acquisitions["season"] == "reference"
]

monsoon = acquisitions[
    acquisitions["season"] == "monsoon"
].copy()

reference_counts = (
    reference.groupby([
        "year",
        "orbit_direction",
        "relative_orbit"
    ])
    .size()
    .rename("reference_acquisitions")
    .reset_index()
)

monsoon = monsoon.merge(
    reference_counts,
    on=[
        "year",
        "orbit_direction",
        "relative_orbit"
    ],
    how="left"
)

monsoon["reference_acquisitions"] = (
    monsoon["reference_acquisitions"]
    .fillna(0)
    .astype(int)
)

monsoon.to_csv(
    PROCESSED / "04_01_monsoon_processing_inventory.csv",
    index=False
)

unmatched = int(
    (monsoon["reference_acquisitions"] == 0).sum()
)

metadata = {
    "collection": "COPERNICUS/S1_GRD",
    "years": list(range(2017, 2027)),
    "reference_months": [1, 2, 3, 4],
    "monsoon_months": [6, 7, 8, 9],
    "polarisation": ["VV", "VH"],
    "instrument_mode": "IW",
    "nominal_pixel_spacing_m": 10,
    "total_scenes": len(inventory),
    "total_orbit_date_acquisitions": len(acquisitions),
    "reference_acquisitions": len(reference),
    "monsoon_acquisitions": len(monsoon),
    "monsoon_without_same_year_reference": unmatched,
    "orbit_groups": sorted(
        inventory["orbit_group"].unique().tolist()
    )
}

(REPORTS / "04_01_sentinel1_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n[ANNUAL ACQUISITION SUMMARY]")
print(summary.to_string())

print("\n[ORBIT DISTRIBUTION]")
print(inventory["orbit_group"].value_counts())

print("\n[PLATFORM DISTRIBUTION]")
print(inventory["platform"].value_counts())

print("\n[COVERAGE DISTRIBUTION]")
print(inventory["coverage_class"].value_counts())

print("\n[FINAL VALIDATION]")
print(f"Total satellite scenes: {len(inventory)}")
print(f"Total orbit-date acquisitions: {len(acquisitions)}")
print(f"Reference acquisitions: {len(reference)}")
print(f"Monsoon acquisitions: {len(monsoon)}")
print(f"Unique orbit groups: {inventory['orbit_group'].nunique()}")
print(f"Monsoon acquisitions without reference: {unmatched}")
print(f"Failed inventories: {len(failed)}")

print("\n[SAVED] 04_01_sentinel1_inventory.csv")
print("[SAVED] 04_01_sentinel1_inventory.parquet")
print("[SAVED] 04_01_orbit_date_inventory.csv")
print("[SAVED] 04_01_monsoon_processing_inventory.csv")
print("[SAVED] 04_01_annual_acquisition_summary.csv")
print("[SAVED] 04_01_sentinel1_metadata.json")

print("=" * 60)
print("STEP 04_01 COMPLETED SUCCESSFULLY")
print("=" * 60)
