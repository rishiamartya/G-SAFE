import sys
import json
import hashlib
import re
import time
from pathlib import Path

import ee
import httplib2
import pandas as pd
import geopandas as gpd
from shapely import get_parts, union_all
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 60)
print("FLOODWATCH GUWAHATI")
print("STEP 04_02 | RADAR ACQUISITION PREPARATION")
print("=" * 60)

print("[PROCESSING] Connecting to Earth Engine")
ee.data.setMaxRetries(2)
ee.Initialize(project=GEE_PROJECT, http_transport=httplib2.Http(timeout=90))
print("[PASS] Earth Engine connected")

folder = RAW / "sentinel1" / "preparation"
folder.mkdir(parents=True, exist_ok=True)

inventory = pd.read_csv(
    PROCESSED / "04_01_orbit_date_inventory.csv"
)

municipal = gpd.read_file(
    PROCESSED / "guwahati_boundary.geojson"
).to_crs(4326)

extended = gpd.read_file(
    PROCESSED / "guwahati_extended_aoi.geojson"
).to_crs(4326)

municipal_geometry = municipal.geometry.union_all()
if not municipal_geometry.is_valid:
    municipal_geometry = union_all([
        part for part in get_parts(municipal.geometry.make_valid().union_all())
        if part.geom_type in {"Polygon", "MultiPolygon"}
    ])
    if municipal_geometry.is_empty or not municipal_geometry.is_valid:
        raise RuntimeError("Municipal polygon could not be repaired.")
    print("[WARNING] Removed a collapsed component from the municipal analysis geometry")
gmc = ee.Geometry(municipal_geometry.__geo_interface__)

aoi = ee.Geometry(
    extended.geometry.union_all().__geo_interface__
)

inventory["acquisition_id"] = (
    inventory["date_utc"].str.replace("-", "")
    + "_"
    + inventory["platform"].astype(str)
    + "_"
    + inventory["orbit_direction"].astype(str)
    + "_"
    + inventory["relative_orbit"].astype(str)
    + "_"
    + inventory["absolute_orbit"].astype(str)
)

def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def mosaic(ids):

    images = [
        ee.Image(i).select(["VV", "VH", "angle"])
        for i in ids.split("|")
    ]

    return (
        ee.ImageCollection.fromImages(images)
        .mosaic()
        .clip(aoi)
    )

def valid_mask(image):

    return (
        image.select(["VV", "VH"])
        .mask()
        .reduce(ee.Reducer.min())
        .unmask(0, False)
        .rename("valid")
    )

def coverage(mask, region):

    area = ee.Image.pixelArea()

    valid_area = (
        mask.multiply(area)
        .rename("valid_area")
    )

    total_area = area.rename("total_area")

    stats = ee.Image.cat([
        valid_area,
        total_area
    ]).reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=100,
        crs=CRS_PROJECTED,
        maxPixels=1e8,
        tileScale=2
    )

    return (
        ee.Number(stats.get("valid_area"))
        .divide(ee.Number(stats.get("total_area")))
        .multiply(100)
    )

def get_info(obj):

    for attempt in range(3):
        try:
            return obj.getInfo()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))

records = []
failed = []

for year in range(2017, 2027):

    cache = folder / f"coverage_{year}.csv"

    annual = inventory[
        inventory["year"] == year
    ].copy()

    print(f"\n[PROCESSING] {year}")

    if cache.exists():

        cached = pd.read_csv(cache)

        if (
            len(cached) == len(annual)
            and set(cached["acquisition_id"])
            == set(annual["acquisition_id"])
            and {
                "valid_gmc_pct",
                "valid_extended_pct"
            }.issubset(cached.columns)
            and cached.set_index("acquisition_id")["image_ids"].sort_index().equals(
                annual.set_index("acquisition_id")["image_ids"].sort_index()
            )
            and cached[["valid_gmc_pct", "valid_extended_pct"]]
            .apply(lambda column: column.between(0, 100)).all().all()
        ):
            records.extend(
                annual.merge(
                    cached[["acquisition_id", "valid_gmc_pct", "valid_extended_pct"]],
                    on="acquisition_id", validate="one_to_one",
                ).to_dict("records")
            )

            print(
                f"[CACHE] {len(cached)} acquisitions"
            )
            continue

    annual_records = []
    rows = annual.to_dict("records")

    # Batch server requests to reduce overhead
    batch_size = 10

    for start in tqdm(
        range(0, len(rows), batch_size),
        desc=f"Coverage {year}"
    ):

        batch = rows[start:start + batch_size]
        features = []

        for row in batch:

            image = mosaic(row["image_ids"])
            mask = valid_mask(image)

            features.append(
                ee.Feature(None, {
                    "acquisition_id":
                        row["acquisition_id"],
                    "valid_gmc_pct":
                        coverage(mask, gmc),
                    "valid_extended_pct":
                        coverage(mask, aoi)
                })
            )

        try:

            result = get_info(
                ee.FeatureCollection(features)
            )

            lookup = {
                f["properties"]["acquisition_id"]:
                    f["properties"]
                for f in result["features"]
            }

            for row in batch:

                stats = lookup[row["acquisition_id"]]

                row["valid_gmc_pct"] = min(
                    100,
                    max(0, stats["valid_gmc_pct"])
                )

                row["valid_extended_pct"] = min(
                    100,
                    max(0, stats["valid_extended_pct"])
                )

                annual_records.append(row)

        except Exception as e:

            failed.extend([
                row["acquisition_id"]
                for row in batch
            ])

            print(f"\n[FAILED] {e}")

    if len(annual_records) == len(annual):

        pd.DataFrame(annual_records).to_csv(
            cache, index=False
        )

        print(f"[SAVED] {cache.name}")

    records.extend(annual_records)

if failed:
    raise RuntimeError(
        f"Coverage failed for {len(failed)} acquisitions"
    )

prepared = pd.DataFrame(records)

if len(prepared) != len(inventory):
    raise RuntimeError("Incomplete acquisition preparation.")

prepared["coverage_class"] = "limited"

prepared.loc[
    prepared["valid_gmc_pct"] >= 50,
    "coverage_class"
] = "partial"

prepared.loc[
    prepared["valid_gmc_pct"] >= 95,
    "coverage_class"
] = "near_complete"

weather = pd.read_parquet(PROCESSED / "03_01_hourly_weather.parquet")
weather = weather.set_index("time").sort_index()
if not weather.index.is_unique:
    raise RuntimeError("Hourly weather timestamps must be unique.")
weather.index = weather.index.tz_localize(TIMEZONE)

# The source timestamps hourly precipitation at the end of its accumulation hour.
def first_scene_time(image_ids):
    starts = re.findall(r"_(\d{8}T\d{6})_", image_ids)
    return pd.to_datetime(min(starts), format="%Y%m%dT%H%M%S", utc=True)


event_time = prepared["image_ids"].map(first_scene_time)
prepared["first_scene_start_utc"] = event_time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
last_hour = pd.DatetimeIndex(event_time).tz_convert(TIMEZONE).floor("h")
prepared["rainfall_24h_before_mm"] = weather["rainfall_24h_mm"].reindex(last_hour).to_numpy()
prepared["rainfall_72h_before_mm"] = weather["rainfall_72h_mm"].reindex(last_hour).to_numpy()

# A relative wetness flag is a diagnostic for reviewing candidate baselines.
# It is not a flood threshold and does not remove observations from the composite.
rainfall = prepared.loc[prepared["season"] == "reference", "rainfall_72h_before_mm"]
wet_cutoff = float(rainfall.quantile(0.9))
if not rainfall.notna().any():
    raise RuntimeError("Antecedent rainfall unavailable for all reference acquisitions.")
prepared["reference_rainfall_flag"] = "not_reference"
prepared.loc[rainfall.index, "reference_rainfall_flag"] = "typical"
prepared.loc[rainfall.index[rainfall.isna()], "reference_rainfall_flag"] = "missing"
prepared.loc[rainfall.index[rainfall > wet_cutoff], "reference_rainfall_flag"] = "elevated"


def reference_support(image_groups, reference_id, events):
    event_images = events.set_index("acquisition_id")["image_ids"].to_dict()
    fingerprint = hashlib.sha256(
        json.dumps(["support-v2", CRS_PROJECTED, 100, image_groups, event_images,
                    municipal_geometry.wkb_hex, extended.geometry.to_json()]).encode()
    ).hexdigest()
    checkpoint = folder / f"reference_support_{reference_id}.json"
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text())
        if cached.get("fingerprint") == fingerprint:
            stats = cached.get("stats", {})
            overlap = cached.get("overlap", {})
            if set(overlap) == set(event_images) and all(
                set(values) == {"gmc", "extended"}
                and all(0 <= pct <= 100 for pct in values.values())
                for values in overlap.values()
            ) and all(
                set(stats.get(region, {})) == {"mean_count", "max_count", "at_least_three_pct"}
                and 0 <= stats[region]["mean_count"] <= stats[region]["max_count"] <= len(image_groups)
                and 0 <= stats[region]["at_least_three_pct"] <= 100
                for region in ("gmc", "extended")
            ):
                print(f"[CACHE] Reference support {reference_id}")
                return stats, overlap

    print(f"[PROCESSING] Reference support {reference_id} ({len(image_groups)} acquisitions)")
    if image_groups:
        count = ee.ImageCollection.fromImages([
            valid_mask(mosaic(ids)).gt(0) for ids in image_groups
        ]).sum().rename("count")
    else:
        count = ee.Image.constant(0).rename("count")
    supported = count.gte(3).rename("supported")
    diagnostics = count.addBands(supported)
    for index, ids in enumerate(event_images.values()):
        overlap_mask = supported.And(valid_mask(mosaic(ids)).gt(0))
        diagnostics = diagnostics.addBands(overlap_mask.rename(f"event_{index}"))
    reducer = ee.Reducer.mean().combine(ee.Reducer.max(), sharedInputs=True)
    result = get_info(ee.Dictionary({
        name: diagnostics.reduceRegion(
            reducer=reducer, geometry=region, crs=CRS_PROJECTED,
            scale=100, maxPixels=1e8, tileScale=2,
        )
        for name, region in (("gmc", gmc), ("extended", aoi))
    }))
    stats = {
        name: {
            "mean_count": values["count_mean"],
            "max_count": values["count_max"],
            "at_least_three_pct": 100 * values["supported_mean"],
        }
        for name, values in result.items()
    }
    for values in stats.values():
        if not (
            0 <= values["mean_count"] <= values["max_count"] <= len(image_groups)
            and 0 <= values["at_least_three_pct"] <= 100
        ):
            raise RuntimeError(f"Invalid reference support for {reference_id}: {values}")
    overlap = {
        acquisition_id: {
            name: 100 * values[f"event_{index}_mean"]
            for name, values in result.items()
        }
        for index, acquisition_id in enumerate(event_images)
    }
    if not all(0 <= pct <= 100 for values in overlap.values() for pct in values.values()):
        raise RuntimeError(f"Invalid event overlap for {reference_id}")
    save_json(checkpoint, {"fingerprint": fingerprint, "stats": stats, "overlap": overlap})
    return stats, overlap

reference = prepared[
    prepared["season"] == "reference"
].copy()

monsoon = prepared[
    prepared["season"] == "monsoon"
].copy()

# Prepare orbit-specific reference groups

group_columns = [
    "year",
    "orbit_direction",
    "relative_orbit"
]

reference_groups = []
reference_lookup = {}
event_overlap = {}
monsoon_groups = monsoon.groupby(group_columns)

for key, group in tqdm(
    reference.groupby(group_columns), desc="STEP 04_02 | Reference groups", unit="group",
):

    year, direction, orbit = key

    # Prefer references covering at least 95% of GMC
    selected = group[
        group["valid_gmc_pct"] >= 95
    ]

    selection = "near_complete"

    # Fallback to partial reference acquisitions
    if len(selected) < 3:

        selected = group[
            group["valid_gmc_pct"] >= 50
        ]

        selection = "partial_fallback"

    if len(selected) < 3:
        selected = group[group["valid_gmc_pct"] > 0]
        selection = "limited_footprint_fallback"

    reference_id = f"{year}_{direction}_{orbit}"
    image_groups = selected["image_ids"].tolist()
    events = monsoon_groups.get_group(key) if key in monsoon_groups.groups else monsoon.iloc[:0]
    support, overlap = reference_support(image_groups, reference_id, events)
    event_overlap.update(overlap)

    entry = {
        "reference_id": reference_id,
        "year": int(year),
        "orbit_direction": direction,
        "relative_orbit": int(orbit),
        "available_acquisitions": len(group),
        "selected_acquisitions": len(selected),
        "selection_method": selection,
        "mean_gmc_coverage_pct": (
            float(selected["valid_gmc_pct"].mean())
            if len(selected) else None
        ),
        "acquisition_ids":
            selected["acquisition_id"].tolist(),
        "image_groups": image_groups,
        "rainfall_72h_median_mm": (
            float(selected["rainfall_72h_before_mm"].median())
            if selected["rainfall_72h_before_mm"].notna().any() else None
        ),
        "elevated_rainfall_acquisitions": int(selected["reference_rainfall_flag"].eq("elevated").sum()),
        "missing_rainfall_acquisitions": int(selected["reference_rainfall_flag"].eq("missing").sum()),
        **{f"reference_{region}_{metric}": value
           for region, metrics in support.items() for metric, value in metrics.items()},
    }

    reference_groups.append(entry)
    reference_lookup[key] = entry

# Build monsoon processing manifest

manifest = []

for row in monsoon.to_dict("records"):

    key = (
        row["year"],
        row["orbit_direction"],
        row["relative_orbit"]
    )

    ref = reference_lookup.get(key)

    row["reference_id"] = (
        ref["reference_id"] if ref else None
    )

    row["reference_count"] = (
        ref["selected_acquisitions"] if ref else 0
    )

    row["reference_gmc_at_least_three_pct"] = (
        ref["reference_gmc_at_least_three_pct"] if ref else None
    )
    row["reference_extended_at_least_three_pct"] = (
        ref["reference_extended_at_least_three_pct"] if ref else None
    )

    overlap = event_overlap[row["acquisition_id"]]
    row["joint_gmc_pct"] = overlap["gmc"]
    row["joint_extended_pct"] = overlap["extended"]

    if row["reference_count"] < 3:

        row["processing_status"] = (
            "insufficient_reference"
        )

    elif row["joint_gmc_pct"] == 0:

        row["processing_status"] = "no_municipal_overlap"

    elif row["joint_gmc_pct"] < 50:

        row["processing_status"] = (
            "ready_limited"
        )

    elif row["joint_gmc_pct"] < 95:

        row["processing_status"] = (
            "ready_partial"
        )

    else:

        row["processing_status"] = (
            "ready_complete"
        )

    manifest.append(row)

manifest = pd.DataFrame(manifest)

if (
    not prepared["acquisition_id"].is_unique
    or not manifest["acquisition_id"].is_unique
    or set(manifest["acquisition_id"]) != set(monsoon["acquisition_id"])
    or manifest["reference_id"].isna().any()
):
    raise RuntimeError("Acquisition or reference linkage validation failed.")

prepared.to_csv(PROCESSED / "04_02_prepared_acquisitions.csv", index=False)

manifest.to_csv(
    PROCESSED / "04_02_flood_processing_manifest.csv",
    index=False
)

(PROCESSED / "04_02_reference_groups.json").write_text(
    json.dumps(reference_groups, indent=2)
)

reference_summary = pd.DataFrame([
    {
        k: v for k, v in group.items()
        if k not in [
            "acquisition_ids",
            "image_groups"
        ]
    }
    for group in reference_groups
])

reference_summary.to_csv(
    REPORTS / "04_02_reference_summary.csv",
    index=False
)

annual_summary = pd.crosstab(
    manifest["year"],
    manifest["processing_status"]
)

annual_summary.to_csv(
    REPORTS / "04_02_processing_summary.csv"
)

metadata = {
    "total_acquisitions": len(prepared),
    "reference_acquisitions": len(reference),
    "monsoon_acquisitions": len(monsoon),
    "reference_groups": len(reference_groups),
    "coverage_assessment_scale_m": 100,
    "near_complete_threshold_pct": 95,
    "partial_threshold_pct": 50,
    "minimum_reference_acquisitions": 3,
    "reference_count_method": "Sum of joint VV/VH support per acquisition on the 100 m UTM grid.",
    "event_readiness": "Municipal coverage of overlap between joint event VV/VH validity and per-pixel reference count >= 3 at 100 m. Recalculate the pixel mask at the flood processing resolution.",
    "rainfall_source": "Step 03_01 Open-Meteo historical ERA5 precipitation at municipal centroid",
    "reference_rainfall_72h_p90_mm": wet_cutoff,
    "reference_rainfall_method": "Flag above pooled reference-season p90 for review. Missing windows retained and explicit. No rainfall-based exclusions.",
    "processing_status": {
        k: int(v)
        for k, v in manifest[
            "processing_status"
        ].value_counts().items()
    }
}

(REPORTS / "04_02_preparation_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n[REFERENCE GROUP SUMMARY]")
print(reference_summary.to_string(index=False))

print("\n[ANNUAL PROCESSING SUMMARY]")
print(annual_summary.to_string())

print("\n[MONSOON PROCESSING STATUS]")
print(manifest["processing_status"].value_counts())

print("\n[FINAL VALIDATION]")
print(f"Prepared acquisitions: {len(prepared)}")
print(f"Reference acquisitions: {len(reference)}")
print(f"Monsoon acquisitions: {len(monsoon)}")
print(f"Reference groups: {len(reference_groups)}")

print(
    "Ready complete:",
    (manifest["processing_status"]
     == "ready_complete").sum()
)

print(
    "Ready partial:",
    (manifest["processing_status"]
     == "ready_partial").sum()
)

print(
    "Ready with limited coverage:",
    (manifest["processing_status"]
     == "ready_limited").sum()
)

print(
    "Insufficient reference:",
    (manifest["processing_status"]
     == "insufficient_reference").sum()
)

print(f"Failed acquisitions: {len(failed)}")

print("\n[SAVED] 04_02_prepared_acquisitions.csv")
print("[SAVED] 04_02_flood_processing_manifest.csv")
print("[SAVED] 04_02_reference_groups.json")
print("[SAVED] 04_02_reference_summary.csv")
print("[SAVED] 04_02_processing_summary.csv")
print("[SAVED] 04_02_preparation_metadata.json")

print("=" * 60)
print("STEP 04_02 COMPLETED SUCCESSFULLY")
print("=" * 60)
