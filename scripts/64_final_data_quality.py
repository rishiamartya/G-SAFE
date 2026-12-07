import sys
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import ee
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.features import rasterize
from shapely.geometry import mapping
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 70)
print("FLOODWATCH GUWAHATI")
print("STEP 64 | FINAL DATA QUALITY AND SUPPLEMENTATION")
print("=" * 70)

ee.Initialize(project=GEE_PROJECT)

DEST = RAW / "supplementary"
DB = PROCESSED / "spatial_database"
EXPOSURE = PROCESSED / "exposure_database"

DEST.mkdir(parents=True, exist_ok=True)

checks = []
session = requests.Session()

def record(name, status, detail):

    checks.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {name}: {detail}")


def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, default=str)
    )

    temporary.replace(path)


boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_boundary.gpkg"
).to_crs(CRS_PROJECTED)

wards = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_wards.gpkg"
).to_crs(CRS_PROJECTED)

geom = boundary.geometry.union_all()

geographic = boundary.to_crs(CRS_GEOGRAPHIC)

region = ee.Geometry.Rectangle(
    geographic.total_bounds.tolist()
)

with rasterio.open(
    DB / "09_predictor_stack.tif"
) as src:

    profile = src.profile.copy()
    shape = src.shape
    transform = src.transform
    crs = src.crs
    bounds = src.bounds

municipal = rasterize(
    [(geom, 1)],
    out_shape=shape,
    transform=transform,
    dtype="uint8"
).astype(bool)


def download(name, image, parameters):

    path = DEST / f"{name}.tif"

    if path.exists():

        try:

            with rasterio.open(path) as src:

                assert src.crs is not None
                assert src.count >= 1
                assert src.width > 0
                assert src.height > 0

            print(f"[CACHE] {name}")

            return path

        except Exception:

            path.unlink()

    temporary = path.with_suffix(".part")

    for attempt in range(3):

        try:

            url = image.getDownloadURL({
                "name": name,
                "format": "GEO_TIFF",
                **parameters
            })

            with session.get(
                url,
                stream=True,
                timeout=(30, 240)
            ) as response:

                response.raise_for_status()

                with temporary.open("wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=65536
                    ):

                        if chunk:
                            file.write(chunk)

            with rasterio.open(temporary) as src:

                assert src.crs is not None
                assert src.count >= 1

            temporary.replace(path)

            return path

        except Exception:

            temporary.unlink(missing_ok=True)

            if attempt == 2:
                raise

            time.sleep(5 * (attempt + 1))


# =====================================================
# 1. UPDATED WORLDPOP NATIVE-GRID POPULATION
# =====================================================

print("\n01 | UPDATED WORLDPOP POPULATION")

population_records = []

try:

    collection = (
        ee.ImageCollection(
            "WorldPop/GP/100m/R2025A/v1/pop"
        )
        .filterBounds(region)
    )

    first = ee.Image(collection.first())

    print(
        "Available bands:",
        first.bandNames().getInfo()
    )

    print(
        "First image properties:",
        first.propertyNames().getInfo()
    )

    for year in tqdm(
        range(2017, 2027),
        desc="Updated population years"
    ):

        try:

            annual = collection.filterDate(
                f"{year}-01-01",
                f"{year+1}-01-01"
            )

            count = annual.size().getInfo()

            if count == 0:

                record(
                    f"Population {year}",
                    "WARN",
                    "No matching annual image"
                )

                continue

            # Prefer an India-specific image where
            # country metadata is available.

            india = annual.filter(
                ee.Filter.eq("country", "IND")
            )

            if india.size().getInfo() > 0:
                annual = india

            image = ee.Image(annual.first())

            bands = image.bandNames().getInfo()

            if "population" in bands:

                band = "population"

            elif "population_count" in bands:

                band = "population_count"

            else:

                raise ValueError(
                    f"Unrecognised population bands: {bands}"
                )

            image = image.select(band)

            native = image.projection().getInfo()

            path = download(
                f"worldpop_r2025a_{year}",
                image.toFloat().unmask(-9999),
                {
                    "region": region,
                    "crs": native["crs"],
                    "crs_transform": native["transform"]
                }
            )

            with rasterio.open(path) as src:

                arr = src.read(1).astype(float)

                valid = (
                    np.isfinite(arr)
                    & (arr >= 0)
                )

                if src.nodata is not None:
                    valid &= arr != src.nodata

                local = wards.to_crs(src.crs)

                zones = rasterize(
                    [
                        (g, int(n))
                        for g, n in zip(
                            local.geometry,
                            local.ward_number
                        )
                    ],
                    out_shape=src.shape,
                    transform=src.transform,
                    fill=0,
                    dtype="uint16"
                )

                city_mask = zones > 0

                if not (valid & city_mask).any():

                    raise ValueError(
                        "No valid municipal population"
                    )

                total = float(
                    arr[valid & city_mask].sum()
                )

                ward_total = 0

                for number in wards.ward_number:

                    mask = (
                        valid
                        & (zones == int(number))
                    )

                    estimate = float(
                        arr[mask].sum()
                    )

                    ward_total += estimate

                    population_records.append({
                        "year": year,
                        "ward_number": int(number),
                        "estimated_population": estimate,
                        "valid_cells": int(mask.sum()),
                        "source": "WorldPop R2025A",
                        "native_grid": True
                    })

                assert np.isclose(
                    total, ward_total
                )

                record(
                    f"Population {year}",
                    "PASS",
                    f"{total:,.0f} estimated residents"
                )

        except Exception as error:

            record(
                f"Population {year}",
                "WARN",
                error
            )

except Exception as error:

    record(
        "Updated WorldPop collection",
        "WARN",
        error
    )

pd.DataFrame(
    population_records,
    columns=[
        "year", "ward_number",
        "estimated_population",
        "valid_cells", "source",
        "native_grid"
    ]
).to_csv(
    REPORTS / "64_updated_ward_population.csv",
    index=False
)


# =====================================================
# 2. GOOGLE OPEN BUILDINGS
# =====================================================

print("\n02 | GOOGLE OPEN BUILDINGS")

try:

    buildings = (
        ee.FeatureCollection(
            "GOOGLE/Research/open-buildings/v3/polygons"
        )
        .filterBounds(region)
        .filter(
            ee.Filter.gte("confidence", 0.75)
        )
    )

    print(
        "Candidate building count:",
        buildings.size().getInfo()
    )

    # Rasterize footprints directly in Earth Engine.
    # Avoid downloading a very large vector collection.

    fine = (
        ee.Image.constant(0)
        .byte()
        .paint(buildings, 1)
        .rename("building_presence")
        .setDefaultProjection(
            CRS_PROJECTED, None, 10
        )
    )

    coverage = (
        fine.reduceResolution(
            reducer=ee.Reducer.mean(),
            maxPixels=1024
        )
        .multiply(100)
        .rename("building_coverage_pct")
        .toFloat()
    )

    path = download(
        "open_buildings_coverage_100m",
        coverage,
        {
            "crs": CRS_PROJECTED,
            "crs_transform": [
                transform.a, transform.b, transform.c,
                transform.d, transform.e, transform.f
            ],
            "dimensions": [
                shape[1], shape[0]
            ]
        }
    )

    with rasterio.open(path) as src:

        assert src.shape == shape
        assert src.crs == crs
        assert src.transform.almost_equals(transform)

        arr = src.read(1).astype("float32")

    valid = (
        municipal
        & np.isfinite(arr)
        & (arr >= 0)
        & (arr <= 100)
    )

    if not valid.any():
        raise ValueError("No valid building coverage")

    arr[~valid] = -9999

    output = (
        EXPOSURE /
        "open_buildings_coverage_pct.tif"
    )

    out_profile = profile.copy()

    out_profile.update(
        count=1,
        dtype="float32",
        nodata=-9999,
        compress="deflate"
    )

    with rasterio.open(
        output, "w", **out_profile
    ) as dst:

        dst.write(arr, 1)

        dst.set_band_description(
            1, "open_buildings_coverage_pct"
        )

    record(
        "Google Open Buildings",
        "PASS",
        f"Mean mapped coverage: "
        f"{arr[valid].mean():.2f}%"
    )

except Exception as error:

    record(
        "Google Open Buildings",
        "WARN",
        error
    )


# =====================================================
# 3. BRAHMAPUTRA DISCHARGE SCREENING
# =====================================================

print("\n03 | BRAHMAPUTRA DISCHARGE SCREENING")

locations = [
    (26.190, 91.700),
    (26.195, 91.710),
    (26.200, 91.720),
    (26.200, 91.730),
    (26.205, 91.740),
    (26.205, 91.750),
    (26.210, 91.760),
    (26.215, 91.770),
    (26.220, 91.780)
]

river_records = []

for lat, lon in tqdm(
    locations,
    desc="Candidate river locations"
):

    try:

        response = session.get(
            "https://flood-api.open-meteo.com/v1/flood",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "river_discharge",
                "past_days": 30,
                "forecast_days": 7
            },
            timeout=60
        )

        response.raise_for_status()

        data = response.json()

        values = np.array([
            np.nan if x is None else x
            for x in data["daily"]["river_discharge"]
        ], dtype=float)

        valid = values[np.isfinite(values)]

        if not len(valid):
            continue

        river_records.append({
            "requested_latitude": lat,
            "requested_longitude": lon,
            "returned_latitude": data.get("latitude"),
            "returned_longitude": data.get("longitude"),
            "median_discharge_m3s":
                float(np.median(valid)),
            "maximum_discharge_m3s":
                float(valid.max()),
            "plausible_large_river_candidate":
                bool(np.median(valid) >= 1000),
            "river_reach_verified": False
        })

    except Exception as error:

        print(f"[WARN] {lat}, {lon}: {error}")

    time.sleep(0.5)

river = pd.DataFrame(river_records)

river.to_csv(
    REPORTS / "64_river_reach_candidates.csv",
    index=False
)

if not river.empty:

    print(river.to_string(index=False))

    candidates = river[
        river.plausible_large_river_candidate
    ]

    record(
        "River discharge screening",
        "WARN",
        f"{len(candidates)} plausible candidates; "
        "river identity remains unverified"
    )

else:

    record(
        "River discharge screening",
        "WARN",
        "No usable candidate responses"
    )

# Do not automatically promote the largest discharge
# to a verified Brahmaputra observation.

save_json(
    LIVE / "64_river_quality_gate.json",
    {
        "official_gauge": False,
        "river_reach_verified": False,
        "display_as_brahmaputra_discharge": False,
        "candidate_locations": river_records,
        "reason": (
            "Model grid reach requires independent "
            "hydrographic verification"
        )
    }
)


# =====================================================
# 4. RAINFALL BAND VERIFICATION
# =====================================================

print("\n04 | RAINFALL BAND VERIFICATION")

rainfall_verified = False

try:

    source = (
        ROOT /
        "scripts/03_02_spatial_rainfall.py"
    ).read_text()

    required = [
        'collection.mean().rename("mean_monsoon_mm")',
        'rename("monsoon_stddev_mm")',
        'collection.max().rename("maximum_monsoon_mm")',
        'collection.min().rename("minimum_monsoon_mm")'
    ]

    positions = [
        source.index(term)
        for term in required
    ]

    assert positions == sorted(positions)

    path = (
        RAW / "spatial_rainfall" /
        "chirps_climatology_2017_2026.tif"
    )

    with rasterio.open(path) as src:

        assert src.count == 4

        mean, std, maximum, minimum = (
            src.read(masked=True)
            .astype(float)
            .filled(np.nan)
        )

        valid = (
            np.isfinite(mean)
            & np.isfinite(std)
            & np.isfinite(maximum)
            & np.isfinite(minimum)
        )

        assert valid.any()

        assert np.all(std[valid] >= 0)

        assert np.all(
            maximum[valid] >= mean[valid]
        )

        assert np.all(
            minimum[valid] <= mean[valid]
        )

    rainfall_verified = True

    record(
        "CHIRPS climatology band order",
        "PASS",
        "Mean, standard deviation, maximum, minimum"
    )

except Exception as error:

    record(
        "CHIRPS climatology verification",
        "WARN",
        error
    )


# =====================================================
# 5. DRAINAGE DENSITY INTEGRATION
# =====================================================

print("\n05 | DRAINAGE DENSITY INTEGRATION")

try:

    path = (
        DB /
        "drainage_length_density_km_km2.tif"
    )

    with rasterio.open(path) as src:

        assert src.shape == shape
        assert src.crs == crs
        assert src.transform.almost_equals(transform)

        density = src.read(
            1, masked=True
        ).astype(float).filled(np.nan)

    assert np.isfinite(
        density[municipal]
    ).all()

    assert (
        density[municipal] >= 0
    ).all()

    features = pd.read_parquet(
        DB / "09_spatial_features.parquet"
    )

    rows = features.row.to_numpy(dtype=int)

    cols = features.column.to_numpy(dtype=int)

    features[
        "drainage_length_density_km_km2"
    ] = density[rows, cols]

    features.to_parquet(
        DB / "64_spatial_features_enriched.parquet",
        index=False
    )

    record(
        "Drainage density integration",
        "PASS",
        f"{len(features):,} spatial cells enriched"
    )

except Exception as error:

    record(
        "Drainage density integration",
        "FAIL",
        error
    )


# =====================================================
# 6. HISTORICAL ENVIRONMENTAL ARCHIVE AUDIT
# =====================================================

print("\n06 | ENVIRONMENTAL ARCHIVE AUDIT")

environment_records = []

for year in tqdm(
    range(2017, 2027),
    desc="Environmental quality checks"
):

    for name in [
        "lulc", "ndvi", "built_probability"
    ]:

        try:

            folder = (
                DB if year == 2026
                else RAW / "historical_environment"
            )

            path = folder / f"{name}_{year}.tif"

            with rasterio.open(path) as src:

                assert src.shape == shape
                assert src.crs == crs
                assert src.transform.almost_equals(
                    transform
                )

                arr = src.read(
                    1, masked=True
                ).astype(float).filled(np.nan)

            valid = (
                municipal
                & np.isfinite(arr)
            )

            if name == "lulc":

                valid &= np.isin(
                    arr, np.arange(9)
                )

            elif name == "ndvi":

                valid &= (
                    (arr >= -1) & (arr <= 1)
                )

            else:

                valid &= (
                    (arr >= 0) & (arr <= 1)
                )

            pct = (
                100 * valid.sum()
                / municipal.sum()
            )

            environment_records.append({
                "year": year,
                "dataset": name,
                "valid_coverage_pct": pct,
                "aligned": True,
                "status": (
                    "PASS" if pct >= 95
                    else "WARN"
                )
            })

        except Exception as error:

            environment_records.append({
                "year": year,
                "dataset": name,
                "status": "FAIL",
                "error": str(error)
            })

environment = pd.DataFrame(
    environment_records
)

environment.to_csv(
    REPORTS / "64_environment_quality.csv",
    index=False
)

passed = int(
    (environment.status == "PASS").sum()
)

record(
    "Environmental archive",
    "PASS" if passed == 30 else "WARN",
    f"{passed}/30 layers passed alignment "
    "and coverage checks"
)

record(
    "Historical composite consistency",
    "WARN",
    "Temporal sampling and 2026 aggregation "
    "differences remain; quantitative change "
    "analysis not yet approved"
)


# =====================================================
# 7. LIVE WEATHER ACCUMULATION AUDIT
# =====================================================

print("\n07 | LIVE WEATHER QUALITY")

try:

    weather = pd.read_parquet(
        LIVE / "63_hourly_weather.parquet"
    )

    weather["time"] = pd.to_datetime(
        weather.time,
        utc=True
    )

    weather = weather.sort_values("time")

    assert not weather.time.duplicated().any()

    assert weather.time.diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all()

    current = pd.Timestamp.now(
        tz=TIMEZONE
    ).floor("h").tz_convert("UTC")

    rain = pd.to_numeric(
        weather.precipitation,
        errors="coerce"
    )

    weather["precipitation"] = rain.where(
        rain >= 0
    )

    # Open-Meteo hourly precipitation represents
    # accumulation over the preceding hour.

    recent = weather[
        weather.time <= current
    ]

    future = weather[
        weather.time > current
    ]

    def complete_total(frame, hours, forecast=False):

        if forecast:

            expected = pd.date_range(
                current + pd.Timedelta(hours=1),
                periods=hours,
                freq="h"
            )

        else:

            expected = pd.date_range(
                end=current,
                periods=hours,
                freq="h"
            )

        values = (
            frame.set_index("time")
            .precipitation
            .reindex(expected)
        )

        if values.isna().any():
            return None

        return float(values.sum())

    summary = {
        "source": "Open-Meteo",
        "checked_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "recent_model_estimates": {},
        "forecasts": {},
        "station_observations": False
    }

    for hours in [3, 6, 12, 24, 48, 72, 168]:

        summary["recent_model_estimates"][
            f"{hours}h_mm"
        ] = complete_total(
            recent, hours
        )

        summary["forecasts"][
            f"{hours}h_mm"
        ] = complete_total(
            future, hours, forecast=True
        )

    save_json(
        LIVE / "64_weather_quality_summary.json",
        summary
    )

    record(
        "Live weather time series",
        "PASS",
        f"{len(weather)} continuous hourly records"
    )

    print(json.dumps(summary, indent=2))

except Exception as error:

    record(
        "Live weather quality",
        "WARN",
        error
    )


# =====================================================
# 8. FINAL DATA READINESS REPORT
# =====================================================

print("\n08 | FINAL DATA READINESS")

required_files = [
    PROCESSED /
        "working_boundaries/guwahati_wards.gpkg",

    PROCESSED /
        "03_01_hourly_weather.parquet",

    PROCESSED /
        "04_02_flood_processing_manifest.csv",

    HISTORICAL /
        "06_flood_recurrence/06_detection_recurrence.tif",

    DB / "09_spatial_features.parquet",

    DB / "09_predictor_stack.tif",

    EXPOSURE / "buildings.gpkg",

    LIVE / "63_live_status.json"
]

for path in required_files:

    record(
        path.name,
        "PASS" if path.exists() else "FAIL",
        "Available" if path.exists() else "Missing"
    )

quality = pd.DataFrame(checks)

quality.to_csv(
    REPORTS / "64_final_data_quality.csv",
    index=False
)

counts = quality.status.value_counts()

metadata = {
    "step": 64,
    "timestamp":
        datetime.now(timezone.utc).isoformat(),
    "passed": int(counts.get("PASS", 0)),
    "warnings": int(counts.get("WARN", 0)),
    "failed": int(counts.get("FAIL", 0)),
    "rainfall_band_verified": rainfall_verified,
    "updated_population_years": sorted({
        r["year"] for r in population_records
    }),
    "independent_flood_validation": False,
    "confirmed_flood_probability": False,
    "official_river_gauge_connected": False,
    "river_reach_verified": False,
    "scientific_adoption_hold_preserved": True,
    "outstanding": [
        "Lithology",
        "Geomorphology",
        "Official drainage infrastructure",
        "Official river gauge observations",
        "Independent flood validation",
        "Historical environmental harmonisation"
    ],
    "status": (
        "CORE_DATA_READY_FOR_EXPERIMENTAL_GEOAI"
        if counts.get("FAIL", 0) == 0
        else "CORE_DATA_REVIEW_REQUIRED"
    )
}

save_json(
    REPORTS / "64_final_data_metadata.json",
    metadata
)

print("\n" + "=" * 70)
print("STEP 64 | FINAL DATA QUALITY")
print(f"Passed checks : {metadata['passed']}")
print(f"Warnings      : {metadata['warnings']}")
print(f"Failed checks : {metadata['failed']}")
print(f"Status        : {metadata['status']}")
print("=" * 70)

for item in checks:

    if item["status"] != "PASS":

        print(
            f"[REVIEW] {item['check']}: "
            f"{item['detail']}"
        )

