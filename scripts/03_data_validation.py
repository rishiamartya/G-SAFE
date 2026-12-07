
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from shapely import make_valid
from shapely.ops import unary_union
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 65)
print("FLOODWATCH GUWAHATI")
print("STEP 03 | CONSOLIDATED DATA VALIDATION")
print("=" * 65)

results = []


def check(name, condition, detail="", warning=False):
    status = "PASS" if condition else (
        "WARNING" if warning else "FAIL"
    )
    results.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })
    print(f"[{status}] {name}: {detail}", flush=True)


def polygon_only(geom):
    geom = make_valid(geom)

    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom

    if hasattr(geom, "geoms"):
        parts = [
            polygon_only(g)
            for g in geom.geoms
            if not g.is_empty
        ]
        return unary_union([
            g for g in parts if not g.is_empty
        ])

    return unary_union([])


# =====================================================
# 1. BOUNDARY CORRECTION
# =====================================================

print("\n01 | FINAL BOUNDARY CORRECTION")

wards = gpd.read_file(
    PROCESSED / "guwahati_wards.geojson"
).to_crs(CRS_PROJECTED)

wards.geometry = wards.geometry.map(polygon_only)

wards["ward_number"] = pd.to_numeric(
    wards["sourcewardcode"]
).astype(int)

wards = wards.sort_values(
    "ward_number"
).reset_index(drop=True)

wards["area_km2"] = wards.area / 1e6

municipal = polygon_only(wards.geometry.union_all())
extended = polygon_only(municipal.buffer(AOI_BUFFER_M))

check(
    "Ward identifiers",
    len(wards) == 60
    and set(wards["ward_number"]) == set(range(1, 61)),
    len(wards)
)

check(
    "Ward geometry validity",
    wards.is_valid.all() and not wards.is_empty.any()
)

check(
    "Municipal geometry validity",
    municipal.is_valid and not municipal.is_empty
)

check(
    "Extended geometry validity",
    extended.is_valid and extended.covers(municipal)
)

check(
    "Municipal area consistency",
    abs(municipal.area / 1e6 - 176.06) < 0.1,
    f"{municipal.area / 1e6:.6f} km2"
)

print(f"Extended AOI: {extended.area / 1e6:.6f} km2")

working = PROCESSED / "working_boundaries"
working.mkdir(parents=True, exist_ok=True)

layers = {
    "guwahati_wards": wards,
    "guwahati_boundary": gpd.GeoDataFrame(
        {"name": ["Guwahati Municipal Corporation"]},
        geometry=[municipal],
        crs=CRS_PROJECTED
    ),
    "guwahati_extended_aoi": gpd.GeoDataFrame(
        {"name": ["Extended AOI"]},
        geometry=[extended],
        crs=CRS_PROJECTED
    )
}

# Store canonical geometry in projected GeoPackage
# to avoid unnecessary coordinate transformations.

for name, frame in layers.items():

    path = working / f"{name}.gpkg"

    frame.to_file(
        path,
        layer=name,
        driver="GPKG",
        mode="w"
    )

    saved = gpd.read_file(path)

    check(
        f"Saved {name}",
        saved.is_valid.all()
        and not saved.is_empty.any()
        and len(saved) == len(frame),
        path.name
    )

print("Boundary source: 2022, provisionally adopted.")
print("Original boundary files preserved.")


# =====================================================
# 2. HISTORICAL WEATHER DATABASE
# =====================================================

print("\n02 | HISTORICAL WEATHER VALIDATION")

hourly = pd.read_parquet(
    PROCESSED / "03_01_hourly_weather.parquet"
)

daily = pd.read_csv(
    PROCESSED / "03_01_daily_weather.csv"
)

annual = pd.read_csv(
    PROCESSED / "03_01_annual_weather.csv"
)

print(f"Hourly records: {len(hourly):,}")
print(f"Daily records : {len(daily):,}")
print(f"Annual records: {len(annual):,}")

print("Hourly columns:", hourly.columns.tolist())

variables = [
    "temperature_2m",
    "relative_humidity_2m",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "et0_fao_evapotranspiration"
]

weather_stats = []

for col in variables:

    if col not in hourly.columns:
        check(f"Weather variable {col}", False, "Missing")
        continue

    values = pd.to_numeric(hourly[col], errors="coerce")
    finite = np.isfinite(values.to_numpy(dtype=float))
    missing = int((~finite).sum())

    check(
        f"Weather variable {col}",
        missing == 0,
        f"{missing} missing/nonfinite values"
    )

    weather_stats.append({
        "variable": col,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "missing": missing
    })

    if col in [
        "precipitation",
        "wind_speed_10m",
        "et0_fao_evapotranspiration"
    ]:
        check(
            f"{col} nonnegative",
            bool((values >= 0).all())
        )

    if col == "relative_humidity_2m":
        check(
            "Humidity range",
            bool(values.between(0, 100).all())
        )

    if col.startswith("soil_moisture"):
        check(
            f"{col} physical range",
            bool(values.between(0, 1).all())
        )

# Identify actual timestamp field.

time_col = next(
    (
        col for col in hourly.columns
        if col.lower() in [
            "time", "datetime", "timestamp",
            "date", "datetime_ist", "time_ist",
            "timestamp_ist"
        ]
    ),
    None
)

if time_col is not None:
    timestamps = pd.DatetimeIndex(
        pd.to_datetime(hourly[time_col], errors="coerce")
    )
elif isinstance(hourly.index, pd.DatetimeIndex):
    timestamps = hourly.index
else:
    timestamps = None

if timestamps is not None:

    check(
        "Valid hourly timestamps",
        not timestamps.isna().any()
    )

    check(
        "Unique hourly timestamps",
        not timestamps.duplicated().any()
    )

    sorted_time = timestamps.sort_values()

    intervals = sorted_time.to_series().diff().dropna()

    check(
        "Continuous hourly coverage",
        bool((intervals == pd.Timedelta(hours=1)).all())
    )

    check(
        "Historical year coverage",
        set(sorted_time.year) == set(range(2017, 2027)),
        f"{sorted_time.min()} to {sorted_time.max()}"
    )

    if "precipitation" in hourly.columns:

        rainfall = pd.DataFrame({
            "year": timestamps.year,
            "rainfall_mm": hourly["precipitation"].to_numpy()
        })

        annual_check = rainfall.groupby(
            "year", as_index=False
        )["rainfall_mm"].sum()

        print("\nRecomputed annual rainfall:")
        print(annual_check.to_string(index=False))

        annual_check.to_csv(
            REPORTS / "03_recomputed_annual_rainfall.csv",
            index=False
        )

else:
    check(
        "Hourly timestamp identification",
        False,
        "Timestamp field requires inspection"
    )

check(
    "Annual weather records",
    len(annual) == 10,
    len(annual)
)

pd.DataFrame(weather_stats).to_csv(
    REPORTS / "03_weather_statistics.csv",
    index=False
)


# =====================================================
# 3. SPATIAL RAINFALL RASTERS
# =====================================================

print("\n03 | SPATIAL RAINFALL VALIDATION")

rainfall_dir = RAW / "spatial_rainfall"

rasters = sorted(
    p for p in rainfall_dir.rglob("*")
    if p.suffix.lower() in (".tif", ".tiff")
)

check(
    "Spatial rainfall raster count",
    len(rasters) == 21,
    f"{len(rasters)}/21"
)

raster_stats = []

for path in tqdm(
    rasters,
    desc="Validating rainfall rasters",
    unit="raster"
):

    try:
        with rasterio.open(path) as src:

            valid_raster = (
                src.crs is not None
                and src.width > 0
                and src.height > 0
                and src.count > 0
            )

            for band in range(1, src.count + 1):

                arr = src.read(band, masked=True)
                values = arr.compressed()
                values = values[np.isfinite(values)]

                valid_count = len(values)
                total_count = arr.size

                valid_raster &= valid_count > 0

                raster_stats.append({
                    "file": path.name,
                    "band": band,
                    "description": src.descriptions[band - 1],
                    "crs": str(src.crs),
                    "resolution_x": src.res[0],
                    "resolution_y": src.res[1],
                    "width": src.width,
                    "height": src.height,
                    "valid_pixels": valid_count,
                    "valid_percent": (
                        100 * valid_count / total_count
                    ),
                    "minimum": (
                        float(values.min())
                        if valid_count else None
                    ),
                    "maximum": (
                        float(values.max())
                        if valid_count else None
                    ),
                    "mean": (
                        float(values.mean())
                        if valid_count else None
                    )
                })

                if valid_count and values.min() < -1e-6:
                    valid_raster = False

            check(
                path.name,
                valid_raster,
                f"{src.count} bands | "
                f"{src.width}x{src.height} | "
                f"{src.crs}"
            )

    except Exception as error:
        check(path.name, False, str(error))

pd.DataFrame(raster_stats).to_csv(
    REPORTS / "03_spatial_rainfall_statistics.csv",
    index=False
)


# =====================================================
# 4. CONSOLIDATED REPORT
# =====================================================

passed = sum(r["status"] == "PASS" for r in results)
failed = sum(r["status"] == "FAIL" for r in results)
warnings = sum(r["status"] == "WARNING" for r in results)

report = {
    "step": "03",
    "timestamp": datetime.now().astimezone().isoformat(),
    "passed": passed,
    "failed": failed,
    "warnings": warnings,
    "status": "PASS" if failed == 0 else "HOLD",
    "boundary_source_year": 2022,
    "boundary_officially_verified": False,
    "boundary_adoption": "provisional",
    "canonical_boundary_directory": str(working),
    "municipal_area_km2": municipal.area / 1e6,
    "extended_area_km2": extended.area / 1e6,
    "hourly_weather_records": len(hourly),
    "daily_weather_records": len(daily),
    "rainfall_rasters": len(rasters),
    "checks": results
}

path = REPORTS / "03_data_validation.json"

path.write_text(
    json.dumps(report, indent=2, default=str)
)

print("\n" + "=" * 65)
print(f"Passed   : {passed}")
print(f"Failed   : {failed}")
print(f"Warnings : {warnings}")
print(f"Status   : {report['status']}")
print(f"Report   : {path}")
print("=" * 65)

sys.exit(1 if failed else 0)
