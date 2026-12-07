import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.features import rasterize
from rasterio.transform import xy, rowcol
from pyproj import Transformer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RAW, PROCESSED, HISTORICAL, LIVE, REPORTS

START = time.time()
YEARS = range(2017, 2027)

OUT = PROCESSED / "scenario_intelligence"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 78)
print("STEP 83-85 | HISTORICAL SCENARIO INTELLIGENCE")
print("=" * 78)

# 01 | SCIENTIFIC AND EXPOSURE QUALITY GATES

exposure = json.loads(
    (REPORTS / "82_integrated_exposure_metadata.json").read_text()
)

assert exposure["status"] == "EXPERIMENTAL_EXPOSURE_DATABASE_READY", (
    "Steps 80-82 require quality review before continuing."
)

assert exposure["scientific_adoption_hold_preserved"]
assert not exposure["operational_flood_model_approved"]

wards = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_wards.gpkg"
).to_crs(32646)

wards = wards[["ward_number", "geometry"]].copy()
wards["ward_number"] = wards.ward_number.astype(int)

assert len(wards) == 60

weather = pd.read_parquet(
    PROCESSED / "03_01_hourly_weather.parquet"
)

weather["time"] = pd.to_datetime(weather.time)

if weather.time.dt.tz is None:
    weather["time"] = weather.time.dt.tz_localize(
        "Asia/Kolkata"
    )
else:
    weather["time"] = weather.time.dt.tz_convert(
        "Asia/Kolkata"
    )

weather = weather.sort_values("time").reset_index(drop=True)

assert not weather.time.duplicated().any()

print("\n01 | INPUT DATABASE VERIFIED")
print("Wards:", len(wards))
print("Hourly weather records:", len(weather))
print("Exposure quality gate: PASS")

# 02 | HISTORICAL RAINFALL THRESHOLDS

print("\n02 | HISTORICAL RAINFALL CLIMATOLOGY")

windows = [3, 6, 12, 24, 48, 72]

monsoon = weather[
    weather.time.dt.month.isin([6, 7, 8, 9])
].copy()

threshold_records = []
reference = {}

for hours in windows:

    column = f"rainfall_{hours}h_mm"

    assert column in weather.columns

    values = monsoon[column].dropna().to_numpy(float)

    values = values[
        np.isfinite(values) & (values >= 0)
    ]

    wet = values[values > 0]

    assert len(wet) > 0

    reference[hours] = np.sort(wet)

    q = np.quantile(
        wet, [0.50, 0.75, 0.90, 0.95, 0.99]
    )

    threshold_records.append({
        "duration_hours": hours,
        "valid_windows": len(values),
        "wet_windows": len(wet),
        "median_mm": q[0],
        "p75_mm": q[1],
        "p90_mm": q[2],
        "p95_mm": q[3],
        "p99_mm": q[4],
        "historical_maximum_mm": wet.max()
    })

thresholds = pd.DataFrame(threshold_records)

thresholds.to_csv(
    REPORTS / "83_rainfall_thresholds.csv",
    index=False
)

print(thresholds.round(2).to_string(index=False))

def percentile(value, hours):

    if not np.isfinite(value) or value < 0:
        return np.nan

    if value == 0:
        return 0.0

    ref = reference[hours]

    return float(
        np.searchsorted(ref, value, side="right")
        / len(ref) * 100
    )

def severity(p):

    if not np.isfinite(p):
        return "Unavailable"

    if p == 0:
        return "Dry"

    if p < 75:
        return "Below upper quartile"

    if p < 90:
        return "Elevated"

    if p < 95:
        return "High"

    if p < 99:
        return "Very High"

    return "Extreme relative rainfall"

# 03 | ANNUAL HISTORICAL SCENARIO REPLAY

print("\n03 | ANNUAL HISTORICAL SCENARIOS")

annual_records = []
ward_records = []
scenario_catalogue = []

ARCHIVE = HISTORICAL / "05_02_candidate_archive"

def population_centres(year):

    path = (
        RAW / "supplementary" /
        f"worldpop_r2025a_{year}.tif"
    )

    with rasterio.open(path) as src:

        values = src.read(1).astype(float)

        w = wards.to_crs(src.crs)

        ward_ids = rasterize(
            list(zip(w.geometry, w.ward_number)),
            out_shape=src.shape,
            transform=src.transform,
            fill=0,
            dtype="uint8"
        )

        valid = (
            np.isfinite(values) &
            (values >= 0) &
            (ward_ids > 0)
        )

        if src.nodata is not None:
            valid &= values != src.nodata

        rr, cc = np.where(valid)

        x, y = xy(
            src.transform, rr, cc, offset="center"
        )

        return {
            "x": np.asarray(x),
            "y": np.asarray(y),
            "population": values[rr, cc],
            "ward": ward_ids[rr, cc],
            "crs": src.crs
        }

def sample_population(pop, array, transform, crs):

    x, y = Transformer.from_crs(
        pop["crs"], crs, always_xy=True
    ).transform(pop["x"], pop["y"])

    rr, cc = rowcol(transform, x, y)

    rr = np.asarray(rr, dtype=int)
    cc = np.asarray(cc, dtype=int)

    valid = (
        (rr >= 0) & (rr < array.shape[0]) &
        (cc >= 0) & (cc < array.shape[1])
    )

    result = np.zeros(len(rr), dtype=array.dtype)

    result[valid] = array[rr[valid], cc[valid]]

    return result

current_pop = population_centres(2026)

for year in tqdm(YEARS, desc="Annual scenario replay"):

    path = ARCHIVE / f"05_02_annual_union_{year}.tif"

    assert path.exists(), path

    with rasterio.open(path) as src:

        assert src.crs.to_epsg() == 32646
        assert src.count == 3

        observed = src.read(1) == 1
        mappable = src.read(2) == 1
        detected = src.read(3) == 1

        transform = src.transform
        crs = src.crs

        ward_grid = rasterize(
            list(zip(wards.geometry, wards.ward_number)),
            out_shape=src.shape,
            transform=transform,
            fill=0,
            dtype="uint8"
        )

        pixel_km2 = abs(
            transform.a * transform.e -
            transform.b * transform.d
        ) / 1e6

    assert not np.any(detected & ~mappable)
    assert not np.any(mappable & ~observed)

    city = ward_grid > 0

    historical_pop = population_centres(year)

    hp_detected = sample_population(
        historical_pop, detected, transform, crs
    )

    hp_mappable = sample_population(
        historical_pop, mappable, transform, crs
    )

    cp_detected = sample_population(
        current_pop, detected, transform, crs
    )

    cp_mappable = sample_population(
        current_pop, mappable, transform, crs
    )

    for number in range(1, 61):

        mask = ward_grid == number

        hp = historical_pop["ward"] == number
        cp = current_pop["ward"] == number

        ward_records.append({
            "year": year,
            "ward_number": number,
            "municipal_area_km2": mask.sum() * pixel_km2,
            "radar_observed_area_km2":
                (mask & observed).sum() * pixel_km2,
            "mappable_area_km2":
                (mask & mappable).sum() * pixel_km2,
            "candidate_union_area_km2":
                (mask & detected).sum() * pixel_km2,
            "historical_population":
                historical_pop["population"][hp].sum(),
            "historical_population_overlap":
                historical_pop["population"][
                    hp & hp_detected
                ].sum(),
            "historical_population_mappable":
                historical_pop["population"][
                    hp & hp_mappable
                ].sum(),
            "population_2026":
                current_pop["population"][cp].sum(),
            "population_2026_scenario_overlap":
                current_pop["population"][
                    cp & cp_detected
                ].sum(),
            "population_2026_mappable":
                current_pop["population"][
                    cp & cp_mappable
                ].sum()
        })

    annual_records.append({
        "year": year,
        "candidate_union_area_km2":
            (city & detected).sum() * pixel_km2,
        "mappable_area_km2":
            (city & mappable).sum() * pixel_km2,
        "historical_population_overlap":
            historical_pop["population"][hp_detected].sum(),
        "population_2026_scenario_overlap":
            current_pop["population"][cp_detected].sum()
    })

    scenario_catalogue.append({
        "scenario_id": f"ANNUAL_{year}",
        "year": year,
        "scenario_type": "Historical monsoon candidate union",
        "raster_path": str(path),
        "detection_band": 3,
        "mappable_band": 2,
        "confirmed_flood_extent": False,
        "simultaneous_inundation": False,
        "forecast": False
    })

annual = pd.DataFrame(annual_records)
ward_annual = pd.DataFrame(ward_records)

assert len(annual) == 10
assert len(ward_annual) == 600

ward_annual["candidate_mappable_pct"] = np.divide(
    ward_annual.candidate_union_area_km2,
    ward_annual.mappable_area_km2,
    out=np.full(len(ward_annual), np.nan),
    where=ward_annual.mappable_area_km2 > 0
) * 100

annual.to_csv(
    REPORTS / "84_annual_scenario_summary.csv",
    index=False
)

ward_annual.to_csv(
    REPORTS / "84_annual_ward_scenarios.csv",
    index=False
)

print(annual.round(3).to_string(index=False))

# 04 | ACQUISITION-LEVEL HISTORICAL EVENT REPLAY

print("\n04 | ACQUISITION-LEVEL EVENT REPLAY")

manifest = pd.read_csv(
    PROCESSED / "04_02_flood_processing_manifest.csv"
)


events = manifest.copy()

assert "acquisition_id" in events.columns
assert events.acquisition_id.is_unique
assert len(events) == 279

print("Manifest columns:", events.columns.tolist())

dates = pd.Series(
    pd.NaT,
    index=events.index,
    dtype="datetime64[ns, UTC]"
)

# Prefer dates recorded directly in the manifest.
if "date_utc" in events.columns:
    dates = pd.to_datetime(
        events["date_utc"],
        utc=True,
        errors="coerce"
    )

# Recover missing dates from the prepared acquisition table.
prepared_path = PROCESSED / "04_02_prepared_acquisitions.csv"

if dates.isna().any() and prepared_path.exists():

    prepared = pd.read_csv(prepared_path)

    if {"acquisition_id", "date_utc"}.issubset(prepared.columns):

        lookup = prepared[
            ["acquisition_id", "date_utc"]
        ].drop_duplicates()

        assert lookup.acquisition_id.is_unique

        lookup = lookup.set_index("acquisition_id")["date_utc"]

        recovered = pd.to_datetime(
            events.acquisition_id.map(lookup),
            utc=True,
            errors="coerce"
        )

        dates = dates.fillna(recovered)

# Final fallback: extract explicit calendar dates
# embedded in existing acquisition identifiers.
if dates.isna().any():

    ids = events.acquisition_id.astype(str)

    extracted = ids.str.extract(
        r"(?<![0-9])((?:19|20)[0-9]{2}[-_]?[0-9]{2}[-_]?[0-9]{2})(?![0-9])",
        expand=False
    )

    extracted = extracted.str.replace(
        r"[-_]", "", regex=True
    )

    recovered = pd.to_datetime(
        extracted,
        format="%Y%m%d",
        utc=True,
        errors="coerce"
    )

    dates = dates.fillna(recovered)

assert dates.notna().all(), (
    "Unresolved acquisition dates: " +
    str(events.loc[dates.isna(), "acquisition_id"].tolist())
)

assert (dates.dt.year == events.year.astype(int)).all()
assert dates.dt.month.isin([6, 7, 8, 9]).all()

events["date_utc"] = dates

print("Verified acquisition dates:", dates.notna().sum())
print("Earliest acquisition:", dates.min())
print("Latest acquisition:", dates.max())

events["date_ist"] = events.date_utc.dt.tz_convert(
    "Asia/Kolkata"
)

# Acquisition inventory contains orbit-date information.
# Rainfall is matched to the previous completed UTC day,
# avoiding assumptions about exact satellite overpass time.

events["weather_cutoff"] = (
    events.date_utc.dt.floor("D") -
    pd.Timedelta(hours=1)
).dt.tz_convert("Asia/Kolkata")

weather_index = weather.set_index("time")

event_records = []

for event in tqdm(
    events.itertuples(index=False),
    total=len(events),
    desc="Historical event catalogue"
):

    path = (
        HISTORICAL / "05_01_pilot-v1" /
        str(event.year) /
        f"{event.acquisition_id}.tif"
    )

    assert path.exists(), path

    with rasterio.open(path) as src:

        assert src.count == 5

        mappable = src.read(2) == 1
        nominal = src.read(4) == 1

        assert not np.any(nominal & ~mappable)

        municipal = rasterize(
            [(g, 1) for g in wards.geometry],
            out_shape=src.shape,
            transform=src.transform,
            fill=0,
            dtype="uint8"
        ) == 1

        pixel_km2 = abs(
            src.transform.a * src.transform.e -
            src.transform.b * src.transform.d
        ) / 1e6

        overlap = sample_population(
            current_pop, nominal,
            src.transform, src.crs
        )

        pop_mappable = sample_population(
            current_pop, mappable,
            src.transform, src.crs
        )

    mapped_area = (
        nominal & municipal
    ).sum() * pixel_km2

    usable_area = (
        mappable & municipal
    ).sum() * pixel_km2

    record = {
        "acquisition_id": event.acquisition_id,
        "year": event.year,
        "date_utc": event.date_utc.isoformat(),
        "date_ist": event.date_ist.isoformat(),
        "rainfall_cutoff_ist":
            event.weather_cutoff.isoformat(),
        "candidate_detection_area_km2": mapped_area,
        "mappable_area_km2": usable_area,
        "candidate_mappable_pct": (
            mapped_area / usable_area * 100
            if usable_area > 0 else np.nan
        ),
        "population_2026_scenario_overlap":
            current_pop["population"][overlap].sum(),
        "population_2026_mappable":
            current_pop["population"][pop_mappable].sum(),
        "raster_path": str(path)
    }

    for hours in windows:

        column = f"rainfall_{hours}h_mm"

        value = (
            float(weather_index.at[
                event.weather_cutoff, column
            ])
            if event.weather_cutoff in weather_index.index
            else np.nan
        )

        record[column] = value

        record[f"rainfall_{hours}h_percentile"] = (
            percentile(value, hours)
        )

    event_records.append(record)

event_catalogue = pd.DataFrame(event_records)

assert len(event_catalogue) == 279

event_catalogue = event_catalogue.sort_values(
    "candidate_detection_area_km2",
    ascending=False
)

event_catalogue.to_csv(
    REPORTS / "84_historical_event_catalogue.csv",
    index=False
)

event_catalogue.to_parquet(
    OUT / "84_historical_event_catalogue.parquet",
    index=False
)

print("\nLargest mapped candidate footprints:")

print(event_catalogue[[
    "date_utc",
    "candidate_detection_area_km2",
    "mappable_area_km2",
    "population_2026_scenario_overlap"
]].head(10).round(3).to_string(index=False))

# 05 | LIVE RAINFALL CONTEXT

print("\n05 | LIVE RAINFALL INTELLIGENCE")

live = pd.read_csv(
    LIVE / "63_hourly_weather.csv"
)

live["time"] = pd.to_datetime(
    live.time, utc=True
).dt.tz_convert("Asia/Kolkata")

live = live.sort_values("time").set_index("time")

assert not live.index.duplicated().any()

now = pd.Timestamp.now(tz="Asia/Kolkata")
cutoff = now.floor("h")

def complete_window(start, hours):

    expected = pd.date_range(
        start=start,
        periods=hours,
        freq="h"
    )

    values = pd.to_numeric(
        live.precipitation.reindex(expected),
        errors="coerce"
    )

    valid = (
        values.notna() &
        np.isfinite(values) &
        (values >= 0)
    )

    if valid.sum() != hours:
        return np.nan, int(valid.sum())

    return float(values.sum()), hours

live_records = []

for hours in windows:

    for period in ["Recent", "Forecast"]:

        start = (
            cutoff - pd.Timedelta(hours=hours)
            if period == "Recent"
            else cutoff + pd.Timedelta(hours=1)
        )

        total, valid_hours = complete_window(
            start, hours
        )

        p = percentile(total, hours)

        live_records.append({
            "period": period,
            "duration_hours": hours,
            "window_start_ist": start.isoformat(),
            "rainfall_mm": total,
            "valid_hours": valid_hours,
            "complete_window": valid_hours == hours,
            "historical_wet_window_percentile": p,
            "relative_rainfall_severity": severity(p),
            "source": "Open-Meteo model estimates"
        })

live_context = pd.DataFrame(live_records)

live_context.to_csv(
    LIVE / "85_live_rainfall_context.csv",
    index=False
)

print(live_context[[
    "period",
    "duration_hours",
    "rainfall_mm",
    "complete_window",
    "relative_rainfall_severity"
]].round(2).to_string(index=False))

# 06 | SCENARIO CATALOGUE AND DASHBOARD DATABASE

print("\n06 | DASHBOARD SCENARIO DATABASE")

pd.DataFrame(scenario_catalogue).to_csv(
    OUT / "85_annual_scenario_catalogue.csv",
    index=False
)

ward_annual.to_parquet(
    OUT / "85_annual_ward_scenarios.parquet",
    index=False
)

annual.to_parquet(
    OUT / "85_annual_scenarios.parquet",
    index=False
)

thresholds.to_parquet(
    OUT / "85_rainfall_climatology.parquet",
    index=False
)

# 07 | FINAL SCIENTIFIC METADATA

metadata = {
    "step": "83-85",
    "annual_scenarios": len(annual),
    "annual_ward_records": len(ward_annual),
    "acquisition_scenarios": len(event_catalogue),
    "rainfall_windows_hours": windows,
    "rainfall_reference_period": "2017-2026 monsoon",
    "rainfall_reference_distribution": "Positive rolling totals",
    "rainfall_percentiles_are_return_periods": False,
    "rainfall_severity_is_flood_warning": False,
    "weather_event_matching": "Previous completed UTC day",
    "exact_overpass_rainfall_matching": False,
    "population_source": "WorldPop R2025A",
    "population_overlap_method": "Native cell centre sampling",
    "annual_union_is_simultaneous_flood_extent": False,
    "scenario_method": "Historical candidate detection replay",
    "hydraulic_simulation_completed": False,
    "water_depth_estimated": False,
    "rainfall_to_flood_extent_model_trained": False,
    "live_rainfall_snapshot_only": True,
    "live_rainfall_refresh_integrated": False,
    "historical_road_scenario_overlap_completed": False,
    "confirmed_flood_probability": False,
    "independent_flood_validation": False,
    "operational_flood_model_approved": False,
    "scientific_adoption_hold_preserved": True,
    "synthetic_data_created": False,
    "new_downloads": False,
    "elapsed_seconds": time.time() - START,
    "status": "EXPERIMENTAL_SCENARIO_BACKEND_READY"
}

(REPORTS / "85_scenario_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 78)
print("STEP 83-85 | SCENARIO INTELLIGENCE COMPLETE")
print("Annual scenarios:", len(annual))
print("Acquisition scenarios:", len(event_catalogue))
print("Annual ward records:", len(ward_annual))
print("Rainfall durations:", len(windows))
print("Live rainfall context records:", len(live_context))
print("Synthetic data created: NO")
print("Hydraulic flood simulation claimed: NO")
print("New downloads: NO")
print("Scientific adoption hold preserved: YES")
print("Elapsed seconds:", round(time.time()-START, 2))
print("Status:", metadata["status"])
print("Outputs:", OUT)
print("=" * 78)
