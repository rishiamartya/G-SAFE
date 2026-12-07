import sys
import time
import json
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 60)
print("FLOODWATCH GUWAHATI")
print("STEP 03_01 | METEOROLOGICAL DATA CORRECTION")
print("=" * 60)

folder = RAW / "meteorological"
folder.mkdir(parents=True, exist_ok=True)

boundary = gpd.read_file(
    PROCESSED / "guwahati_boundary.geojson"
)

point = boundary.to_crs(
    CRS_PROJECTED
).geometry.union_all().centroid

point = gpd.GeoSeries(
    [point], crs=CRS_PROJECTED
).to_crs(4326).iloc[0]

lat, lon = point.y, point.x

groups = {
    "era5_land": [
        "temperature_2m",
        "relative_humidity_2m",
        "soil_moisture_0_to_7cm",
        "soil_moisture_7_to_28cm"
    ],
    "era5": [
        "precipitation",
        "surface_pressure",
        "wind_speed_10m",
        "et0_fao_evapotranspiration"
    ]
}

variables = [
    v for group in groups.values() for v in group
]

url = "https://archive-api.open-meteo.com/v1/archive"

cutoff = (
    pd.Timestamp.now(tz="Asia/Kolkata")
    .normalize().tz_localize(None)
    - pd.Timedelta(days=7)
)

session = requests.Session()
frames = []
failed = []

def valid(df, expected, columns):
    return (
        df is not None
        and "time" in df.columns
        and set(columns).issubset(df.columns)
        and pd.DatetimeIndex(df["time"]).equals(expected)
        and df[columns].notna().all().all()
    )

def download(year, start, end, model, columns):

    expected = pd.date_range(
        start,
        end + pd.Timedelta(hours=23),
        freq="h"
    )

    cache = folder / f"weather_{model}_{year}.csv"

    candidates = [cache]

    if model == "era5_land":
        candidates.append(folder / f"weather_{year}.csv")

    for path in candidates:
        if path.exists():
            df = pd.read_csv(path, parse_dates=["time"])

            if valid(df, expected, columns):
                print(f"[CACHE] {year} | {model}")
                return df[["time"] + columns]

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(columns),
        "models": model,
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "kmh"
    }

    for attempt in range(4):
        try:
            print(
                f"[DOWNLOAD] {year} | {model} | "
                f"Attempt {attempt + 1}"
            )

            r = session.get(
                url, params=params, timeout=180
            )
            r.raise_for_status()

            data = r.json()

            df = pd.DataFrame(data["hourly"])
            df["time"] = pd.to_datetime(df["time"])

            if not valid(df, expected, columns):
                print(df[columns].isna().sum())
                raise RuntimeError(
                    "Missing variables or timestamps"
                )

            df.to_csv(cache, index=False)

            metadata = {
                k: v for k, v in data.items()
                if k != "hourly"
            }

            metadata["requested_model"] = model

            (
                folder / f"weather_{model}_{year}_metadata.json"
            ).write_text(json.dumps(metadata, indent=2))

            print(f"[PASS] {year} | {model} | {len(df):,} hours")

            time.sleep(2)
            return df[["time"] + columns]

        except Exception as e:
            print(f"[RETRY] {e}")

            if attempt == 3:
                raise

            time.sleep(10 * (attempt + 1))

for year in tqdm(HISTORICAL_YEARS, desc="STEP 03_01 | Weather years", unit="year"):

    start = pd.Timestamp(f"{year}-01-01")
    end = min(pd.Timestamp(f"{year}-12-31"), cutoff)

    if end < start:
        continue

    try:
        annual = None

        for model, columns in groups.items():

            df = download(
                year, start, end, model, columns
            )

            if annual is None:
                annual = df
            else:
                annual = annual.merge(
                    df,
                    on="time",
                    how="inner",
                    validate="one_to_one"
                )

        frames.append(annual)

        print(f"[COMPLETE] {year}")

    except Exception as e:
        failed.append(year)
        print(f"[FAILED] {year}: {e}")

if failed:
    raise RuntimeError(f"Incomplete years: {failed}")

weather = (
    pd.concat(frames, ignore_index=True)
    .sort_values("time")
    .set_index("time")
    .asfreq("h")
)

missing = weather[variables].isna().sum()

missing.to_csv(
    REPORTS / "03_01_missing_values.csv"
)

if missing.sum() > 0:
    raise RuntimeError(
        f"Missing values remain:\n{missing}"
    )

if not np.isfinite(weather[variables]).all().all():
    raise RuntimeError("Non-finite meteorological values.")

if (weather["precipitation"] < 0).any():
    raise RuntimeError("Negative precipitation detected.")

for hours in [3, 6, 12, 24, 48, 72]:

    weather[f"rainfall_{hours}h_mm"] = (
        weather["precipitation"]
        .rolling(hours, min_periods=hours)
        .sum()
    )

for days in [7, 15, 30]:

    weather[f"antecedent_rainfall_{days}d_mm"] = (
        weather["precipitation"]
        .rolling(days * 24, min_periods=days * 24)
        .sum()
    )

daily = weather.resample("D").agg({
    "precipitation": "sum",
    "temperature_2m": "mean",
    "relative_humidity_2m": "mean",
    "surface_pressure": "mean",
    "wind_speed_10m": "max",
    "soil_moisture_0_to_7cm": "mean",
    "soil_moisture_7_to_28cm": "mean",
    "et0_fao_evapotranspiration": "sum"
})

weather.reset_index().to_parquet(
    PROCESSED / "03_01_hourly_weather.parquet",
    index=False
)

daily.to_csv(
    PROCESSED / "03_01_daily_weather.csv"
)

annual = daily.groupby(daily.index.year).agg({
    "precipitation": "sum",
    "temperature_2m": "mean",
    "relative_humidity_2m": "mean",
    "surface_pressure": "mean",
    "wind_speed_10m": "max",
    "soil_moisture_0_to_7cm": "mean",
    "soil_moisture_7_to_28cm": "mean",
    "et0_fao_evapotranspiration": "sum"
})

annual.index.name = "year"

annual["days_available"] = (
    daily.groupby(daily.index.year).size()
)

annual.to_csv(
    PROCESSED / "03_01_annual_weather.csv"
)

metadata = {
    "latitude": lat,
    "longitude": lon,
    "start": str(weather.index.min()),
    "end": str(weather.index.max()),
    "hourly_records": len(weather),
    "daily_records": len(daily),
    "timezone": "Asia/Kolkata",
    "variable_sources": groups,
    "wind_speed_unit": "km/h",
    "missing_values": int(missing.sum())
}

(REPORTS / "03_01_weather_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n[VALIDATION]")
print(f"Start: {weather.index.min()}")
print(f"End: {weather.index.max()}")
print(f"Hourly records: {len(weather):,}")
print(f"Daily records: {len(daily):,}")

print("\nMissing values:")
print(missing)

print("\nAnnual rainfall totals (mm):")
print(annual[["precipitation", "days_available"]])

print("\n[SAVED] 03_01_hourly_weather.parquet")
print("[SAVED] 03_01_daily_weather.csv")
print("[SAVED] 03_01_annual_weather.csv")
print("[SAVED] 03_01_weather_metadata.json")
print("[SAVED] 03_01_missing_values.csv")

print("=" * 60)
print("STEP 03_01 COMPLETED SUCCESSFULLY")
print("=" * 60)
