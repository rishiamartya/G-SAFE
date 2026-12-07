import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta, timezone

import ee
import requests
import pandas as pd
import numpy as np
import geopandas as gpd

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

parser = argparse.ArgumentParser()
parser.add_argument("--watch", action="store_true")
parser.add_argument("--force", action="store_true")
args = parser.parse_args()

DEST = LIVE
DEST.mkdir(parents=True, exist_ok=True)

session = requests.Session()

def now():
    return datetime.now(timezone.utc)

def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, default=str)
    )
    temporary.replace(path)

def fetch(name, url, params, ttl=300):

    path = DEST / f"{name}_raw.json"

    if path.exists() and not args.force:

        age = time.time() - path.stat().st_mtime

        if age < ttl:

            print(f"[CACHE] {name}: {age:.0f}s old")
            return json.loads(path.read_text())

    for attempt in range(3):

        try:

            response = session.get(
                url,
                params=params,
                timeout=(20, 90)
            )

            response.raise_for_status()

            data = response.json()

            if data.get("error"):
                raise RuntimeError(str(data))

            save_json(path, data)

            return data

        except Exception:

            if attempt == 2:
                raise

            time.sleep(3 * (attempt + 1))


def refresh():

    print("\n" + "=" * 65)
    print("FLOODWATCH GUWAHATI")
    print("STEP 63 | LIVE SURVEILLANCE")
    print(now().isoformat())
    print("=" * 65)

    inventory = []
    failures = []

    def run(name, function):

        try:

            result = function()

            inventory.append({
                "dataset": name,
                "status": "AVAILABLE",
                "checked_at_utc": now().isoformat(),
                **result
            })

            print(f"[PASS] {name}")

        except Exception as error:

            failures.append({
                "dataset": name,
                "error": str(error)
            })

            print(f"[FAILED] {name}: {error}")

    # =================================================
    # 1. LIVE WEATHER AND FORECAST
    # =================================================

    def weather():

        data = fetch(
            "weather",
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": LATITUDE,
                "longitude": LONGITUDE,
                "timezone": TIMEZONE,
                "past_days": 7,
                "forecast_days": 7,
                "current": ",".join([
                    "temperature_2m",
                    "relative_humidity_2m",
                    "precipitation",
                    "rain",
                    "weather_code",
                    "surface_pressure",
                    "wind_speed_10m"
                ]),
                "hourly": ",".join([
                    "temperature_2m",
                    "relative_humidity_2m",
                    "precipitation",
                    "precipitation_probability",
                    "rain",
                    "surface_pressure",
                    "wind_speed_10m",
                    "soil_moisture_0_to_1cm",
                    "soil_moisture_1_to_3cm",
                    "soil_moisture_3_to_9cm"
                ])
            }
        )

        df = pd.DataFrame(data["hourly"])

        df["time"] = pd.to_datetime(
            df["time"]
        ).dt.tz_localize(TIMEZONE)

        current_time = pd.Timestamp.now(
            tz=TIMEZONE
        ).floor("h")

        df["period"] = np.where(
            df.time <= current_time,
            "recent_model_estimate",
            "forecast"
        )

        for hours in [3, 6, 12, 24, 48, 72, 168]:

            df[f"rainfall_{hours}h_mm"] = (
                df.precipitation.rolling(
                    hours,
                    min_periods=hours
                ).sum()
            )

        df.to_csv(
            DEST / "63_hourly_weather.csv",
            index=False
        )

        df.to_parquet(
            DEST / "63_hourly_weather.parquet",
            index=False
        )

        recent = df[df.time <= current_time]

        future = df[df.time > current_time]

        def rainfall_total(frame):

            values = frame.precipitation

            if values.empty or values.isna().any():
                return None

            return float(values.sum())

        summary = {
            "source": "Open-Meteo",
            "timezone": TIMEZONE,
            "current": data["current"],
            "current_units": data["current_units"],
            "recent_24h_rainfall_mm":
                rainfall_total(recent.tail(24)),
            "recent_72h_rainfall_mm":
                rainfall_total(recent.tail(72)),
            "recent_7d_rainfall_mm":
                rainfall_total(recent.tail(168)),
            "forecast_24h_rainfall_mm":
                rainfall_total(future.head(24)),
            "forecast_48h_rainfall_mm":
                rainfall_total(future.head(48)),
            "forecast_72h_rainfall_mm":
                rainfall_total(future.head(72)),
            "forecast_7d_rainfall_mm":
                rainfall_total(future.head(168)),
            "station_observation": False,
            "retrieved_at_utc": datetime.fromtimestamp(
                (DEST / "weather_raw.json").stat().st_mtime,
                tz=timezone.utc
            ).isoformat()
        }

        save_json(
            DEST / "63_weather_summary.json",
            summary
        )

        print(
            "Recent 24h rainfall:",
            summary["recent_24h_rainfall_mm"], "mm"
        )

        print(
            "Forecast 24h rainfall:",
            summary["forecast_24h_rainfall_mm"], "mm"
        )

        return {
            "records": len(df),
            "source": "Open-Meteo",
            "data_time": data["current"]["time"],
            "retrieved_at_utc": summary["retrieved_at_utc"]
        }

    # =================================================
    # 2. RIVER DISCHARGE
    # =================================================

    def discharge():

        # Approximate Brahmaputra river query location.
        # This is not an official river gauge.

        data = fetch(
            "river_discharge",
            "https://flood-api.open-meteo.com/v1/flood",
            {
                "latitude": 26.19,
                "longitude": 91.74,
                "daily": "river_discharge",
                "past_days": 30,
                "forecast_days": 7
            },
            ttl=3600
        )

        df = pd.DataFrame(data["daily"])

        df.to_csv(
            DEST / "63_river_discharge.csv",
            index=False
        )

        valid = df.river_discharge.dropna()

        if valid.empty:
            raise ValueError("No discharge estimates")

        summary = {
            "source": "Open-Meteo GloFAS",
            "requested_latitude": 26.19,
            "requested_longitude": 91.74,
            "returned_latitude": data.get("latitude"),
            "returned_longitude": data.get("longitude"),
            "units": "m3/s",
            "official_gauge": False,
            "river_reach_verified": False,
            "maximum_period_discharge":
                float(valid.max()),
            "retrieved_at_utc": datetime.fromtimestamp(
                (DEST / "river_discharge_raw.json").stat().st_mtime,
                tz=timezone.utc
            ).isoformat()
        }

        save_json(
            DEST / "63_river_summary.json",
            summary
        )

        print(
            "Maximum modelled discharge:",
            f"{valid.max():,.2f} m3/s"
        )

        return {
            "records": len(df),
            "source": "GloFAS",
            "retrieved_at_utc": summary["retrieved_at_utc"]
        }

    # =================================================
    # 3. EARTH ENGINE SATELLITE AVAILABILITY
    # =================================================

    def satellite_context():

        ee.Initialize(project=GEE_PROJECT)

        boundary = gpd.read_file(
            PROCESSED /
            "working_boundaries/guwahati_boundary.gpkg"
        ).to_crs(CRS_GEOGRAPHIC)

        xmin, ymin, xmax, ymax = boundary.total_bounds

        return ee.Geometry.Rectangle([
            xmin, ymin, xmax, ymax
        ])

    def sentinel():

        region = satellite_context()

        end = now()
        start = end - timedelta(days=30)

        collection = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(region)
            .filterDate(
                start.isoformat(),
                end.isoformat()
            )
            .filter(
                ee.Filter.eq(
                    "instrumentMode", "IW"
                )
            )
            .filter(
                ee.Filter.listContains(
                    "transmitterReceiverPolarisation",
                    "VV"
                )
            )
            .filter(
                ee.Filter.listContains(
                    "transmitterReceiverPolarisation",
                    "VH"
                )
            )
            .sort("system:time_start", False)
        )

        count = collection.size().getInfo()

        if count == 0:
            raise ValueError(
                "No matching Sentinel-1 scenes in 30 days"
            )

        properties = [
            "system:index",
            "system:time_start",
            "orbitProperties_pass",
            "relativeOrbitNumber_start",
            "platform_number"
        ]

        images = collection.toList(count)

        records = images.map(
            lambda image:
            ee.Image(image).toDictionary(properties)
        ).getInfo()

        df = pd.DataFrame(records)

        df["acquisition_time_utc"] = pd.to_datetime(
            df["system:time_start"],
            unit="ms",
            utc=True
        )

        df["age_hours"] = (
            pd.Timestamp.now(tz="UTC")
            - df.acquisition_time_utc
        ).dt.total_seconds() / 3600

        df.to_csv(
            DEST / "63_recent_sentinel1.csv",
            index=False
        )

        latest = df.iloc[0]

        summary = {
            "source": "Sentinel-1 GRD",
            "recent_scenes": count,
            "latest_acquisition_utc":
                latest.acquisition_time_utc.isoformat(),
            "latest_age_hours":
                float(latest.age_hours),
            "latest_image_id":
                latest["system:index"],
            "latest_orbit":
                latest["orbitProperties_pass"],
            "latest_relative_orbit":
                int(latest["relativeOrbitNumber_start"]),
            "flood_extent_generated": False
        }

        save_json(
            DEST / "63_sentinel1_summary.json",
            summary
        )

        print(
            "Latest Sentinel-1:",
            summary["latest_acquisition_utc"]
        )

        return {
            "records": count,
            "source": "Sentinel-1 GRD",
            "data_time":
                summary["latest_acquisition_utc"]
        }

    # =================================================
    # 4. RECENT SATELLITE RAINFALL
    # =================================================

    def satellite_rainfall():

        region = satellite_context()

        end = now()
        start = end - timedelta(days=7)

        collection = (
            ee.ImageCollection(
                "NASA/GPM_L3/IMERG_V07"
            )
            .filterDate(
                start.isoformat(),
                end.isoformat()
            )
            .filterBounds(region)
            .select("precipitation")
        )

        count = collection.size().getInfo()

        if count == 0:
            raise ValueError("No recent IMERG images")

        latest = ee.Date(
            collection.aggregate_max(
                "system:time_start"
            )
        )

        latest_ms = latest.millis().getInfo()

        latest_time = datetime.fromtimestamp(
            latest_ms / 1000,
            tz=timezone.utc
        )

        records = []

        for hours in tqdm(
            [3, 6, 12, 24, 48, 72],
            desc="Satellite rainfall windows"
        ):

            window_end = latest.advance(
                30, "minute"
            )

            subset = collection.filterDate(
                window_end.advance(
                    -hours, "hour"
                ),
                window_end
            )

            observed = subset.size().getInfo()

            expected = hours * 2

            if observed == 0:

                records.append({
                    "window_hours": hours,
                    "observed_intervals": 0,
                    "expected_intervals": expected,
                    "complete": False
                })

                continue

            total = subset.sum().multiply(0.5)

            stats = total.reduceRegion(
                reducer=ee.Reducer.mean().combine(
                    ee.Reducer.max(),
                    sharedInputs=True
                ),
                geometry=region,
                scale=11132,
                maxPixels=1000000
            ).getInfo()

            records.append({
                "window_hours": hours,
                "observed_intervals": observed,
                "expected_intervals": expected,
                "complete": observed == expected,
                "mean_rainfall_mm":
                    stats.get("precipitation_mean"),
                "maximum_rainfall_mm":
                    stats.get("precipitation_max"),
                "latest_interval_start_utc":
                    latest_time.isoformat()
            })

        pd.DataFrame(records).to_csv(
            DEST / "63_satellite_rainfall.csv",
            index=False
        )

        summary = {
            "source": "GPM IMERG V07",
            "available_images": count,
            "latest_interval_start_utc":
                latest_time.isoformat(),
            "age_hours":
                (now() - latest_time).total_seconds()/3600,
            "windows": records,
            "spatial_resolution_m": 11132
        }

        save_json(
            DEST / "63_satellite_rainfall_summary.json",
            summary
        )

        print(
            "Latest satellite rainfall:",
            latest_time.isoformat()
        )

        return {
            "records": count,
            "source": "GPM IMERG V07",
            "data_time": latest_time.isoformat()
        }

    # =================================================
    # 5. EXECUTION AND FRESHNESS REPORT
    # =================================================

    tasks = [
        ("weather", weather),
        ("river_discharge", discharge),
        ("sentinel1", sentinel),
        ("satellite_rainfall", satellite_rainfall)
    ]

    for name, function in tqdm(
        tasks,
        desc="Live data sources"
    ):

        print(f"\nSOURCE | {name}")

        run(name, function)

    pd.DataFrame(inventory).to_csv(
        REPORTS / "63_live_inventory.csv",
        index=False
    )

    pd.DataFrame(
        failures,
        columns=["dataset", "error"]
    ).to_csv(
        REPORTS / "63_live_failures.csv",
        index=False
    )

    metadata = {
        "step": 63,
        "last_refresh_utc": now().isoformat(),
        "refresh_interval_seconds": REFRESH_INTERVAL,
        "available_sources": len(inventory),
        "failed_sources": len(failures),
        "sources": inventory,
        "failures": failures,
        "confirmed_live_flood_extent": False,
        "official_river_gauge_connected": False,
        "status": (
            "LIVE_BACKEND_READY"
            if not failures
            else "PARTIAL"
        )
    }

    save_json(
        DEST / "63_live_status.json",
        metadata
    )

    save_json(
        REPORTS / "63_live_metadata.json",
        metadata
    )

    print("\n" + "=" * 65)
    print("STEP 63 | LIVE SURVEILLANCE")
    print(f"Available sources : {len(inventory)}/4")
    print(f"Failed sources    : {len(failures)}")
    print(f"Refresh interval  : {REFRESH_INTERVAL}s")
    print(f"Status            : {metadata['status']}")
    print(f"Outputs           : {DEST}")
    print("=" * 65)

    for failure in failures:
        print(f"[REVIEW] {failure}")


if __name__ == "__main__":

    try:

        while True:

            refresh()

            if not args.watch:
                break

            print(
                f"\nNext refresh in "
                f"{REFRESH_INTERVAL} seconds"
            )

            time.sleep(REFRESH_INTERVAL)

    except KeyboardInterrupt:

        print("\n[STOP] Live surveillance stopped.")

