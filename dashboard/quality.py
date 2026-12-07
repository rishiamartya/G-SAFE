from datetime import datetime, timezone
import json

import pandas as pd
import numpy as np
import streamlit as st

from config import LIVE, REPORTS, PROCESSED

NEWS = PROCESSED / "news_intelligence"


def read_json(path):

    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def age_hours(value):

    try:

        t = pd.to_datetime(
            value, utc=True, errors="raise"
        )

        age = (
            pd.Timestamp.now(tz="UTC") - t
        ).total_seconds()/3600

        return max(0, age)

    except Exception:
        return None


def retrieval_timestamp(data):

    for key in [
        "retrieved_utc",
        "retrieved_at_utc",
        "retrieved_at",
        "retrieval_time_utc",
        "retrieval_timestamp_utc",
        "generated_utc",
        "updated_utc"
    ]:

        value = data.get(key)

        if value:
            return value

    return None


def source_inventory():

    sources = [
        (
            "Weather",
            LIVE / "63_weather_summary.json",
            1
        ),
        (
            "Sentinel-1 inventory",
            LIVE / "63_sentinel1_summary.json",
            2
        ),
        (
            "IMERG rainfall",
            LIVE / "63_satellite_rainfall_summary.json",
            2
        ),
        (
            "News discovery",
            NEWS / "96_news_refresh_status.json",
            2
        )
    ]

    rows = []

    for label, path, threshold in sources:

        data = read_json(path)
        timestamp = retrieval_timestamp(data)
        age = age_hours(timestamp)

        status = str(
            data.get("status", "")
        ).upper()

        if not data:
            quality = "Unavailable"

        elif "FAIL" in status:
            quality = "Retrieval failed"

        elif "PARTIAL" in status:
            quality = "Partial retrieval"

        elif age is None:
            quality = "Timestamp unresolved"

        elif age > threshold:
            quality = "Stale retrieval"

        else:
            quality = "Recently retrieved"

        rows.append({
            "Source": label,
            "Retrieval timestamp": timestamp or "Unavailable",
            "Retrieval age (h)": (
                round(age, 2) if age is not None else None
            ),
            "Retrieval quality": quality
        })

    return pd.DataFrame(rows)


def weather_context():

    path = LIVE / "63_hourly_weather.parquet"

    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()

    df = pd.read_parquet(path)

    if not {
        "time", "period", "precipitation"
    }.issubset(df.columns):

        return pd.DataFrame(), pd.DataFrame()

    df["time"] = pd.to_datetime(
        df.time, utc=True, errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

    df = df.dropna(subset=["time"])

    cutoff = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).floor("h")

    rows = []

    for period in [
        "recent_model_estimate",
        "forecast"
    ]:

        part = df[df.period.eq(period)]

        values = pd.to_numeric(
            part.set_index("time").precipitation,
            errors="coerce"
        )

        values = values[
            ~values.index.duplicated(keep=False)
        ]

        values = values.where(
            np.isfinite(values) & values.ge(0)
        )

        for hours in [3, 6, 12, 24, 48, 72, 168]:

            start = (
                cutoff + pd.Timedelta(hours=1)
                if period == "forecast"
                else cutoff - pd.Timedelta(hours=hours-1)
            )

            expected = pd.date_range(
                start=start,
                periods=hours,
                freq="h"
            )

            window = values.reindex(expected)

            complete = bool(window.notna().all())

            rows.append({
                "period": period,
                "duration_hours": hours,
                "rainfall_mm": (
                    round(float(window.sum()), 3)
                    if complete else None
                ),
                "valid_hours": int(window.notna().sum()),
                "complete_window": complete,
                "start_ist": str(expected[0]),
                "end_ist": str(expected[-1])
            })

    recent = df[
        df.period.eq("recent_model_estimate")
        & df.time.le(cutoff)
    ].sort_values("time").tail(1)

    return pd.DataFrame(rows), recent


def render_quality():

    st.subheader("Source retrieval quality")

    st.dataframe(
        source_inventory(),
        width="stretch",
        hide_index=True
    )

    status = read_json(
        LIVE / "96_refresh_status.json"
    )

    st.caption(
        "Refresh process: "
        + str(status.get("status", "Unavailable"))
        + " · Last completed attempt: "
        + str(status.get("finished_utc", "Unavailable"))
    )

    st.caption(
        "Retrieval freshness does not establish observation "
        "freshness, spatial coverage or scientific validity."
    )
