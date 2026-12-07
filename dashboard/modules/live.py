from pathlib import Path
from datetime import datetime
import subprocess
import sys

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from config import ROOT, LIVE, REPORTS
from dashboard.data import load_table, metadata
from dashboard.components import heading, show_table
from dashboard.theme import style_chart

DURATIONS = [3, 6, 12, 24, 48, 72]


def value(x, suffix="", digits=1):

    try:
        x = float(x)
        return (
            f"{x:,.{digits}f}{suffix}"
            if np.isfinite(x) else "Unavailable"
        )
    except (ValueError, TypeError):
        return "Unavailable"


def rainfall_context(df, now):

    thresholds = load_table(
        REPORTS / "83_rainfall_thresholds.csv"
    )

    records = []

    for period in ["Recent", "Forecast"]:

        for h in DURATIONS:

            if period == "Recent":
                start = now - pd.Timedelta(hours=h-1)
                end = now
            else:
                start = now + pd.Timedelta(hours=1)
                end = now + pd.Timedelta(hours=h)

            expected = pd.date_range(
                start, end, freq="h"
            )

            rain = (
                df.loc[
                    df.period.eq(
                        "recent_model_estimate"
                        if period == "Recent"
                        else "forecast"
                    )
                ].set_index("time")["precipitation"]
                .reindex(expected)
            )

            rain = pd.to_numeric(
                rain, errors="coerce"
            )

            rain = rain.where(rain >= 0)

            complete = (
                len(rain) == h
                and rain.notna().all()
            )

            total = (
                float(rain.sum())
                if complete else np.nan
            )

            row = {
                "Period": period,
                "Duration (h)": h,
                "Rainfall (mm)": total,
                "Valid hours": int(rain.notna().sum()),
                "Complete window": bool(complete),
                "Window end (IST)": str(end),
                "Historical context": "Unavailable"
            }

            if (
                complete
                and "duration_hours" in thresholds
            ):

                t = thresholds[
                    thresholds.duration_hours.eq(h)
                ]

                if not t.empty:

                    t = t.iloc[0]

                    if total == 0:
                        severity = "No rainfall"

                    elif total >= t["p99_mm"]:
                        severity = "At or above P99"

                    elif total >= t["p95_mm"]:
                        severity = "P95–P99"

                    elif total >= t["p90_mm"]:
                        severity = "P90–P95"

                    else:
                        severity = "Below P90"

                    row["Historical context"] = severity

                    for p in [90, 95, 99]:
                        row[f"P{p} (mm)"] = t[
                            f"p{p}_mm"
                        ]

            records.append(row)

    return pd.DataFrame(records)


def refresh_backend():

    script = ROOT / "scripts/96_refresh_service.py"

    if not script.exists():
        st.error("Live backend script unavailable.")
        return

    with st.spinner("Refreshing authentic data sources..."):

        try:

            result = subprocess.run(
                [sys.executable, str(script), "--once"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=330
            )

            if result.returncode == 0:

                st.cache_data.clear()
                st.success("Refresh process completed.")

            else:

                st.error("Refresh process failed.")

            with st.expander("Refresh execution log"):
                st.code(
                    result.stdout + "\n" + result.stderr
                )

        except subprocess.TimeoutExpired:

            st.error("Refresh timed out.")


def weather_chart(df, theme, now, column, label, color):

    if column not in df:
        st.info(f"{label} unavailable.")
        return

    fig = go.Figure()

    for name, part, dash in [
        ("Recent model estimate",
         df[
             df.time.le(now)
             & df.period.eq("recent_model_estimate")
         ], "solid"),
        ("Forecast",
         df[
             df.time.gt(now)
             & df.period.eq("forecast")
         ], "dash")
    ]:

        fig.add_trace(go.Scatter(
            x=part.time,
            y=part[column],
            mode="lines",
            name=name,
            line=dict(
                color=color,
                width=2.5,
                dash=dash
            )
        ))

    fig.add_vline(
        x=now.timestamp()*1000,
        line_dash="dot",
        line_color=theme["muted"]
    )

    fig.update_layout(
        xaxis_title="Date and time (IST)",
        yaxis_title=label
    )

    st.plotly_chart(
        style_chart(fig, theme, 330),
        width="stretch"
    )


@st.fragment(run_every="60s")
def surveillance(theme):

    weather = load_table(
        LIVE / "63_hourly_weather.parquet"
    )

    status = metadata(
        LIVE / "63_live_status.json"
    )

    weather_meta = metadata(
        LIVE / "63_weather_summary.json"
    )

    now = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).floor("h")

    st.caption(
        "Display checked at "
        + pd.Timestamp.now(
            tz="Asia/Kolkata"
        ).strftime("%d %b %Y · %H:%M:%S IST")
    )

    if weather.empty or "time" not in weather:

        st.warning("Weather data unavailable.")
        return

    weather = weather.copy()

    if "period" not in weather:
        st.error("Weather provenance field unavailable.")
        return

    refresh = metadata(
        LIVE / "96_refresh_status.json"
    )

    st.caption(
        "Source retrieval status: "
        + str(refresh.get("status", "Not recorded"))
        + " · Last completed attempt: "
        + str(refresh.get("finished_utc", "Unavailable"))
    )

    weather["time"] = pd.to_datetime(
        weather.time, utc=True, errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

    weather = (
        weather.dropna(subset=["time"])
        .drop_duplicates("time", keep="last")
        .sort_values("time")
    )

    if "precipitation" not in weather:
        st.error("Required precipitation field unavailable.")
        return

    weather["precipitation"] = pd.to_numeric(
        weather.precipitation, errors="coerce"
    )

    weather.loc[
        weather.precipitation < 0,
        "precipitation"
    ] = np.nan

    recent = weather[
        weather.time.le(now)
        & weather.period.eq("recent_model_estimate")
    ] if "period" in weather else weather.iloc[0:0]

    current = (
        recent.iloc[-1]
        if not recent.empty
        else pd.Series(dtype=object)
    )

    if not recent.empty:

        age = (
            pd.Timestamp.now(tz="Asia/Kolkata")
            - current.time
        ).total_seconds()/3600

        if age > 2:
            st.warning(
                f"Latest recent weather record is "
                f"{age:.1f} hours old."
            )

    st.caption(
        "Open-Meteo model estimates and forecasts · "
        "Not physical weather-station measurements."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Temperature",
        value(current.get("temperature_2m"), " °C")
    )

    b.metric(
        "Relative humidity",
        value(
            current.get("relative_humidity_2m"),
            "%", 0
        )
    )

    c.metric(
        "Wind speed",
        value(
            current.get("wind_speed_10m"),
            " km/h"
        )
    )

    d.metric(
        "Surface pressure",
        value(
            current.get("surface_pressure"),
            " hPa"
        )
    )

    context = rainfall_context(weather, now)

    a, b, c, d = st.columns(4)

    for box, period, h in [
        (a, "Recent", 24),
        (b, "Recent", 72),
        (c, "Forecast", 24),
        (d, "Forecast", 72)
    ]:

        row = context[
            context.Period.eq(period)
            & context["Duration (h)"].eq(h)
        ].iloc[0]

        box.metric(
            f"{period} rainfall · {h}h",
            value(row["Rainfall (mm)"], " mm")
        )

    st.subheader("Meteorological intelligence")

    with st.container(border=True):

        st.markdown("**Hourly rainfall and forecast**")

        fig = go.Figure()

        for label, part, color in [
            ("Recent model estimate",
             weather[
                 weather.time.le(now)
                 & weather.period.eq("recent_model_estimate")
             ],
             "#007AFF"),
            ("Forecast",
             weather[
                 weather.time.gt(now)
                 & weather.period.eq("forecast")
             ],
             "#64D2FF")
        ]:

            fig.add_trace(go.Bar(
                x=part.time,
                y=part.precipitation,
                name=label,
                marker_color=color
            ))

        fig.update_layout(
            xaxis_title="Date and time (IST)",
            yaxis_title="Hourly precipitation (mm)",
            barmode="overlay"
        )

        st.plotly_chart(
            style_chart(fig, theme, 390),
            width="stretch"
        )

    a, b = st.columns(2)

    with a:

        with st.container(border=True):

            st.markdown("**Temperature dynamics**")

            weather_chart(
                weather, theme, now,
                "temperature_2m",
                "Temperature (°C)",
                "#FF9500"
            )

    with b:

        with st.container(border=True):

            st.markdown("**Atmospheric humidity**")

            weather_chart(
                weather, theme, now,
                "relative_humidity_2m",
                "Relative humidity (%)",
                "#34C759"
            )

    a, b = st.columns(2)

    with a:

        with st.container(border=True):

            st.markdown("**Wind conditions**")

            weather_chart(
                weather, theme, now,
                "wind_speed_10m",
                "Wind speed (km/h)",
                "#AF52DE"
            )

    with b:

        with st.container(border=True):

            st.markdown("**Surface soil moisture**")

            weather_chart(
                weather, theme, now,
                "soil_moisture_0_to_1cm",
                "Volumetric soil moisture (m³/m³)",
                "#A2845E"
            )

    st.subheader("Rainfall accumulation context")

    st.caption(
        "Historical percentiles describe rainfall rarity "
        "among wet monsoon windows. They are not validated "
        "flood-warning thresholds."
    )

    with st.container(border=True):

        fig = px.bar(
            context,
            x="Duration (h)",
            y="Rainfall (mm)",
            color="Period",
            barmode="group",
            color_discrete_map={
                "Recent": "#007AFF",
                "Forecast": "#64D2FF"
            }
        )

        historical = context[
            context.Period.eq("Recent")
        ]

        for p, color in [
            (90, "#34C759"),
            (95, "#FF9500"),
            (99, "#FF453A")
        ]:

            col = f"P{p} (mm)"

            if col in historical:

                fig.add_trace(go.Scatter(
                    x=historical["Duration (h)"],
                    y=historical[col],
                    name=f"Historical P{p}",
                    mode="lines+markers",
                    line=dict(
                        color=color,
                        width=2,
                        dash="dot"
                    )
                ))

        fig.update_xaxes(type="category")

        st.plotly_chart(
            style_chart(fig, theme, 400),
            width="stretch"
        )

        show_table(context.round(2))

    st.subheader("Earth observation monitoring")

    a, b = st.columns(2)

    with a:

        with st.container(border=True):

            st.markdown("**Sentinel-1 radar acquisitions**")

            radar = load_table(
                LIVE / "63_recent_sentinel1.csv"
            )

            st.metric(
                "Recent acquisition records",
                len(radar)
            )

            st.caption(
                "Acquisition availability does not establish "
                "current flood extent."
            )

            show_table(radar)

            with st.expander("Radar source metadata"):
                st.json(metadata(
                    LIVE / "63_sentinel1_summary.json"
                ))

    with b:

        with st.container(border=True):

            st.markdown("**GPM IMERG satellite rainfall**")

            satellite = load_table(
                LIVE / "63_satellite_rainfall.csv"
            )

            st.metric(
                "Rainfall aggregation records",
                len(satellite)
            )

            st.caption(
                "Satellite precipitation estimates may "
                "have significant acquisition latency."
            )

            if "complete" in satellite:

                complete = (
                    satellite.complete.astype(str)
                    .str.lower().isin(["true", "1"])
                )

                for col in [
                    "mean_rainfall_mm",
                    "maximum_rainfall_mm"
                ]:

                    if col in satellite:

                        satellite.loc[
                            ~complete, col
                        ] = np.nan

                st.caption(
                    "Incomplete aggregation windows "
                    "have rainfall totals withheld."
                )

            show_table(satellite)

            with st.expander("Satellite source metadata"):
                st.json(metadata(
                    LIVE / "63_satellite_rainfall_summary.json"
                ))

    st.subheader("River monitoring")

    st.warning(
        "Verified Brahmaputra gauge or discharge data "
        "are unavailable. Unverified GloFAS reach values "
        "are intentionally excluded."
    )

    with st.expander("River data quality assessment"):

        st.json(metadata(
            LIVE / "64_river_quality_gate.json"
        ))

    with st.expander("Source provenance and refresh status"):

        st.json({
            "weather": weather_meta,
            "backend_status": status
        })


def render(theme):

    heading(
        "Live Surveillance",
        "Meteorology · Forecasts · Satellite availability"
    )

    a, b = st.columns([3, 1])

    with a:

        st.caption(
            "Display updates every 60 seconds. "
            "Source retrieval is managed by the refresh service."
        )

    with b:

        if st.button(
            "↻ Refresh live sources",
            type="primary",
            width="stretch"
        ):

            refresh_backend()

    surveillance(theme)
