import streamlit as st
import pandas as pd
import plotly.express as px

from config import REPORTS, PROCESSED

from dashboard.data import (
    load_table,
    ward_exposure
)

from dashboard.components import (
    heading,
    ward_map
)

from dashboard.theme import style_chart

from dashboard.quality import (
    weather_context,
    render_quality
)

from dashboard.assistant.engine import available


def navigate(page):

    st.session_state.page = page
    st.rerun()


def value(df, col):

    if df.empty or col not in df:
        return "Unavailable"

    v = df.iloc[0][col]

    if pd.isna(v):
        return "Unavailable"

    return f"{v:,.1f}"


def render(theme):

    heading(
        "Command Centre",
        "Integrated urban flood intelligence · Guwahati, Assam"
    )

    annual = load_table(
        REPORTS / "84_annual_scenario_summary.csv"
    )

    events = load_table(
        REPORTS / "84_historical_event_catalogue.csv"
    )

    exposure = load_table(
        REPORTS / "82_integrated_ward_exposure.csv"
    )

    predictions = load_table(
        PROCESSED / "geoai/refined_outputs"
        / "73_refined_spatial_predictions.parquet"
    )

    news = load_table(
        PROCESSED / "news_intelligence"
        / "89_ground_incidents.parquet"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Municipal wards",
        exposure.ward_number.nunique()
        if "ward_number" in exposure
        else "Unavailable"
    )

    b.metric(
        "Historical acquisitions",
        f"{len(events):,}"
    )

    c.metric(
        "GeoAI modelled cells",
        f"{len(predictions):,}"
    )

    d.metric(
        "News incident candidates",
        len(news)
    )

    st.divider()

    st.subheader("Current meteorological context")

    rainfall, current = weather_context()

    a, b, c, d = st.columns(4)

    a.metric(
        "Temperature (°C)",
        value(current, "temperature_2m")
    )

    b.metric(
        "Relative humidity (%)",
        value(current, "relative_humidity_2m")
    )

    if not rainfall.empty:

        recent = rainfall[
            rainfall.period.eq("recent_model_estimate")
            & rainfall.duration_hours.eq(24)
        ]

        forecast = rainfall[
            rainfall.period.eq("forecast")
            & rainfall.duration_hours.eq(24)
        ]

    else:
        recent = forecast = pd.DataFrame()

    c.metric(
        "Recent 24h rainfall (mm)",
        value(recent, "rainfall_mm")
    )

    d.metric(
        "Forecast 24h rainfall (mm)",
        value(forecast, "rainfall_mm")
    )

    if not current.empty:

        st.caption(
            "Latest available model estimate: "
            + str(current.iloc[0].time)
        )

    st.caption(
        "Open-Meteo model estimates and forecasts. "
        "Incomplete rainfall windows are withheld."
    )

    if st.button(
        "Open Live Surveillance",
        width="stretch"
    ):
        navigate("Live Surveillance")

    st.divider()

    st.subheader("Citywide spatial intelligence")

    g = ward_exposure()

    options = {
        "Relative detection occurrence score":
            "mean_occurrence_score",
        "High relative susceptibility area (km²)":
            "high_relative_area_km2",
        "Estimated population overlap":
            "high_relative_population",
        "Mapped road overlap (km)":
            "high_relative_road_km",
        "Model reliability warning (%)":
            "reliability_warning_pct"
    }

    options = {
        k: v for k, v in options.items()
        if v in g
    }

    if options:

        selected = st.selectbox(
            "Intelligence layer",
            list(options)
        )

        ward_map(
            g, theme, options[selected]
        )

    st.caption(
        "Experimental relative susceptibility and exposure, "
        "not a real-time flood risk classification."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Historical flood evidence")

        if {
            "year", "candidate_union_area_km2"
        }.issubset(annual.columns):

            fig = px.bar(
                annual,
                x="year",
                y="candidate_union_area_km2",
                labels={
                    "year": "Year",
                    "candidate_union_area_km2":
                        "Candidate union area (km²)"
                }
            )

            fig.update_traces(
                marker_color=theme["accent"]
            )

            st.plotly_chart(
                style_chart(fig, theme),
                width="stretch",
                theme=None
            )

        if st.button(
            "Open Monsoon Time Machine",
            width="stretch"
        ):
            navigate("Monsoon Time Machine")

    with right:

        st.subheader("Ward susceptibility ranking")

        if {
            "ward_number",
            "mean_occurrence_score"
        }.issubset(exposure.columns):

            top = exposure.nlargest(
                10, "mean_occurrence_score"
            ).copy()

            top["Ward"] = (
                "Ward " + top.ward_number.astype(str)
            )

            fig = px.bar(
                top.sort_values("mean_occurrence_score"),
                x="mean_occurrence_score",
                y="Ward",
                orientation="h",
                labels={
                    "mean_occurrence_score":
                        "Relative occurrence score"
                }
            )

            fig.update_traces(
                marker_color="#FF9500"
            )

            st.plotly_chart(
                style_chart(fig, theme),
                width="stretch",
                theme=None
            )

        if st.button(
            "Open Spatial Analytics",
            width="stretch"
        ):
            navigate("Spatial Analytics")

    st.divider()

    st.subheader("Ground intelligence and local AI")

    a, b = st.columns(2)

    with a:

        st.metric(
            "Historical news candidates",
            len(news)
        )

        st.caption(
            "Reported incidents and approximate "
            "locality references."
        )

        if st.button(
            "Open Ground Intelligence",
            width="stretch"
        ):
            navigate("Ground Intelligence")

    with b:

        st.metric(
            "Local AI engine",
            "Connected" if available()
            else "Fallback mode"
        )

        st.caption(
            "Read-only analytical queries "
            "with deterministic evidence."
        )

        if st.button(
            "Ask G-SAFE AI",
            type="primary",
            width="stretch"
        ):
            navigate("G-SAFE AI")

    st.divider()

    render_quality()

    st.info(
        "Scientific adoption status: experimental. "
        "Independent flood validation and operational "
        "forecast approval remain unresolved."
    )
