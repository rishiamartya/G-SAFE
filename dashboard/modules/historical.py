from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

from config import ROOT, HISTORICAL, REPORTS
from dashboard.data import load_table
from dashboard.components import heading, show_table
from dashboard.theme import style_chart
from dashboard.maps import (
    base_map, add_raster, add_wards,
    legend, display, flood_map
)

def annual_path(year):

    return (
        HISTORICAL / "05_02_candidate_archive"
        / f"05_02_annual_union_{year}.tif"
    )


def chart(df, x, y, theme, label):

    if not {x, y}.issubset(df.columns):
        return

    fig = px.bar(
        df, x=x, y=y,
        labels={y: label, x: x.replace("_", " ").title()}
    )

    fig.update_traces(
        marker_color=theme["accent"]
    )

    st.plotly_chart(
        style_chart(fig, theme),
        width="stretch"
    )


def render(theme):

    heading(
        "Monsoon Time Machine",
        "Historical Sentinel-1 evidence · 2017–2026"
    )

    annual = load_table(
        REPORTS / "84_annual_scenario_summary.csv"
    )

    events = load_table(
        REPORTS / "84_historical_event_catalogue.csv"
    )

    ward = load_table(
        REPORTS / "84_annual_ward_scenarios.csv"
    )

    a, b, c = st.columns(3)

    a.metric("Historical years", 10)
    b.metric("Acquisition records", len(events))
    c.metric("Source raster resolution", "10 m")

    mode = st.radio(
        "Analysis mode",
        [
            "Annual archive",
            "Acquisition explorer",
            "Recurrence and support",
            "Compare years"
        ],
        horizontal=True
    )

    if mode == "Annual archive":

        year = st.slider(
            "Monsoon year",
            2017, 2026, 2026
        )

        if "year" in annual:

            selected = annual[
                annual.year.eq(year)
            ]

            if not selected.empty:

                row = selected.iloc[0]

                a, b, c = st.columns(3)

                a.metric(
                    "Candidate union area",
                    f"{row.candidate_union_area_km2:.3f} km²"
                )

                b.metric(
                    "Mappable area",
                    f"{row.mappable_area_km2:.2f} km²"
                )

                c.metric(
                    "Historical population overlap",
                    f"{row.historical_population_overlap:,.0f}"
                )

        flood_map(
            annual_path(year),
            theme,
            f"annual_{year}",
            annual=True
        )

        st.caption(
            "Annual union combines detections across "
            "multiple dates. It is not simultaneous inundation."
        )

        if "year" in ward:

            w = ward[ward.year.eq(year)]

            if "candidate_union_area_km2" in w:

                top = w.nlargest(
                    15, "candidate_union_area_km2"
                ).copy()

                top["ward_number"] = (
                    top.ward_number.astype(str)
                )

                st.subheader("Ward-level candidate evidence")

                chart(
                    top, "ward_number",
                    "candidate_union_area_km2",
                    theme, "Candidate area (km²)"
                )

            show_table(w)

    elif mode == "Acquisition explorer":

        if events.empty:
            st.warning("Acquisition catalogue unavailable.")
            return

        year = st.selectbox(
            "Year",
            sorted(events.year.unique(), reverse=True)
        )

        subset = events[
            events.year.eq(year)
        ].copy()

        subset["label"] = (
            subset.date_ist.astype(str)
            + " · "
            + subset.acquisition_id.astype(str)
        )

        selected = st.selectbox(
            "Sentinel-1 acquisition",
            subset.label.tolist()
        )

        row = subset[
            subset.label.eq(selected)
        ].iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Candidate detection",
            f"{row.candidate_detection_area_km2:.3f} km²"
        )

        b.metric(
            "Mappable area",
            f"{row.mappable_area_km2:.3f} km²"
        )

        c.metric(
            "Preceding 24h rainfall",
            f"{row.rainfall_24h_mm:.1f} mm"
        )

        path = Path(row.raster_path)

        if not path.is_absolute():
            path = ROOT / path

        flood_map(
            path, theme,
            f"event_{row.acquisition_id}"
        )

        st.subheader("Acquisition and rainfall metadata")

        show_table(
            row.drop(labels=["label"])
            .to_frame("Value")
            .reset_index()
            .astype(str)
        )

    elif mode == "Recurrence and support":

        folder = HISTORICAL / "06_flood_recurrence"

        layer = st.selectbox(
            "Historical evidence layer",
            [
                "Nominal detection frequency",
                "Detected-year frequency",
                "Observation support"
            ]
        )

        m = base_map(theme)

        if layer == "Observation support":

            classes = {
                0: ("No usable observations", "#9CA3AF"),
                1: ("1–9 observations", "#FEE08B"),
                2: ("10–29 observations", "#91CF60"),
                3: ("30+ observations", "#1A9850")
            }

            add_raster(
                m,
                folder / "06_observation_support.tif",
                1, layer, classes=classes
            )

            legend(
                m, list(classes.values()),
                "Observation support"
            )

        else:

            band = (
                2 if layer == "Nominal detection frequency"
                else 4
            )

            add_raster(
                m,
                folder / "06_detection_recurrence.tif",
                band, layer,
                cmap="YlOrRd", limits=(0, 100)
            )

            legend(m, [
                ("0%", "#FFFFCC"),
                ("25%", "#FED976"),
                ("50%", "#FD8D3C"),
                ("75%", "#E31A1C"),
                ("100%", "#800026")
            ], "Detection frequency")

        add_wards(m, theme)
        display(m, f"recurrence_{layer}")

        st.caption(
            "Detection frequency is conditional on "
            "historical usable observations, not flood probability."
        )

    else:

        a, b = st.columns(2)

        with a:

            y1 = st.selectbox(
                "First year", range(2017, 2027),
                index=0
            )

            flood_map(
                annual_path(y1), theme,
                f"compare_left_{y1}",
                annual=True
            )

        with b:

            y2 = st.selectbox(
                "Second year", range(2017, 2027),
                index=9
            )

            flood_map(
                annual_path(y2), theme,
                f"compare_right_{y2}",
                annual=True
            )

        if "year" in annual:

            show_table(
                annual[annual.year.isin([y1, y2])]
            )

    st.subheader("Historical flood evidence trajectory")

    chart(
        annual, "year",
        "candidate_union_area_km2",
        theme, "Candidate union area (km²)"
    )

    st.download_button(
        "Download historical summary",
        annual.to_csv(index=False),
        "historical_flood_evidence.csv",
        "text/csv"
    )
