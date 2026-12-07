import streamlit as st
import pandas as pd
import plotly.express as px

from config import PROCESSED, REPORTS
from dashboard.data import load_table, metadata
from dashboard.components import (
    heading, show_table, ward_map
)
from dashboard.theme import style_chart
from dashboard.maps import (
    CLASSES, base_map, add_raster,
    add_wards, legend, display
)

REF = PROCESSED / "geoai/refined_outputs"
GEO = PROCESSED / "geoai/spatial_outputs"

def plot(fig, theme, height=400):

    st.plotly_chart(
        style_chart(fig, theme, height),
        width="stretch"
    )


def render(theme):

    heading(
        "Spatial Analytics",
        "GeoAI · Explainability · Exposure · Historical scenarios"
    )

    meta = metadata(
        REPORTS / "70_geoai_metadata.json"
    )

    predictions = load_table(
        REF / "73_refined_spatial_predictions.parquet"
    )

    exposure = load_table(
        REPORTS / "82_integrated_ward_exposure.csv"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Primary model",
        meta.get("selected_model", "Unavailable")
    )

    b.metric(
        "Training cells",
        f'{meta.get("training_cells", 0):,}'
    )

    c.metric(
        "Modelled cells", f"{len(predictions):,}"
    )

    d.metric("Analysis resolution", "100 m")

    tabs = st.tabs([
        "Susceptibility",
        "Explainable GeoAI",
        "Exposure",
        "Historical scenarios",
        "Model evaluation"
    ])

    with tabs[0]:

        layer = st.selectbox(
            "Spatial layer",
            [
                "Relative susceptibility classes",
                "XGB detection frequency",
                "RF detection occurrence score",
                "RF expected detection frequency",
                "Model reliability warning"
            ]
        )

        layers = {
            "Relative susceptibility classes": (
                REF / "73_refined_susceptibility.tif",
                CLASSES, None
            ),
            "XGB detection frequency": (
                GEO / "72_modelled_detection_frequency.tif",
                None, (0, 40)
            ),
            "RF detection occurrence score": (
                REF / "73_detection_occurrence_score.tif",
                None, (0, 1)
            ),
            "RF expected detection frequency": (
                REF / "73_expected_detection_frequency.tif",
                None, (0, 40)
            ),
            "Model reliability warning": (
                REF / "73_reliability_warning.tif",
                {
                    0: ("No flagged warning", "#34C759"),
                    1: ("Reliability warning", "#FF453A")
                },
                None
            )
        }

        path, classes, limits = layers[layer]

        m = base_map(theme)

        add_raster(
            m, path, 1, layer,
            classes=classes, limits=limits
        )

        add_wards(m, theme)

        if classes:

            legend(
                m, list(classes.values()), layer
            )

        else:

            legend(m, [
                (f"{limits[0]} — minimum", "#FFFFCC"),
                (f"{limits[1]} — display maximum", "#800026")
            ], layer)

        display(m, f"spatial_{layer}")

        st.caption(
            "Relative classes are derived from experimental "
            "historical detection scores. They are not "
            "absolute flood-hazard probabilities."
        )

        summary = load_table(
            REPORTS / "73_refined_class_summary.csv"
        )

        show_table(summary)

        if "refined_susceptibility_class" in predictions:

            counts = (
                predictions
                .refined_susceptibility_class
                .value_counts()
                .sort_index()
                .rename_axis("Class")
                .reset_index(name="Cells")
            )

            counts["Area (km²)"] = counts.Cells * 0.01

            counts["Class name"] = counts.Class.map(
                {k: v[0] for k, v in CLASSES.items()}
            )

            fig = px.bar(
                counts,
                x="Class name",
                y="Area (km²)",
                color="Class name",
                color_discrete_map={
                    v[0]: v[1]
                    for v in CLASSES.values()
                }
            )

            plot(fig, theme)

    with tabs[1]:

        st.subheader("Global SHAP feature importance")

        shap = load_table(
            REPORTS / "71_shap_importance.csv"
        )

        if {"feature", "importance_pct"}.issubset(
            shap.columns
        ):

            shap = shap.sort_values("importance_pct")

            fig = px.bar(
                shap,
                x="importance_pct",
                y="feature",
                orientation="h",
                color="importance_pct",
                color_continuous_scale="Viridis",
                labels={
                    "importance_pct": "Relative SHAP importance (%)",
                    "feature": "Predictor"
                }
            )

            plot(fig, theme, 600)

        st.caption(
            "SHAP explains the primary XGB model, "
            "not the complementary RF classification."
        )

        dependence = load_table(
            GEO / "71_shap_dependence.parquet"
        )

        if not dependence.empty:

            numeric = dependence.select_dtypes(
                include="number"
            ).columns.tolist()

            if len(numeric) >= 2:

                a, b = st.columns(2)

                x = a.selectbox(
                    "Dependence X", numeric
                )

                y = b.selectbox(
                    "Dependence Y", numeric,
                    index=1
                )

                fig = px.scatter(
                    dependence, x=x, y=y,
                    opacity=0.35,
                    render_mode="webgl"
                )

                plot(fig, theme, 460)

        st.subheader("Held-out permutation importance")

        permutation = load_table(
            REPORTS / "71_permutation_importance.csv"
        )

        show_table(permutation)

    with tabs[2]:

        st.subheader("Population and infrastructure exposure")

        city = load_table(
            REPORTS / "82_citywide_exposure_summary.csv"
        )

        metrics = {
            "Population": "estimated_population_2026",
            "Buildings": "mapped_building_area_km2",
            "Roads": "mapped_road_length_km",
            "Facilities": "mapped_facility_records"
        }

        a, b = st.columns(2)

        for box, (label, col) in zip(
            [a, b, a, b], metrics.items()
        ):

            with box:

                if col in city and "class_name" in city:

                    fig = px.bar(
                        city, x="class_name",
                        y=col, color="class_name",
                        title=label,
                        color_discrete_map={
                            v[0]: v[1]
                            for v in CLASSES.values()
                        }
                    )

                    plot(fig, theme)

        st.subheader("Ward exposure prioritisation")

        available = [
            c for c in [
                "high_relative_population",
                "high_relative_road_km",
                "high_relative_building_area_m2",
                "high_relative_facilities"
            ] if c in exposure
        ]

        if available:

            col = st.selectbox(
                "Exposure ranking metric",
                available
            )

            from dashboard.data import ward_exposure

            ward_map(
                ward_exposure(), theme, col
            )

            show_table(
                exposure.sort_values(
                    col, ascending=False
                )
            )

        st.caption(
            "Exposure represents overlap with relative "
            "susceptibility classes, not confirmed affected assets."
        )

    with tabs[3]:

        st.subheader("Historical event replay")

        annual = load_table(
            REPORTS / "84_annual_scenario_summary.csv"
        )

        if not annual.empty:

            year = st.select_slider(
                "Historical scenario year",
                options=sorted(annual.year.unique())
            )

            show_table(
                annual[annual.year.eq(year)]
            )

            from dashboard.modules.historical import annual_path
            from dashboard.maps import flood_map

            flood_map(
                annual_path(year),
                theme, f"scenario_{year}",
                annual=True
            )

            fig = px.line(
                annual, x="year",
                y="population_2026_scenario_overlap",
                markers=True,
                labels={
                    "population_2026_scenario_overlap":
                        "Estimated 2026 population overlap"
                }
            )

            plot(fig, theme)

        st.warning(
            "Historical replay only. No hydraulic "
            "simulation or rainfall-to-inundation "
            "forecast has been validated."
        )

    with tabs[4]:

        st.subheader("Spatial cross-validation")

        models = load_table(
            REPORTS / "70_model_comparison.csv"
        )

        show_table(models)

        st.subheader("Residual spatial dependence")

        st.json(metadata(
            REPORTS / "71_residual_moran.json"
        ))

        st.subheader("Scientific adoption gate")

        st.json(metadata(
            REPORTS / "69_scientific_adoption_review.json"
        ))

    st.download_button(
        "Download ward exposure database",
        exposure.to_csv(index=False),
        "ward_exposure.csv",
        "text/csv"
    )
