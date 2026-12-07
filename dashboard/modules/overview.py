import streamlit as st
import plotly.express as px

from dashboard import data
from dashboard.components import heading, ward_map
from dashboard.theme import style_chart

def render(theme):

    heading(
        "City intelligence overview",
        "Guwahati, Assam · Multimodal GeoAI research platform"
    )

    status = data.project_status()

    wards = data.wards()
    annual = data.historical_scenarios()
    ground = status["ground"]
    model = status["geoai"]

    a, b, c, d = st.columns(4)

    a.metric("Municipal wards", len(wards))

    b.metric(
        "Historical acquisitions",
        status["figures"].get(
            "historical_events", "Unavailable"
        )
    )

    c.metric(
        "Historical years",
        annual.year.nunique()
        if "year" in annual else "Unavailable"
    )

    d.metric(
        "News incident candidates",
        ground.get(
            "deduplicated_candidate_incidents",
            "Unavailable"
        )
    )

    left, right = st.columns([2.1, 1])

    with left:

        with st.container(border=True):

            st.subheader("Municipal spatial overview")

            exposure = data.ward_exposure()

            options = {
                "Municipal wards": None
            }

            for label, column in [
                ("Mean relative detection score",
                 "mean_occurrence_score"),
                ("High relative susceptibility area",
                 "high_relative_area_km2"),
                ("Population in high relative classes",
                 "high_relative_population"),
                ("Road length in high relative classes",
                 "high_relative_road_km")
            ]:

                if column in exposure.columns:
                    options[label] = column

            selected = st.selectbox(
                "Map layer",
                list(options)
            )

            column = options[selected]

            ward_map(
                exposure if column else wards,
                theme,
                column
            )

    with right:

        with st.container(border=True):

            st.subheader("Ground intelligence")

            st.metric(
                "Mapped candidates",
                ground.get(
                    "mapped_candidate_incidents",
                    "Unavailable"
                )
            )

            st.metric(
                "Mapped localities",
                ground.get(
                    "distinct_mapped_localities",
                    "Unavailable"
                )
            )

            st.caption(
                "News-derived reports use approximate "
                "locality reference coordinates."
            )

        with st.container(border=True):

            st.subheader("GeoAI model")

            st.metric(
                "Selected model",
                model.get(
                    "selected_model", "Unavailable"
                )
            )

            st.caption(
                "Experimental historical SAR "
                "detection-frequency modelling."
            )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Historical flood evidence")

            required = {
                "year", "candidate_union_area_km2"
            }

            if required.issubset(annual.columns):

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
                    width="stretch"
                )

                st.caption(
                    "Annual union of experimental "
                    "SAR candidate detections."
                )

            else:
                st.info("Annual scenario data unavailable.")

    with right:

        with st.container(border=True):

            st.subheader("Ground evidence processing")

            import pandas as pd

            stages = pd.DataFrame({
                "Stage": [
                    "Evidence records",
                    "Incident candidates",
                    "Mapped candidates",
                    "Dated and mapped"
                ],
                "Records": [
                    ground.get("input_evidence_records"),
                    ground.get(
                        "deduplicated_candidate_incidents"
                    ),
                    ground.get(
                        "mapped_candidate_incidents"
                    ),
                    ground.get(
                        "dated_geocoded_candidates"
                    )
                ]
            }).dropna()

            if not stages.empty:

                fig = px.bar(
                    stages,
                    x="Records",
                    y="Stage",
                    orientation="h",
                    text="Records"
                )

                fig.update_traces(
                    marker_color=theme["accent"]
                )

                fig.update_yaxes(
                    autorange="reversed"
                )

                st.plotly_chart(
                    style_chart(fig, theme),
                    width="stretch"
                )
