import html
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import folium
from folium.plugins import MarkerCluster

from config import PROCESSED, REPORTS
from dashboard.data import load_table, metadata
from dashboard.components import heading, show_table
from dashboard.theme import style_chart
from dashboard.maps import (
    base_map, add_wards, display, legend
)

DB = PROCESSED / "news_intelligence"

def render(theme):

    heading(
        "Ground Intelligence",
        "News evidence · Locality references · SAR comparison"
    )

    df = load_table(
        DB / "89_ground_incidents.parquet"
    )

    sar = load_table(
        DB / "89_satellite_news_comparison.parquet"
    )

    meta = metadata(
        REPORTS / "89_ground_intelligence_metadata.json"
    )

    a, b, c, d = st.columns(4)

    a.metric("Incident candidates", len(df))

    b.metric(
        "Mapped candidates",
        meta.get("mapped_candidate_incidents", 0)
    )

    c.metric(
        "Mapped localities",
        meta.get("distinct_mapped_localities", 0)
    )

    d.metric("Verified incidents", 0)

    tabs = st.tabs([
        "Incident map",
        "News archive",
        "Satellite comparison",
        "Recent news discovery"
    ])

    with tabs[0]:

        if not df.empty:

            mapped = df.dropna(
                subset=["latitude", "longitude", "ward_number"]
            ).copy()

            locality = st.selectbox(
                "Filter locality",
                ["All localities"] +
                sorted(mapped.locality_candidate.unique())
            )

            if locality != "All localities":

                mapped = mapped[
                    mapped.locality_candidate.eq(locality)
                ]

            m = base_map(theme)

            cluster = MarkerCluster(
                name="Reported locality candidates"
            ).add_to(m)

            for _, row in mapped.iterrows():

                title = html.escape(
                    str(row.get("headline", ""))
                )

                place = html.escape(
                    str(row.locality_candidate)
                )

                date = row.get("proposed_event_date")

                dated = pd.notna(date) and bool(str(date))

                color = "#007AFF" if dated else "#FF9500"

                folium.CircleMarker(
                    location=[
                        row.latitude, row.longitude
                    ],
                    radius=7,
                    color=color,
                    fill=True,
                    fill_opacity=0.85,
                    tooltip=place,
                    popup=folium.Popup(
                        f"<b>{place}</b><br>"
                        f"{title}<br>"
                        f"Proposed date: "
                        f"{html.escape(str(date)) if dated else 'Unresolved'}"
                        f"<br>Approximate locality reference",
                        max_width=320
                    )
                ).add_to(cluster)

            add_wards(m, theme)

            legend(m, [
                ("Proposed date available", "#007AFF"),
                ("Date unresolved", "#FF9500")
            ], "News evidence")

            display(m, f"news_map_{locality}")

            st.caption(
                "Markers are OSM locality reference points, "
                "not verified flooded locations."
            )

    with tabs[1]:

        if not df.empty:

            search = st.text_input(
                "Search headline or locality"
            )

            subset = df.copy()

            if search:

                match = (
                    subset.headline.fillna("")
                    .str.contains(search, case=False, regex=False)
                    |
                    subset.locality_candidate.fillna("")
                    .str.contains(search, case=False, regex=False)
                )

                subset = subset[match]

            cols = [
                c for c in [
                    "headline", "publisher",
                    "locality_candidate",
                    "publication_date",
                    "proposed_event_date",
                    "date_status", "article_url",
                    "image_url", "incident_status"
                ] if c in subset
            ]

            st.dataframe(
                subset[cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "article_url": st.column_config.LinkColumn(
                        "Publisher article"
                    ),
                    "image_url": st.column_config.LinkColumn(
                        "Photograph reference"
                    )
                }
            )

            st.caption(
                "Photograph links are source references. "
                "Image reuse rights and event identity "
                "have not been verified."
            )

    with tabs[2]:

        st.subheader("Satellite–news comparison")

        if not sar.empty:

            radius = st.radio(
                "Search neighbourhood",
                [100, 250, 500],
                index=2,
                horizontal=True,
                format_func=lambda x: f"{x} m"
            )

            selected = sar[
                sar.radius_m.eq(radius)
            ]

            same = selected[
                selected.day_offset.eq(0)
            ]

            a, b, c = st.columns(3)

            a.metric("Comparison pairs", len(selected))

            b.metric("Same-day pairs", len(same))

            c.metric(
                "Same-day candidate matches",
                int(same.comparison_status.eq(
                    "CANDIDATE_DETECTION_PRESENT"
                ).sum())
            )

            fig = px.bar(
                selected,
                x="locality",
                y="mappable_coverage_pct",
                color="comparison_status",
                hover_data=[
                    "proposed_event_date",
                    "day_offset",
                    "candidate_detection_pixels"
                ],
                barmode="group",
                labels={
                    "mappable_coverage_pct":
                        "Usable SAR coverage (%)"
                }
            )

            st.plotly_chart(
                style_chart(fig, theme, 440),
                width="stretch"
            )

            show_table(selected)

        st.warning(
            "The historical comparison did not establish "
            "positive same-day corroboration. These results "
            "are not an independent accuracy assessment."
        )

    with tabs[3]:

        recent = load_table(
            DB / "96_recent_news_discovery.csv"
        )

        status = metadata(
            DB / "96_news_refresh_status.json"
        )

        st.caption(
            f"Last retrieval: "
            f"{status.get('retrieved_utc', 'Not yet retrieved')}"
        )

        st.caption(
            "RSS discoveries only. Headlines, dates and "
            "locations have not been independently verified."
        )

        if not recent.empty:

            st.dataframe(
                recent,
                width="stretch",
                hide_index=True,
                column_config={
                    "url": st.column_config.LinkColumn(
                        "Article discovery link"
                    )
                }
            )

        else:

            st.info(
                "No recent discovery records available."
            )

    st.download_button(
        "Download ground intelligence records",
        df.to_csv(index=False),
        "ground_intelligence.csv",
        "text/csv"
    )
