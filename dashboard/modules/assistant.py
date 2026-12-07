from dashboard.assistant.advanced import answer
import json
import html

import pandas as pd
import streamlit as st
import plotly.express as px
import folium

from dashboard.assistant.engine import (
    available, MODEL, NOTICE
)

from dashboard.components import heading
from dashboard.theme import style_chart
from dashboard.maps import base_map, add_wards, display
from dashboard.data import wards

QUESTIONS = [
    "Top 5 wards by relative flood susceptibility",
    "Compare historical flood evidence in 2017 and 2026",
    "What is the latest 24-hour rainfall forecast?",
    "Top 5 SHAP predictors",
    "Top 10 wards by road exposure",
    "Show news reports from Anil Nagar",
    "Compare GeoAI model performance",
    "Historical flood evidence for Ward 10 in 2026"
]


def chart(df, result, theme):
    name = result["dataset"]

    specs = {
        "historical": ("year", "candidate_union_area_km2"),
        "historical_ward": ("year", "candidate_union_area_km2"),
        "susceptibility": ("ward_number", "mean_occurrence_score"),
        "shap": ("feature", "importance_pct"),
        "weather": ("duration_hours", "rainfall_mm"),
        "rainfall": ("duration_hours", "p95_mm"),
        "comparison": ("locality", "mappable_coverage_pct"),
        "events": ("date_ist", "candidate_detection_area_km2"),
        "exposure": (
            "ward_number",
            result.get("sort") or "high_relative_population"
        )
    }

    if name not in specs:
        return

    x, y = specs[name]

    if not {x, y}.issubset(df.columns):
        return

    data = df.copy()

    if x == "ward_number":
        data[x] = data[x].astype(str)

    kwargs = {}

    if name == "weather":
        kwargs = {"color": "period", "barmode": "group"}

    elif name == "historical_ward":
        if "ward_number" in data:
            data["ward_number"] = data.ward_number.astype(str)
            kwargs = {
                "color": "ward_number",
                "barmode": "group"
            }

    elif name == "comparison":
        if "radius_m" in data:
            data["radius_m"] = data.radius_m.astype(str)
            kwargs = {
                "color": "radius_m",
                "barmode": "group"
            }

    labels = {
        "candidate_union_area_km2": "Candidate union area (km²)",
        "candidate_detection_area_km2": "Candidate detection area (km²)",
        "mean_occurrence_score": "Detection occurrence score",
        "importance_pct": "SHAP importance (%)",
        "rainfall_mm": "Rainfall (mm)",
        "duration_hours": "Duration (hours)",
        "ward_number": "Ward",
        "year": "Year",
        "high_relative_road_km": "Road length (km)",
        "high_relative_population": "Estimated population",
        "high_relative_building_area_m2": "Mapped building area (m²)",
        "high_relative_facilities": "Mapped facility records",
        "mappable_coverage_pct": "Usable SAR coverage (%)",
        "p95_mm": "Historical P95 rainfall (mm)"
    }

    if name == "shap":
        fig = px.bar(
            data.sort_values(y),
            x=y, y=x, orientation="h",
            labels=labels
        )
    else:
        fig = px.bar(
            data, x=x, y=y,
            labels=labels, **kwargs
        )

    fig.update_layout(height=380)

    st.plotly_chart(
        style_chart(fig, theme),
        width="stretch"
    )


def map_results(df, theme, key):
    m = base_map(theme)

    if {"latitude", "longitude"}.issubset(df.columns):
        points = df.dropna(
            subset=["latitude", "longitude"]
        )

        for _, r in points.iterrows():
            folium.CircleMarker(
                [
                    float(r.latitude),
                    float(r.longitude)
                ],
                radius=7,
                color="#007AFF",
                fill=True,
                fill_opacity=0.85,
                tooltip=html.escape(str(
                    r.get("locality_candidate", "Locality")
                ))
            ).add_to(m)

        add_wards(m, theme)

        st.caption(
            "Approximate locality references, "
            "not verified flood locations."
        )

    elif "ward_number" in df:
        g = wards().to_crs("EPSG:4326").copy()

        selected = set(
            pd.to_numeric(
                df.ward_number, errors="coerce"
            ).dropna().astype(int)
        )

        g["selected"] = g.ward_number.astype(int).isin(
            selected
        )

        folium.GeoJson(
            g[["ward_number", "selected", "geometry"]],
            style_function=lambda f: {
                "color": "#007AFF"
                if f["properties"]["selected"]
                else "#64748B",
                "weight": 1.3,
                "fillColor": "#007AFF",
                "fillOpacity": 0.5
                if f["properties"]["selected"]
                else 0.02
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["ward_number"],
                aliases=["Ward"]
            )
        ).add_to(m)

        st.caption(
            "Highlighted query wards, not flood extents."
        )

    else:
        return

    display(m, key, height=420)


def render_message(message, theme, index):
    st.markdown(message["text"])

    st.caption(
        "Response engine: " + message["engine"]
    )

    result = message["result"]

    if not result.get("data"):
        return

    df = pd.DataFrame(result["data"])

    with st.expander("Interactive analytical evidence", expanded=True):

        chart(df, result, theme)

        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            column_config={
                "article_url": st.column_config.LinkColumn(
                    "Publisher article"
                ),
                "url": st.column_config.LinkColumn(
                    "Source link"
                )
            }
        )

        if result.get("latest_weather"):
            st.caption("Latest available hourly model estimate")

            st.dataframe(
                pd.DataFrame(result["latest_weather"]),
                width="stretch",
                hide_index=True
            )

        st.download_button(
            "Download evidence",
            df.to_csv(index=False),
            f"floodwatch_ai_{index}.csv",
            "text/csv",
            key=f"ai_download_{index}"
        )

    if (
        "ward_number" in df
        or {"latitude", "longitude"}.issubset(df.columns)
    ):
        if st.checkbox(
            "Show interactive geographic results",
            key=f"ai_map_toggle_{index}"
        ):
            map_results(
                df, theme, f"ai_map_{index}"
            )

    with st.expander("Source and query provenance"):
        st.code(result["source"], language=None)

        st.caption(
            "File modification time (UTC): "
            + result["modified_utc"]
        )

        st.json(message["plan"])

    st.caption(NOTICE)


def render(theme):
    heading(
        "G-SAFE AI",
        "Local conversational geospatial intelligence"
    )

    online = available()

    a, b, c = st.columns(3)

    a.metric("Engine", "Ollama" if online else "Fallback")
    b.metric("Model", MODEL)
    c.metric("Inference", "Local")

    if online:
        st.success("Local AI model connected.")
    else:
        st.warning(
            "Ollama unavailable. Data-query fallback active."
        )

    if "fw_ai_chat" not in st.session_state:
        st.session_state.fw_ai_chat = []

    messages = st.session_state.fw_ai_chat

    with st.expander("Assistant settings"):
        use_llm = st.toggle(
            "Enable local AI",
            value=True,
            key="fw_ai_enabled"
        )

        a, b = st.columns(2)

        if a.button(
            "Clear conversation",
            width="stretch"
        ):
            st.session_state.fw_ai_chat = []
            st.rerun()

        b.download_button(
            "Export conversation",
            json.dumps(
                messages, ensure_ascii=False, indent=2
            ),
            "floodwatch_conversation.json",
            "application/json",
            width="stretch"
        )

    pending = None

    if not messages:
        st.subheader("Explore Guwahati through your data")

        cols = st.columns(2)

        for i, question in enumerate(QUESTIONS):
            if cols[i % 2].button(
                question,
                key=f"ai_suggest_{i}",
                width="stretch"
            ):
                pending = question

    for i, message in enumerate(messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                render_message(message, theme, i)

    question = st.chat_input(
        "Ask G-SAFE about Guwahati..."
    ) or pending

    if question:
        history = [
            m["content"] for m in messages
            if m["role"] == "user"
        ][-3:]

        messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner(
                "Analysing G-SAFE databases..."
            ):
                response = answer(
                    question,
                    history=history,
                    use_llm=use_llm
                )

        response["role"] = "assistant"
        messages.append(response)

        st.rerun()
