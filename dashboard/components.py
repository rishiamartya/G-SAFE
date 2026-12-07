import streamlit as st
import plotly.express as px
import json
from dashboard.theme import style_chart

def heading(title, subtitle):

    st.title(title)
    st.caption(subtitle)


def scientific_notice():

    st.markdown("""
    <div class="fw-notice">
    <b>Research prototype</b> · Experimental flood evidence
    and relative susceptibility. Not an operational flood
    warning system. Independent flood validation remains
    incomplete.
    </div>
    """, unsafe_allow_html=True)


def ward_map(gdf, theme, column=None):

    if gdf.empty:
        st.warning("Ward geometry unavailable.")
        return

    gdf = gdf.copy()

    gdf["ward_id"] = (
        gdf["ward_number"].astype(str)
    )

    geojson = json.loads(
        gdf[["ward_id", "geometry"]].to_json()
    )

    if column and column in gdf.columns:

        color = column
        scale = "YlOrRd"

    else:

        gdf["Municipal ward"] = 1
        color = "Municipal ward"
        scale = ["#8DBCF5", "#8DBCF5"]

    fig = px.choropleth_map(
        gdf,
        geojson=geojson,
        locations="ward_id",
        featureidkey="properties.ward_id",
        color=color,
        color_continuous_scale=scale,
        hover_name="ward_id",
        center={"lat": 26.1481, "lon": 91.7548},
        zoom=11,
        map_style=theme["map"],
        opacity=0.65
    )

    fig.update_traces(
        marker_line_width=0.7,
        marker_line_color=theme["text"]
    )

    style_chart(fig, theme, height=540)

    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_showscale=bool(column),
        uirevision="ward_map"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False}
    )


def show_table(df):

    if df.empty:
        st.info("No records available.")
    else:
        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )
