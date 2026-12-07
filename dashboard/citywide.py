import streamlit as st
import geopandas as gpd
import pandas as pd
import numpy as np
import folium
import branca.colormap as cm

from streamlit_folium import st_folium
from config import PROCESSED, RAW, REPORTS
from dashboard.learning import enabled

LAYERS = {
    "Flood Intelligence": {
        "Relative Flood Susceptibility": (
            "mean_occurrence_score",
            "Relative model score",
            "Higher scores indicate greater relative susceptibility, not confirmed flood probability."
        ),
        "High-Susceptibility Area": (
            "high_relative_area_km2","km²",
            "Area assigned to high and very high relative susceptibility classes."
        ),
        "Historical Flood Detection Frequency": (
            "mean_xgb_frequency","%",
            "Modelled historical candidate detection frequency, not confirmed flood recurrence."
        )
    },
    "Population Exposure": {
        "Population Distribution (2026)": (
            "estimated_population_2026","Estimated people",
            "WorldPop model-based population estimates."
        ),
        "Potential Population Exposure": (
            "high_relative_population","Estimated people",
            "Estimated population within high relative susceptibility zones."
        ),
        "Population Exposure Share": (
            "high_relative_population_pct","%",
            "Share of estimated ward population within high relative susceptibility zones."
        )
    },
    "Infrastructure Exposure": {
        "Potential Road Exposure": (
            "high_relative_road_km","km",
            "Mapped road length overlapping high relative susceptibility zones."
        ),
        "Potential Building Exposure": (
            "high_relative_building_area_m2","m²",
            "Mapped building footprint area overlapping high relative susceptibility zones."
        ),
        "Potential Critical Facility Exposure": (
            "high_relative_facilities","Mapped records",
            "Mapped facility records within high relative susceptibility zones."
        )
    },
    "Data Reliability": {
        "Model Reliability Warnings": (
            "reliability_warning_pct","%",
            "Share of modelled cells flagged for limited support or extrapolation."
        ),
        "Model Coverage": (
            "modelled_coverage_pct","%",
            "Percentage of ward analytical cells with model predictions."
        ),
        "Model Variability": (
            "mean_occurrence_variability","Score variability",
            "Variation in occurrence scores across spatial model folds."
        )
    }
}

@st.cache_data(show_spinner=False)
def read_geo(path,stamp):
    return gpd.read_file(path).to_crs(4326)

def load(path):
    return read_geo(str(path),path.stat().st_mtime_ns)

def render(theme=None):
    path = (
        PROCESSED / "integrated_exposure" /
        "82_integrated_ward_exposure.gpkg"
    )

    if not path.exists():
        st.warning("Integrated ward database unavailable.")
        return

    wards = load(path)

    st.subheader("Citywide Flood & Emergency Intelligence")

    available = {
        category:{
            label:spec for label,spec in options.items()
            if spec[0] in wards.columns
        }
        for category,options in LAYERS.items()
    }

    available = {
        k:v for k,v in available.items() if v
    }

    if not available:
        st.warning("No supported map attributes found.")
        return

    a,b,c = st.columns([1,1.5,1])

    category = a.selectbox(
        "Category",list(available),key="gs_map_category"
    )

    layer = b.selectbox(
        "Map layer",list(available[category]),
        key=f"gs_map_layer_{category}"
    )

    basemap = c.selectbox(
        "Basemap",
        ["Light","Street","Dark"],
        key="gs_map_basemap"
    )

    field,unit,description = available[category][layer]

    x,y,z,w = st.columns(4)

    opacity = x.slider(
        "Opacity",0.1,1.0,0.75,0.05,
        key="gs_map_opacity"
    )

    boundaries = y.checkbox(
        "Ward boundaries",True,key="gs_map_wards"
    )

    roads = z.checkbox(
        "Road network",False,key="gs_map_roads"
    )

    drainage = w.checkbox(
        "Drainage network",False,key="gs_map_drainage"
    )

    facilities = st.checkbox(
        "Critical facilities",False,key="gs_map_facilities"
    )

    tiles = {
        "Light":"CartoDB positron",
        "Street":"OpenStreetMap",
        "Dark":"CartoDB dark_matter"
    }

    m = folium.Map(
        location=[26.1481,91.7548],
        zoom_start=12,
        tiles=tiles[basemap],
        control_scale=True
    )

    values = pd.to_numeric(
        wards[field],errors="coerce"
    ).replace([np.inf,-np.inf],np.nan)

    valid = values.dropna()

    if valid.empty:
        st.warning("No valid observations for this layer.")
        return

    lo,hi = float(valid.min()),float(valid.max())

    palette = (
        ["#F7FBFF","#C6DBEF","#6BAED6","#2171B5","#08306B"]
        if category=="Population Exposure"
        else ["#FFFFCC","#FED976","#FD8D3C","#E31A1C","#800026"]
    )

    scale = cm.LinearColormap(
        palette,vmin=lo,vmax=hi if hi>lo else lo+1,
        caption=f"{layer} · {unit}"
    )

    display = wards[["ward_number","geometry"]].copy()
    display["value"] = values
    display["display_value"] = values.map(
        lambda v:f"{v:,.2f} {unit}" if pd.notna(v) else "Unavailable"
    )

    def style(feature):
        v = feature["properties"].get("value")
        color = "#B8B8B8" if v is None else scale(v)
        return {
            "fillColor":color,
            "fillOpacity":opacity,
            "color":"#555555",
            "weight":1 if boundaries else 0
        }

    folium.GeoJson(
        display,
        name=layer,
        style_function=style,
        highlight_function=lambda f:{
            "weight":3,"color":"#007AFF"
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["ward_number","display_value"],
            aliases=["Ward:",f"{layer}:"],
            sticky=True
        ),
        popup=folium.GeoJsonPopup(
            fields=["ward_number","display_value"],
            aliases=["Ward:",f"{layer}:"]
        )
    ).add_to(m)

    scale.add_to(m)

    for selected,name,color in [
        (roads,"roads","#555555"),
        (drainage,"drainage","#007AFF")
    ]:
        p = RAW / "infrastructure" / f"{name}.gpkg"

        if selected and p.exists():
            g = load(p)
            g = g[["geometry"]].copy()

            g.geometry = g.geometry.simplify(
                0.00003,preserve_topology=True
            )

            folium.GeoJson(
                g,name=name.title(),
                style_function=lambda f,c=color:{
                    "color":c,"weight":1.5,"opacity":0.8
                }
            ).add_to(m)

    if facilities:
        p = (
            PROCESSED / "integrated_exposure" /
            "81_critical_infrastructure_exposure.gpkg"
        )

        if p.exists():
            from folium.plugins import MarkerCluster

            cluster = MarkerCluster(
                name="Critical facilities"
            ).add_to(m)

            for _,r in load(p).iterrows():
                if r.geometry is None or r.geometry.is_empty:
                    continue

                point = r.geometry.representative_point()

                folium.CircleMarker(
                    [point.y,point.x],
                    radius=4,color="#007AFF",
                    fill=True,fill_opacity=0.9,
                    tooltip=str(r.get("dataset","Facility"))
                ).add_to(cluster)

    folium.LayerControl(collapsed=True).add_to(m)

    bounds = wards.total_bounds
    m.fit_bounds([
        [bounds[1],bounds[0]],
        [bounds[3],bounds[2]]
    ])

    st_folium(
        m,height=590,width=None,
        returned_objects=[],
        key=f"gs_citywide_{category}_{layer}"
    )

    st.caption(
        f"{description} Grey represents unavailable data. "
        "Source: G-SAFE integrated ward database."
    )

    selected_ward = st.selectbox(
        "Explore municipal ward",
        sorted(wards.ward_number.unique()),
        format_func=lambda n:f"Ward {n}",
        key="gs_citywide_selected_ward"
    )

    r = wards.loc[
        wards.ward_number==selected_ward
    ].iloc[0]

    cols = st.columns(4)

    metrics = [
        ("Estimated population","estimated_population_2026"),
        ("High-susceptibility area (km²)","high_relative_area_km2"),
        ("Potential road exposure (km)","high_relative_road_km"),
        ("Potential population exposure","high_relative_population")
    ]

    for col,(label,key) in zip(cols,metrics):
        v = r.get(key,np.nan)
        col.metric(
            label,
            f"{v:,.1f}" if pd.notna(v) else "Unavailable"
        )

    if enabled():
        with st.container(border=True):
            st.markdown("#### Understanding this map")
            st.write(description)
            st.write(
                "Select a ward to inspect its indicators. "
                "Darker colours represent larger values of the selected "
                "indicator, not necessarily greater immediate danger."
            )
            st.caption(
                "Susceptibility and exposure are analytical estimates, "
                "not verified current inundation or evacuation orders."
            )

    export = wards.drop(columns="geometry").to_csv(index=False)

    st.download_button(
        "Download ward statistics",
        export,
        file_name="GSAFE_ward_statistics.csv",
        mime="text/csv",
        key="gs_citywide_download"
    )
