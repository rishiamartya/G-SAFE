from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    transform_bounds,
    Resampling
)
from rasterio.features import geometry_mask

import folium
from folium.plugins import (
    Fullscreen, MousePosition, MeasureControl
)

from streamlit_folium import st_folium
import streamlit as st

from matplotlib import colormaps
from matplotlib.colors import to_rgba

from dashboard.data import wards

CLASSES = {
    1: ("Very low", "#1A9850"),
    2: ("Low", "#91CF60"),
    3: ("Moderate", "#FEE08B"),
    4: ("High", "#FC8D59"),
    5: ("Very high", "#D73027")
}


@st.cache_data(show_spinner=False, max_entries=16)
def raster_data(path, band, modified, max_size=1600):

    with rasterio.open(path) as src:

        transform, width, height = (
            calculate_default_transform(
                src.crs,
                "EPSG:3857",
                src.width,
                src.height,
                *src.bounds
            )
        )

        scale = max(
            width/max_size,
            height/max_size,
            1
        )

        if scale > 1:

            new_width = max(1, int(width/scale))
            new_height = max(1, int(height/scale))

            transform = transform * rasterio.Affine.scale(
                width/new_width,
                height/new_height
            )

            width, height = new_width, new_height

        arr = np.full(
            (height, width),
            np.nan,
            dtype="float32"
        )

        reproject(
            source=rasterio.band(src, band),
            destination=arr,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs="EPSG:3857",
            dst_nodata=np.nan,
            resampling=Resampling.nearest
        )

        g = wards().to_crs("EPSG:3857")

        if not g.empty:

            mask = geometry_mask(
                g.geometry,
                out_shape=arr.shape,
                transform=transform,
                invert=True
            )

            arr[~mask] = np.nan

        bounds = rasterio.transform.array_bounds(
            height, width, transform
        )

        west, south, east, north = transform_bounds(
            "EPSG:3857",
            "EPSG:4326",
            *bounds
        )

    return arr, [[south, west], [north, east]]


def read_layer(path, band):

    path = Path(path)

    return raster_data(
        str(path),
        band,
        path.stat().st_mtime_ns
    )


def base_map(theme):

    m = folium.Map(
        location=[26.1481, 91.7548],
        zoom_start=12,
        tiles=None,
        control_scale=True,
        prefer_canvas=True
    )

    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="&copy; OpenStreetMap contributors",
        name="OpenStreetMap",
        max_zoom=19
    ).add_to(m)

    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/ArcGIS/rest/"
            "services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="Tiles &copy; Esri and imagery contributors",
        name="Satellite imagery",
        max_zoom=19,
        show=False
    ).add_to(m)

    Fullscreen().add_to(m)

    MousePosition(
        position="bottomleft",
        separator=" | ",
        prefix="Lat / Lon:",
        num_digits=5
    ).add_to(m)

    MeasureControl(
        primary_length_unit="meters",
        primary_area_unit="sqmeters"
    ).add_to(m)

    return m


def add_wards(m, theme):

    g = wards()

    if g.empty:
        return

    folium.GeoJson(
        g[["ward_number", "geometry"]],
        name="Municipal wards",
        style_function=lambda f: {
            "color": "#334155",
            "weight": 1.0,
            "fillOpacity": 0
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["ward_number"],
            aliases=["Ward"]
        )
    ).add_to(m)


def add_raster(
    m, path, band, name,
    classes=None,
    cmap="YlOrRd",
    limits=None,
    opacity=0.85
):

    path = Path(path)

    if not path.exists():
        st.warning(f"Unavailable raster: {path.name}")
        return False

    arr, bounds = read_layer(path, band)

    valid = np.isfinite(arr) & (arr != -9999)

    rgba = np.zeros(
        (*arr.shape, 4),
        dtype=np.uint8
    )

    if classes:

        for code, (_, color) in classes.items():

            rgba[valid & (arr == code)] = (
                np.array(to_rgba(color))*255
            ).astype(np.uint8)

    elif valid.any():

        low, high = limits or (
            float(arr[valid].min()),
            float(arr[valid].max())
        )

        scaled = np.clip(
            (arr-low)/max(high-low, 1e-9),
            0, 1
        )

        rgba = (
            colormaps[cmap](
                np.nan_to_num(scaled)
            )*255
        ).astype(np.uint8)

        rgba[~valid, 3] = 0

    folium.raster_layers.ImageOverlay(
        image=rgba,
        bounds=bounds,
        name=name,
        opacity=opacity,
        pixelated=True,
        mercator_project=False
    ).add_to(m)

    return True


def legend(m, entries, title):

    rows = "".join(
        f'<div style="margin:6px 0">'
        f'<span style="display:inline-block;'
        f'width:15px;height:15px;background:{color};'
        f'margin-right:8px;border:1px solid #999;'
        f'vertical-align:middle"></span>'
        f'{label}</div>'
        for label, color in entries
    )

    m.get_root().html.add_child(
        folium.Element(f"""
        <div style="
            position:absolute;
            bottom:55px;
            right:12px;
            z-index:9999;
            background:#ffffff;
            color:#1d1d1f;
            padding:14px;
            border-radius:12px;
            box-shadow:0 3px 18px #0003;
            font:13px Arial,sans-serif">
            <b>{title}</b>{rows}
        </div>
        """)
    )


def display(m, key, height=580):

    folium.LayerControl(
        collapsed=True
    ).add_to(m)

    st_folium(
        m,
        key=key,
        height=height,
        use_container_width=True,
        returned_objects=[]
    )


def flood_map(path, theme, key, annual=False):

    path = Path(path)

    if not path.exists():
        st.warning("Historical raster unavailable.")
        return

    observed, bounds = read_layer(path, 1)
    usable, _ = read_layer(path, 2)

    detected, _ = read_layer(
        path, 3 if annual else 4
    )

    valid = np.isfinite(observed)

    classification = np.full(
        observed.shape,
        -1,
        dtype=np.int8
    )

    classification[valid] = 0

    classification[
        valid & (observed == 1)
    ] = 1

    classification[
        valid & (usable == 1)
    ] = 2

    classification[
        valid & (usable == 1) & (detected == 1)
    ] = 3

    classes = {
        0: ("Unobserved", "#D1D5DB"),
        1: ("Observed but unmappable", "#64748B"),
        2: ("Mappable, no candidate detection", "#C7E5C2"),
        3: ("Candidate flood detection", "#007AFF")
    }

    rgba = np.zeros(
        (*classification.shape, 4),
        dtype=np.uint8
    )

    for code, (_, color) in classes.items():

        rgba[classification == code] = (
            np.array(to_rgba(color))*255
        ).astype(np.uint8)

    m = base_map(theme)

    folium.raster_layers.ImageOverlay(
        image=rgba,
        bounds=bounds,
        name="SAR evidence",
        opacity=0.85,
        pixelated=True,
        mercator_project=False
    ).add_to(m)

    add_wards(m, theme)

    legend(
        m,
        list(classes.values()),
        "Historical SAR evidence"
    )

    display(m, key)

    st.caption(
        "Source: 10 m Sentinel-1 analytical raster. "
        "Web Mercator display uses nearest-neighbour "
        "resampling and municipal masking. "
        "No candidate detection does not establish flood absence."
    )
