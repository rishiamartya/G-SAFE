from pathlib import Path
from config import *
import streamlit as st
import pandas as pd
import geopandas as gpd
import json

DB = PROCESSED / "news_intelligence"

@st.cache_data(show_spinner=False)
def table(path, modified=None):

    path = Path(path)

    if not path.exists():
        return pd.DataFrame()

    if path.suffix == ".parquet":
        return pd.read_parquet(path)

    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def spatial(path, modified=None):

    path = Path(path)

    if not path.exists():
        return gpd.GeoDataFrame(
            geometry=[], crs="EPSG:4326"
        )

    return gpd.read_file(path).to_crs("EPSG:4326")


def load_table(path):

    path = Path(path)

    return table(
        str(path),
        path.stat().st_mtime_ns if path.exists() else None
    )


def load_spatial(path):

    path = Path(path)

    return spatial(
        str(path),
        path.stat().st_mtime_ns if path.exists() else None
    )


def metadata(path):

    path = Path(path)

    if not path.exists():
        return {}

    return json.loads(path.read_text())


def wards():

    return load_spatial(
        PROCESSED / "working_boundaries"
        / "guwahati_wards.gpkg"
    )


def ward_exposure():

    return load_spatial(
        PROCESSED / "integrated_exposure"
        / "82_integrated_ward_exposure.gpkg"
    )


def news_incidents():

    return load_table(
        DB / "89_ground_incidents.parquet"
    )


def annual_evidence():

    return load_table(
        REPORTS / "06_annual_flood_evidence.csv"
    )


def historical_scenarios():

    return load_table(
        REPORTS / "84_annual_scenario_summary.csv"
    )


def geoai_predictions():

    return load_table(
        PROCESSED / "geoai" / "refined_outputs"
        / "73_refined_spatial_predictions.parquet"
    )


def project_status():

    return {
        "geoai": metadata(
            REPORTS / "70_geoai_metadata.json"
        ),
        "refinement": metadata(
            REPORTS / "73_geoai_refinement_metadata.json"
        ),
        "ground": metadata(
            REPORTS / "89_ground_intelligence_metadata.json"
        ),
        "figures": metadata(
            REPORTS / "90C_final_metadata.json"
        )
    }
