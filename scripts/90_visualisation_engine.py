import sys
import json
import time
import gc
import argparse
from pathlib import Path

sys.path.insert(
    0,str(Path(__file__).resolve().parents[1])
)

from plot_style import *

import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.warp import (
    calculate_default_transform,
    reproject,Resampling
)

from rasterio.features import geometry_mask
from rasterio.transform import array_bounds
from matplotlib.colors import ListedColormap,BoundaryNorm,TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PIL import Image
from tqdm import tqdm

from config import (
    RAW,PROCESSED,HISTORICAL,
    LIVE,REPORTS,OUTPUTS
)

parser = argparse.ArgumentParser()
parser.add_argument("--force",action="store_true")
args = parser.parse_args()

START = time.time()

OUT = OUTPUTS/"publication_figures"
GEO = PROCESSED/"geoai"
REF = GEO/"refined_outputs"
SPATIAL = GEO/"spatial_outputs"
DB = PROCESSED/"final_predictor_database"
REC = HISTORICAL/"06_flood_recurrence"
EXP = PROCESSED/"integrated_exposure"

NOTE = (
    "Experimental SAR detection evidence; "
    "not independently validated flood extent or probability."
)

tasks = []
inventory = []
failures = []

print("="*78)
print("STEP 90 | DejaVu Sans PUBLICATION VISUALISATION ENGINE")
print("="*78)

meta = json.loads(
    (REPORTS/"85_scenario_metadata.json").read_text()
)

assert meta["status"] == "EXPERIMENTAL_SCENARIO_BACKEND_READY"
assert meta["scientific_adoption_hold_preserved"]

wards = gpd.read_file(
    PROCESSED/"working_boundaries/guwahati_wards.gpkg"
).to_crs(4326)

boundary = wards.dissolve()
BOUNDS = boundary.total_bounds

assert len(wards)==60

def register(category,name,fn):
    tasks.append((category,name,fn))

def export(fig,category,name,source,note=""):
    save(fig,OUT/category,name,source,note)

def csv(name):
    return pd.read_csv(REPORTS/name)

def read_raster(path,band=1):

    with rasterio.open(path) as src:

        data = src.read(
            band,masked=True
        ).astype(np.float32).filled(np.nan)

        data[~np.isfinite(data)] = np.nan

        transform,width,height = calculate_default_transform(
            src.crs,"EPSG:4326",
            src.width,src.height,*src.bounds
        )

        dest = np.full(
            (height,width),np.nan,dtype=np.float32
        )

        reproject(
            source=data,
            destination=dest,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.nearest
        )

    inside = geometry_mask(
        boundary.geometry,
        out_shape=dest.shape,
        transform=transform,
        invert=True
    )

    dest[~inside] = np.nan

    west,south,east,north = array_bounds(
        height,width,transform
    )

    return dest,inside,(west,east,south,north)

def outlines(ax):

    wards.boundary.plot(
        ax=ax,color="#505050",
        linewidth=0.35,alpha=0.75
    )

    boundary.boundary.plot(
        ax=ax,color=DARK,linewidth=1.5
    )

def raster_map(
    path,category,name,title,units,source,
    band=1,cmap="viridis",classes=None,
    colors=None,note="",vmin=None,vmax=None,
    symmetric=False
):

    arr,inside,extent = read_raster(path,band)

    assert np.isfinite(arr).any(),f"No valid pixels: {path}"

    fig,ax = figure((12,10))

    boundary.plot(
        ax=ax,color=NODATA,edgecolor="none"
    )

    if classes is not None:

        codes = sorted(classes)

        actual = set(
            np.unique(arr[np.isfinite(arr)]).tolist()
        )

        assert actual.issubset(set(codes)),(
            f"Unrecognised category codes: {actual-set(codes)}"
        )

        mapped = np.full(
            arr.shape,np.nan,dtype=np.float32
        )

        for i,code in enumerate(codes):
            mapped[arr==code] = i

        cm = ListedColormap(colors)
        cm.set_bad((0,0,0,0))

        ax.imshow(
            mapped,extent=extent,origin="upper",
            cmap=cm,
            norm=BoundaryNorm(
                np.arange(len(codes)+1)-0.5,
                len(codes)
            ),
            interpolation="nearest"
        )

        handles = [
            Patch(
                facecolor=color,
                edgecolor="#555555",
                label=classes[code]
            )
            for code,color in zip(codes,colors)
        ]

        handles.append(
            Patch(
                facecolor=NODATA,
                label="No data / unmodelled"
            )
        )

        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.015,1),
            title="Legend",
            fontsize=10
        )

    else:

        cm = plt.get_cmap(cmap).copy()
        cm.set_bad((0,0,0,0))

        kwargs = dict(vmin=vmin,vmax=vmax)

        if symmetric:
            limit = float(np.nanmax(np.abs(arr)))
            limit = max(limit,1e-9)
            kwargs = dict(vmin=-limit,vmax=limit)

        image = ax.imshow(
            arr,extent=extent,
            origin="upper",cmap=cm,
            interpolation="nearest",**kwargs
        )

        cbar = fig.colorbar(
            image,ax=ax,shrink=0.72,pad=0.025
        )

        cbar.set_label(units,fontweight="bold")

        ax.legend(
            handles=[
                Patch(
                    facecolor=NODATA,
                    label="No data / unmodelled"
                )
            ],
            loc="lower right",fontsize=10
        )

    outlines(ax)
    map_style(ax,BOUNDS,title)

    export(fig,category,name,source,note)

def add_map(
    path,category,name,title,units,source,**kwargs
):

    register(
        category,name,
        lambda: raster_map(
            path,category,name,title,
            units,source,**kwargs
        )
    )

def bar_chart(
    data,x,y,category,name,title,xlabel,ylabel,
    source,color=GREEN,note="",horizontal=False
):

    fig,ax = figure(
        (12,10) if horizontal else (12,8)
    )

    d = data[[x,y]].dropna().copy()

    if horizontal:

        d = d.sort_values(y)

        ax.barh(
            d[x].astype(str),d[y],
            color=color,edgecolor=DARK,
            linewidth=0.5
        )

        chart_style(ax,ylabel,xlabel,title)

        ax.grid(axis="y",visible=False)
        ax.grid(axis="x",alpha=0.25,linestyle="--")

    else:

        ax.bar(
            d[x].astype(str),d[y],
            color=color,edgecolor=DARK,
            linewidth=0.5
        )

        chart_style(ax,xlabel,ylabel,title)

        if d[x].astype(str).str.len().max()>10:
            ax.tick_params(axis="x",rotation=25)

    export(fig,category,name,source,note)

def add_bar(
    data,x,y,category,name,title,xlabel,ylabel,
    source,**kwargs
):

    register(
        category,name,
        lambda: bar_chart(
            data,x,y,category,name,title,
            xlabel,ylabel,source,**kwargs
        )
    )

def line_chart(
    data,x,series,category,name,title,
    xlabel,ylabel,source,note=""
):

    fig,ax = figure()

    for i,(column,label) in enumerate(series):

        ax.plot(
            data[x],data[column],
            marker="o",markersize=5,
            color=PALETTE[i%len(PALETTE)],
            label=label
        )

    chart_style(ax,xlabel,ylabel,title)

    if len(series)>1:
        ax.legend()

    export(fig,category,name,source,note)

def add_line(
    data,x,series,category,name,title,
    xlabel,ylabel,source,note=""
):

    register(
        category,name,
        lambda: line_chart(
            data,x,series,category,name,title,
            xlabel,ylabel,source,note
        )
    )

# ============================================================
# 01 | STUDY AREA
# ============================================================

def study_area():

    roads = gpd.read_file(
        RAW/"infrastructure/roads.gpkg"
    ).to_crs(4326)

    drainage = gpd.read_file(
        RAW/"infrastructure/drainage.gpkg"
    ).to_crs(4326)

    roads = gpd.clip(roads,boundary)
    drainage = gpd.clip(drainage,boundary)

    fig,ax = figure((12,10))

    wards.plot(
        ax=ax,color="#EDF3E9",
        edgecolor="#888888",linewidth=0.5
    )

    roads.plot(
        ax=ax,color="#9E8267",
        linewidth=0.35,alpha=0.75
    )

    drainage.plot(
        ax=ax,color=BLUE,linewidth=1.15
    )

    outlines(ax)

    ax.legend(
        handles=[
            Patch(
                facecolor="#EDF3E9",
                edgecolor="#888888",
                label="Municipal wards"
            ),
            Line2D(
                [0],[0],color="#9E8267",
                label="Mapped roads"
            ),
            Line2D(
                [0],[0],color=BLUE,
                label="Mapped waterways"
            )
        ],
        loc="upper left",
        bbox_to_anchor=(1.015,1)
    )

    map_style(
        ax,BOUNDS,
        "Guwahati Municipal Study Area"
    )

    export(
        fig,"01_study_area","study_area",
        "Source: BharatAtlas/OpenCity 2022 wards; OpenStreetMap networks",
        "60 municipal wards | Geographic display: WGS 84"
    )

def ward_numbers():

    fig,ax = figure((12,10))

    wards.plot(
        ax=ax,column="ward_number",
        cmap="tab20",
        edgecolor=DARK,linewidth=0.7
    )

    for row in wards.itertuples():

        p = row.geometry.representative_point()

        ax.text(
            p.x,p.y,str(row.ward_number),
            ha="center",va="center",
            fontsize=8,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.8,pad=0.6
            )
        )

    map_style(
        ax,BOUNDS,
        "Administrative Ward Boundaries"
    )

    export(
        fig,"01_study_area","ward_boundaries",
        "Source: BharatAtlas/OpenCity | 2022 municipal ward boundaries"
    )

register("01_study_area","study_area",study_area)
register("01_study_area","ward_boundaries",ward_numbers)

# ============================================================
# 02 | METEOROLOGICAL INTELLIGENCE
# ============================================================

weather = pd.read_parquet(
    PROCESSED/"03_01_hourly_weather.parquet"
)

weather["time"] = pd.to_datetime(weather.time)

if weather.time.dt.tz is None:
    weather["time"] = weather.time.dt.tz_localize(
        "Asia/Kolkata"
    )
else:
    weather["time"] = weather.time.dt.tz_convert(
        "Asia/Kolkata"
    )

weather["year"] = weather.time.dt.year
weather["month"] = weather.time.dt.month

monsoon = weather[
    weather.month.isin([6,7,8,9])
]

rain = monsoon.groupby(
    "year"
).precipitation.sum().reset_index()

add_bar(
    rain,"year","precipitation",
    "02_meteorology","monsoon_rainfall",
    "Historical Monsoon Rainfall",
    "Year","Rainfall (mm)",
    "Source: Open-Meteo ERA5 | June–September 2017–2026",
    color=BLUE
)

monthly = weather.groupby(
    ["year","month"]
).agg(
    rainfall=("precipitation","sum"),
    hours=("precipitation","count")
).reset_index()

monthly["expected_hours"] = pd.to_datetime(
    dict(year=monthly.year,month=monthly.month,day=1)
).dt.days_in_month*24

monthly = monthly[
    monthly.hours==monthly.expected_hours
]

climatology = monthly.groupby(
    "month"
).rainfall.mean().reset_index()

climatology["month_name"] = [
    pd.Timestamp(2020,int(m),1).strftime("%b")
    for m in climatology.month
]

add_bar(
    climatology,"month_name","rainfall",
    "02_meteorology","monthly_climatology",
    "Mean Monthly Rainfall Climatology",
    "Month","Mean monthly rainfall (mm)",
    "Source: Open-Meteo ERA5 | Complete months, 2017–2026",
    color=TEAL
)

thresholds = csv("83_rainfall_thresholds.csv")

add_line(
    thresholds,"duration_hours",
    [
        ("p90_mm","90th percentile"),
        ("p95_mm","95th percentile"),
        ("p99_mm","99th percentile"),
        ("historical_maximum_mm","Historical maximum")
    ],
    "02_meteorology","rainfall_thresholds",
    "Historical Rainfall Accumulation Thresholds",
    "Accumulation duration (hours)","Rainfall (mm)",
    "Source: ERA5 positive monsoon rolling totals, 2017–2026",
    "Empirical percentiles; not official flood warning thresholds."
)

def rainfall_heatmap():

    d = monthly.pivot(
        index="year",columns="month",
        values="rainfall"
    ).reindex(columns=range(1,13))

    fig,ax = figure((12,8))

    cm = plt.get_cmap("YlGnBu").copy()
    cm.set_bad(NODATA)

    im = ax.imshow(
        d.to_numpy(),cmap=cm,aspect="auto"
    )

    ax.set_xticks(
        range(12),
        [
            pd.Timestamp(2020,m,1).strftime("%b")
            for m in range(1,13)
        ]
    )

    ax.set_yticks(
        range(len(d)),d.index.astype(str)
    )

    fig.colorbar(
        im,ax=ax,label="Monthly rainfall (mm)"
    )

    chart_style(
        ax,"Month","Year",
        "Monthly Rainfall Variability"
    )

    ax.grid(False)

    export(
        fig,"02_meteorology","rainfall_heatmap",
        "Source: Open-Meteo ERA5 | 2017–2026",
        "Grey cells indicate incomplete or unavailable months."
    )

register(
    "02_meteorology","rainfall_heatmap",
    rainfall_heatmap
)

# ============================================================
# 03 | HISTORICAL FLOOD DETECTION EVIDENCE
# ============================================================

def annual_detection(year):

    path = (
        HISTORICAL/"05_02_candidate_archive"
        /f"05_02_annual_union_{year}.tif"
    )

    observed,inside,extent = read_raster(path,1)
    mappable,_,_ = read_raster(path,2)
    detected,_,_ = read_raster(path,3)

    valid = (
        inside
        & np.isfinite(observed)
        & np.isfinite(mappable)
        & np.isfinite(detected)
    )

    result = np.full(
        observed.shape,np.nan,dtype=np.float32
    )

    result[valid] = 0
    result[valid&(observed==1)] = 1
    result[valid&(mappable==1)] = 2
    result[valid&(detected==1)] = 3

    fig,ax = figure((12,10))

    colors = [
        "#D4D4D4","#B6A8C9",
        "#E8F0E5","#1464D2"
    ]

    cm = ListedColormap(colors)

    ax.imshow(
        result,extent=extent,
        origin="upper",cmap=cm,
        norm=BoundaryNorm(
            [-0.5,0.5,1.5,2.5,3.5],4
        ),
        interpolation="nearest"
    )

    outlines(ax)

    labels = [
        "Not observed",
        "Observed but excluded",
        "Mappable, no detection",
        "Candidate detection union"
    ]

    ax.legend(
        handles=[
            Patch(facecolor=c,label=l)
            for c,l in zip(colors,labels)
        ],
        loc="upper left",
        bbox_to_anchor=(1.015,1),
        fontsize=10
    )

    map_style(
        ax,BOUNDS,
        f"Monsoon Candidate Detection Evidence — {year}"
    )

    export(
        fig,"03_historical_evidence",
        f"annual_detection_{year}",
        "Source: Sentinel-1 SAR | 10 m source grid | June–September",
        NOTE+" Annual union is not simultaneous inundation."
    )

for year in range(2017,2027):

    register(
        "03_historical_evidence",
        f"annual_detection_{year}",
        lambda y=year: annual_detection(y)
    )

add_map(
    REC/"06_detection_recurrence.tif",
    "03_historical_evidence","detection_recurrence",
    "Historical Candidate Detection Frequency",
    "Detection frequency (%)",
    "Source: Sentinel-1 SAR | 2017–2026 | 10 m source grid",
    band=2,cmap="YlOrRd",note=NOTE
)

add_map(
    REC/"06_detection_recurrence.tif",
    "03_historical_evidence","yearly_detection_frequency",
    "Historical Detected-year Frequency",
    "Detected-year frequency (%)",
    "Source: Sentinel-1 SAR | 2017–2026 | 10 m source grid",
    band=4,cmap="YlOrRd",note=NOTE
)

add_map(
    REC/"06_observation_support.tif",
    "03_historical_evidence","observation_support",
    "Historical Observation Support","",
    "Source: Sentinel-1 SAR | 279 acquisitions | 2017–2026",
    classes={
        0:"No usable observations",
        1:"1–9 observations",
        2:"10–29 observations",
        3:"30+ observations"
    },
    colors=[
        "#A6A6A6","#FEE08B",
        "#74ADD1","#2166AC"
    ]
)

annual = csv("84_annual_scenario_summary.csv")

add_bar(
    annual,"year","candidate_union_area_km2",
    "03_historical_evidence","annual_candidate_area",
    "Annual Candidate Detection Union",
    "Year","Candidate detection area (km²)",
    "Source: Sentinel-1 SAR monsoon archive, 2017–2026",
    color=BLUE,note=NOTE
)

# ============================================================
# 04 | ENVIRONMENTAL PREDICTORS
# ============================================================

FEATURES = {
    "elevation_m":(
        "Elevation","Elevation (m)","terrain","SRTM"
    ),
    "slope_deg":(
        "Terrain Slope","Slope (°)","YlOrBr","SRTM"
    ),
    "aspect_sin":(
        "Aspect Sine Component","Dimensionless",
        "RdBu_r","SRTM"
    ),
    "aspect_cos":(
        "Aspect Cosine Component","Dimensionless",
        "RdBu_r","SRTM"
    ),
    "surface_laplacian_m_inv":(
        "Surface Laplacian","Laplacian (m⁻¹)",
        "RdBu_r","SRTM"
    ),
    "upstream_area_km2":(
        "Upstream Drainage Area","Area (km²)",
        "Blues","MERIT Hydro"
    ),
    "hand_m":(
        "Height Above Nearest Drainage","Height (m)",
        "terrain","MERIT Hydro"
    ),
    "twi":(
        "Topographic Wetness Index","TWI",
        "YlGnBu","SRTM and MERIT Hydro"
    ),
    "log_spi":(
        "Log-transformed Stream Power Index","log(1 + SPI)",
        "magma","SRTM and MERIT Hydro"
    ),
    "drainage_length_density_km_km2":(
        "Mapped Drainage Length Density","km/km²",
        "Blues","OpenStreetMap"
    ),
    "distance_to_drainage_m":(
        "Distance to Mapped Drainage","Distance (m)",
        "viridis","OpenStreetMap"
    ),
    "distance_to_rivers_m":(
        "Distance to Mapped Rivers","Distance (m)",
        "viridis","OpenStreetMap"
    ),
    "built_probability_2026":(
        "Built-up Class Probability — 2026","Model score (0–1)",
        "OrRd","Google Dynamic World"
    ),
    "ndvi_2026":(
        "Vegetation Index — 2026","NDVI",
        "RdYlGn","Sentinel-2"
    ),
    "mean_monsoon_rainfall_mm":(
        "Mean Monsoon Rainfall","Rainfall (mm)",
        "YlGnBu","CHIRPS"
    ),
    "distance_to_roads_m":(
        "Distance to Mapped Roads","Distance (m)",
        "plasma","OpenStreetMap"
    )
}

stack = DB/"67_final_predictor_stack.tif"

with rasterio.open(stack) as src:
    bands = {
        name:i+1
        for i,name in enumerate(src.descriptions)
    }

for feature,(title,units,cmap,source) in FEATURES.items():

    kwargs = {}

    if feature in ["aspect_sin","aspect_cos","ndvi_2026"]:
        kwargs = dict(vmin=-1,vmax=1)

    if feature=="built_probability_2026":
        kwargs = dict(vmin=0,vmax=1)

    if feature=="surface_laplacian_m_inv":
        kwargs = dict(symmetric=True)

    add_map(
        stack,"04_environmental_predictors",
        feature,title,units,
        f"Source: {source} | 100 m analytical grid",
        band=bands[feature],cmap=cmap,
        note=(
            "Analytical grid resolution does not increase "
            "the original source resolution."
        ),
        **kwargs
    )

LULC = {
    0:"Water",
    1:"Trees",
    2:"Grass",
    3:"Flooded vegetation",
    4:"Crops",
    5:"Shrub and scrub",
    6:"Built-up",
    7:"Bare ground",
    8:"Snow and ice"
}

add_map(
    stack,"04_environmental_predictors",
    "lulc_2026","Land Use and Land Cover — 2026","",
    "Source: Google Dynamic World | 100 m analytical grid",
    band=bands["lulc_2026"],
    classes=LULC,
    colors=[
        "#419BDF","#397D49","#88B053",
        "#7A87C6","#E49635","#DFC35A",
        "#C4281B","#A59B8F","#B39FE1"
    ]
)

# OpenLandMap USDA texture product class codes.

SOIL = {
    1:"Clay",
    2:"Silty clay",
    3:"Sandy clay",
    4:"Clay loam",
    5:"Silty clay loam",
    6:"Sandy clay loam",
    7:"Loam",
    8:"Silt loam",
    9:"Sandy loam",
    10:"Silt",
    11:"Loamy sand",
    12:"Sand"
}

add_map(
    stack,"04_environmental_predictors",
    "soil_texture","Surface Soil Texture","",
    "Source: OpenLandMap USDA surface soil texture",
    band=bands["soil_texture"],
    classes=SOIL,
    colors=[
        "#8C2D04","#CC4C02","#EC7014",
        "#FE9929","#FEC44F","#FEE391",
        "#8C6D31","#BD9E39","#D9CE78",
        "#A6761D","#E6C9A8","#FFF4D0"
    ],
    note="Modelled soil product; not locally sampled soil observations."
)

# ============================================================
# 05 | GEOAI MODEL PERFORMANCE
# ============================================================

cv = pd.read_parquet(
    GEO/"70_spatial_cv_predictions.parquet"
)

target = cv.historical_detection_frequency_pct.to_numpy()

model_columns = {
    "XGBoost":"oof_XGB",
    "Random Forest":"oof_RF",
    "Extra Trees":"oof_ET",
    "Two-stage RF":"oof_HURDLE_RF",
    "Nested selection":"oof_nested_selection",
    "Mean baseline":"baseline_mean"
}

metrics = []

for name,column in model_columns.items():

    residual = target-cv[column].to_numpy()

    metrics.append({
        "model":name,
        "RMSE":np.sqrt(np.mean(residual**2)),
        "MAE":np.mean(np.abs(residual)),
        "R2":1-np.sum(residual**2)/np.sum(
            (target-target.mean())**2
        )
    })

metrics = pd.DataFrame(metrics)

for metric in ["RMSE","MAE","R2"]:

    add_bar(
        metrics,"model",metric,
        "05_model_performance",metric.lower(),
        f"Spatial Cross-validation — {metric}",
        "Model",
        (
            "Coefficient of determination (R²)"
            if metric=="R2"
            else f"{metric} (percentage points)"
        ),
        "Source: Five-fold buffered spatial cross-validation",
        color=BLUE,note=NOTE,horizontal=True
    )

def predicted_observed():

    fig,ax = figure()

    prediction = cv.oof_XGB.to_numpy()

    image = ax.hexbin(
        target,prediction,
        gridsize=55,mincnt=1,
        bins="log",cmap="viridis"
    )

    maximum = max(target.max(),prediction.max())
    minimum = min(0,target.min(),prediction.min())

    ax.plot(
        [minimum,maximum],[minimum,maximum],
        "--",color=RED,label="1:1 reference"
    )

    fig.colorbar(image,ax=ax,label="Cell count")

    chart_style(
        ax,
        "Historical candidate detection frequency (%)",
        "Out-of-fold model estimate (%)",
        "XGBoost Spatial Validation"
    )

    ax.legend()

    export(
        fig,"05_model_performance","predicted_observed",
        f"Source: {len(cv):,} spatial validation cells",
        NOTE
    )

register(
    "05_model_performance",
    "predicted_observed",predicted_observed
)

def residual_distribution():

    residual = target-cv.oof_XGB.to_numpy()

    fig,ax = figure()

    ax.hist(
        residual,bins=70,
        color=TEAL,edgecolor="white"
    )

    ax.axvline(
        0,color=RED,linestyle="--",
        label="Zero residual"
    )

    chart_style(
        ax,"Residual (percentage points)",
        "Analytical cell count",
        "Spatial Validation Residual Distribution"
    )

    ax.legend()

    export(
        fig,"05_model_performance",
        "residual_distribution",
        "Source: XGBoost out-of-fold spatial predictions",
        NOTE
    )

register(
    "05_model_performance",
    "residual_distribution",
    residual_distribution
)

add_map(
    SPATIAL/"72_spatial_cv_residual.tif",
    "05_model_performance","spatial_residuals",
    "Spatial Cross-validation Residuals",
    "Residual (percentage points)",
    "Source: Step 72 spatial residual raster | 100 m grid",
    cmap="RdBu_r",symmetric=True,
    note="Spatial clustering remains in the model residuals."
)

# ============================================================
# 06 | EXPLAINABLE AI
# ============================================================

importance = csv("71_shap_importance.csv")

importance["label"] = importance.feature.str.replace(
    "_"," "
)

add_bar(
    importance,"label","importance_pct",
    "06_explainability","shap_importance",
    "Grouped SHAP Feature Importance",
    "Environmental predictor",
    "Relative SHAP importance (%)",
    "Source: XGBoost TreeSHAP | 17,363 modelled cells",
    color=GREEN,horizontal=True,
    note="SHAP explains raw XGBoost outputs before clipping."
)

permutation = csv("71_permutation_importance.csv")

permutation["label"] = permutation.feature.str.replace(
    "_"," "
)

def permutation_plot():

    d = permutation.sort_values(
        "mean_rmse_increase"
    )

    fig,ax = figure((12,10))

    ax.barh(
        d.label,d.mean_rmse_increase,
        xerr=d.std_rmse_increase,
        color=[
            GREEN if v>=0 else ORANGE
            for v in d.mean_rmse_increase
        ],
        capsize=3
    )

    ax.axvline(0,color=DARK,linewidth=1)

    chart_style(
        ax,
        "Mean RMSE increase (percentage points)",
        "Environmental predictor",
        "Held-out Spatial Permutation Importance"
    )

    export(
        fig,"06_explainability","permutation_importance",
        "Source: Five spatial folds; three permutations per predictor",
        "Error bars show the reported standard deviation."
    )

register(
    "06_explainability",
    "permutation_importance",
    permutation_plot
)

def shap_beeswarm():

    import shap

    values = pd.read_parquet(
        SPATIAL/"71_grouped_shap_values.parquet"
    )

    features = pd.read_parquet(
        DB/"69_experimental_model_features.parquet"
    ).set_index("cell_id")

    names = importance.feature.tolist()

    data = features.loc[
        values.cell_id,names
    ].to_numpy(dtype=float)

    for feature in ["lulc_2026","soil_texture"]:
        if feature in names:
            data[:,names.index(feature)] = np.nan

    explanation = shap.Explanation(
        values=values[names].to_numpy(),
        data=data,
        feature_names=[
            n.replace("_"," ") for n in names
        ]
    )

    shap.plots.beeswarm(
        explanation,
        max_display=18,
        show=False,
        plot_size=(12,10),
        group_remaining_features=False
    )

    fig = plt.gcf()
    ax = fig.axes[0]

    ax.set_title(
        "Grouped SHAP Contribution Distribution",
        pad=20
    )

    ax.set_xlabel(
        "SHAP contribution to raw model output"
    )

    export(
        fig,"06_explainability","shap_beeswarm",
        "Source: XGBoost TreeSHAP | 17,363 cells",
        "Categorical feature colours suppressed; contributions explain raw predictions."
    )

register(
    "06_explainability",
    "shap_beeswarm",shap_beeswarm
)

def dependence(feature):

    data = pd.read_parquet(
        DB/"69_experimental_model_features.parquet"
    )

    values = pd.read_parquet(
        SPATIAL/"71_grouped_shap_values.parquet"
    )

    merged = values[
        ["cell_id",feature]
    ].merge(
        data[["cell_id",feature]],
        on="cell_id",
        suffixes=("_shap","_value"),
        validate="one_to_one"
    )

    fig,ax = figure()

    ax.scatter(
        merged[f"{feature}_value"],
        merged[f"{feature}_shap"],
        s=8,alpha=0.28,
        color=TEAL,
        edgecolors="none",
        rasterized=True
    )

    ax.axhline(
        0,color=DARK,
        linestyle="--",linewidth=1
    )

    title,units,_,_ = FEATURES.get(
        feature,(feature,feature,"","")
    )

    chart_style(
        ax,units,"SHAP contribution",
        f"SHAP Dependence — {title}"
    )

    export(
        fig,"06_explainability",
        f"dependence_{feature}",
        "Source: XGBoost TreeSHAP | 100 m predictor database",
        "Model association, not a causal effect."
    )

for feature in importance.nlargest(
    5,"importance_pct"
).feature:

    register(
        "06_explainability",
        f"dependence_{feature}",
        lambda f=feature: dependence(f)
    )

# ============================================================
# 07 | RELATIVE SUSCEPTIBILITY
# ============================================================

add_map(
    REF/"73_refined_susceptibility.tif",
    "07_susceptibility","refined_susceptibility",
    "Relative Flood Detection Susceptibility","",
    "Source: Complementary two-stage Random Forest | 100 m grid",
    classes={
        1:"Very Low",
        2:"Low",
        3:"Moderate",
        4:"High",
        5:"Very High"
    },
    colors=SUS_COLORS,
    note="Relative score classes; not predicted inundation extent."
)

refined_layers = [
    (
        "73_detection_occurrence_score",
        "Relative Detection Occurrence Score",
        "Model score (0–1)","YlOrRd"
    ),
    (
        "73_expected_detection_frequency",
        "Expected Candidate Detection Frequency",
        "Frequency (%)","YlOrRd"
    ),
    (
        "73_conditional_detection_frequency",
        "Conditional Candidate Detection Frequency",
        "Frequency (%)","magma"
    )
]

for name,title,units,cmap in refined_layers:

    add_map(
        REF/f"{name}.tif",
        "07_susceptibility",name,title,units,
        "Source: Complementary two-stage Random Forest | 100 m grid",
        cmap=cmap,note=NOTE
    )

add_map(
    SPATIAL/"72_modelled_detection_frequency.tif",
    "07_susceptibility","xgboost_frequency",
    "XGBoost Modelled Detection Frequency",
    "Modelled frequency (%)",
    "Source: Selected XGBoost regression model | 100 m grid",
    cmap="YlOrRd",note=NOTE
)

classes = csv("73_refined_class_summary.csv")

# Derive class areas directly from the final spatial table.

pred = pd.read_parquet(
    REF/"73_refined_spatial_predictions.parquet"
)

class_area = pred.groupby(
    "refined_susceptibility_label"
).size().reset_index(name="cells")

class_area["area_km2"] = class_area.cells*0.01

add_bar(
    class_area,"refined_susceptibility_label","area_km2",
    "07_susceptibility","class_area",
    "Area Distribution of Relative Susceptibility Classes",
    "Relative susceptibility class","Modelled area (km²)",
    "Source: Step 73 complementary Random Forest | 100 m cells",
    color=ORANGE,
    note="Classes are relative score groups, not inundation predictions."
)

# ============================================================
# 08 | RELIABILITY AND MODEL VARIABILITY
# ============================================================

for name,title,units in [
    (
        "73_occurrence_variability",
        "Spatial Model Occurrence Variability",
        "Score standard deviation"
    ),
    (
        "73_frequency_variability",
        "Spatial Model Frequency Variability",
        "Standard deviation (percentage points)"
    )
]:

    add_map(
        REF/f"{name}.tif",
        "08_reliability",name,title,units,
        "Source: Five spatial fold models | 100 m grid",
        cmap="Purples",
        note="Model variability is not a calibrated confidence interval."
    )

for name,title in [
    (
        "72_extrapolation_warning",
        "Model Extrapolation Warning"
    ),
    (
        "72_reliability_warning",
        "Model Reliability Warning"
    )
]:

    add_map(
        SPATIAL/f"{name}.tif",
        "08_reliability",name,title,"",
        "Source: GeoAI feature and observation-support diagnostics",
        classes={0:"Not flagged",1:"Warning"},
        colors=["#DDEBDD","#D73027"],
        note="Not flagged does not establish independent model validity."
    )

add_map(
    SPATIAL/"72_historical_observation_support.tif",
    "08_reliability","historical_observation_support",
    "Historical Observation Support",
    "Valid pixel observations",
    "Source: Aggregated Sentinel-1 observation counts | 100 m grid",
    cmap="Blues"
)

# ============================================================
# 09 | POPULATION AND INFRASTRUCTURE EXPOSURE
# ============================================================

city = csv("82_citywide_exposure_summary.csv")

exposure_fields = [
    (
        "estimated_population_2026",
        "Population Exposure by Relative Susceptibility",
        "Estimated population",GREEN,
        "WorldPop R2025A"
    ),
    (
        "mapped_building_area_km2",
        "Mapped Building Footprint Exposure",
        "Mapped footprint area (km²)",ORANGE,
        "Google Open Buildings"
    ),
    (
        "mapped_road_length_km",
        "Road Network Exposure",
        "Mapped road length (km)",BLUE,
        "OpenStreetMap"
    ),
    (
        "mapped_facility_records",
        "Critical Infrastructure Exposure",
        "Mapped facility records",PURPLE,
        "OpenStreetMap"
    )
]

for column,title,units,color,source in exposure_fields:

    add_bar(
        city,"class_name",column,
        "09_exposure",column,title,
        "Relative susceptibility class",units,
        f"Source: {source}; Step 73 relative susceptibility",
        color=color,
        note="Spatial overlap with relative classes, not confirmed flood exposure."
    )

add_map(
    PROCESSED/"exposure_database/open_buildings_coverage_pct.tif",
    "09_exposure","building_coverage",
    "Mapped Building Footprint Coverage",
    "Mapped footprint coverage (%)",
    "Source: Google Open Buildings v3 | 100 m aggregation",
    cmap="OrRd",vmin=0,vmax=100,
    note="Approximate mapped footprint coverage; local completeness unverified."
)

add_map(
    RAW/"supplementary/worldpop_r2025a_2026.tif",
    "09_exposure","population_2026",
    "Estimated Population Distribution — 2026",
    "Estimated population per source cell",
    "Source: WorldPop R2025A | Native population grid",
    cmap="magma",
    note="Modelled population estimates, not census enumeration."
)

def road_exposure_map():

    roads = gpd.read_file(
        EXP/"81_road_exposure_segments.gpkg"
    ).to_crs(4326)

    fig,ax = figure((12,10))

    wards.plot(
        ax=ax,color="#F3F3F3",
        edgecolor="#BDBDBD",linewidth=0.4
    )

    colors = {0:GREY}

    colors.update({
        i+1:c for i,c in enumerate(SUS_COLORS)
    })

    for code,color in colors.items():

        d = roads[
            roads.susceptibility_class==code
        ]

        if len(d):
            d.plot(
                ax=ax,color=color,
                linewidth=0.65
            )

    outlines(ax)

    labels = [
        "Unmodelled","Very Low","Low",
        "Moderate","High","Very High"
    ]

    ax.legend(
        handles=[
            Line2D(
                [0],[0],color=colors[i],
                label=label
            )
            for i,label in enumerate(labels)
        ],
        loc="upper left",
        bbox_to_anchor=(1.015,1)
    )

    map_style(
        ax,BOUNDS,
        "Road Network Relative Susceptibility Exposure"
    )

    export(
        fig,"09_exposure","road_exposure_map",
        "Source: OpenStreetMap road segments and Step 73 susceptibility",
        "Road overlap with relative classes; not confirmed road flooding."
    )

register(
    "09_exposure","road_exposure_map",
    road_exposure_map
)

def facilities_map():

    facilities = gpd.read_file(
        EXP/"81_critical_infrastructure_exposure.gpkg"
    ).to_crs(4326)

    fig,ax = figure((12,10))

    wards.plot(
        ax=ax,color="#F3F3F3",
        edgecolor="#BDBDBD",linewidth=0.4
    )

    for i,(name,d) in enumerate(
        facilities.groupby("dataset")
    ):

        d.plot(
            ax=ax,color=PALETTE[i%len(PALETTE)],
            markersize=14,alpha=0.8,
            edgecolor="white",linewidth=0.2,
            label=name.replace("_"," ").title()
        )

    outlines(ax)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.015,1),
        fontsize=10
    )

    map_style(
        ax,BOUNDS,
        "Mapped Critical Infrastructure Distribution"
    )

    export(
        fig,"09_exposure","critical_infrastructure_map",
        "Source: OpenStreetMap | Six infrastructure categories",
        "Mapped facility records; completeness and shelter suitability unverified."
    )

register(
    "09_exposure",
    "critical_infrastructure_map",
    facilities_map
)

# ============================================================
# 10 | HISTORICAL SCENARIO INTELLIGENCE
# ============================================================

add_line(
    annual,"year",
    [
        (
            "historical_population_overlap",
            "Population of scenario year"
        ),
        (
            "population_2026_scenario_overlap",
            "2026 population"
        )
    ],
    "10_scenario_intelligence","population_scenarios",
    "Historical Detection Footprint Population Overlap",
    "Scenario year","Estimated population overlap",
    "Source: WorldPop R2025A and Sentinel-1 annual candidate unions",
    "Native-grid centre sampling; not verified affected population."
)

events = csv("84_historical_event_catalogue.csv")

def event_timeline():

    data = events.copy()

    data["date"] = pd.to_datetime(
        data.date_utc,utc=True
    )

    fig,ax = figure((14,8))

    image = ax.scatter(
        data.date,
        data.candidate_detection_area_km2,
        c=data.mappable_area_km2,
        cmap="viridis",s=30,
        edgecolors=DARK,linewidth=0.25
    )

    fig.colorbar(
        image,ax=ax,label="Mappable area (km²)"
    )

    chart_style(
        ax,"Acquisition date",
        "Candidate detection area (km²)",
        "Historical Satellite Detection Timeline"
    )

    export(
        fig,"10_scenario_intelligence","event_timeline",
        "Source: 279 Sentinel-1 monsoon orbit-date acquisitions, 2017–2026",
        NOTE+" Acquisition coverage varies."
    )

register(
    "10_scenario_intelligence",
    "event_timeline",event_timeline
)

def rainfall_detection_relationship():

    d = events.dropna(
        subset=[
            "rainfall_24h_mm",
            "candidate_mappable_pct"
        ]
    )

    fig,ax = figure()

    assert len(d)>0, "No valid matched rainfall records"

    image = ax.scatter(
        d.rainfall_24h_mm,
        d.candidate_mappable_pct,
        c=d.mappable_area_km2,
        cmap="viridis",s=40,
        edgecolors=DARK,linewidth=0.3
    )

    fig.colorbar(
        image,ax=ax,label="Mappable area (km²)"
    )

    chart_style(
        ax,"Antecedent 24-hour rainfall (mm)",
        "Candidate detection / mappable area (%)",
        "Rainfall and Satellite Detection Relationship"
    )

    export(
        fig,"10_scenario_intelligence",
        "rainfall_detection_relationship",
        "Source: ERA5 rainfall and Sentinel-1 acquisition catalogue",
        "Rainfall matched to previous completed UTC day; association is not a forecast."
    )

register(
    "10_scenario_intelligence",
    "rainfall_detection_relationship",
    rainfall_detection_relationship
)

# ============================================================
# 11 | WARD PRIORITISATION
# ============================================================

ward_exp = gpd.read_file(
    EXP/"82_integrated_ward_exposure.gpkg"
).to_crs(4326)

def ward_map(column,title,units,cmap):

    fig,ax = figure((12,10))

    ward_exp.plot(
        ax=ax,column=column,cmap=cmap,
        edgecolor=DARK,linewidth=0.55,
        legend=True,
        legend_kwds=dict(
            label=units,shrink=0.7
        ),
        missing_kwds=dict(
            color=NODATA,label="Unavailable"
        )
    )

    boundary.boundary.plot(
        ax=ax,color=DARK,linewidth=1.5
    )

    map_style(ax,BOUNDS,title)

    export(
        fig,"11_ward_prioritisation",column,
        "Source: Integrated FloodWatch ward database | 60 wards",
        "Experimental relative susceptibility and mapped exposure indicators."
    )

ward_fields = [
    (
        "mean_occurrence_score",
        "Ward-level Mean Detection Occurrence Score",
        "Mean model score (0–1)","YlOrRd"
    ),
    (
        "high_relative_population",
        "Population in High-relative Susceptibility Classes",
        "Estimated population","OrRd"
    ),
    (
        "high_relative_population_pct",
        "Relative Population Exposure by Ward",
        "Population share (%)","YlOrRd"
    ),
    (
        "high_relative_road_km",
        "Road Exposure by Ward",
        "Mapped road length (km)","Blues"
    ),
    (
        "high_relative_building_area_m2",
        "Building Footprint Exposure by Ward",
        "Mapped footprint area (m²)","Oranges"
    ),
    (
        "high_relative_facilities",
        "Critical Infrastructure Exposure by Ward",
        "Mapped facility records","Purples"
    )
]

for column,title,units,cmap in ward_fields:

    register(
        "11_ward_prioritisation",column,
        lambda c=column,t=title,u=units,cm=cmap:
        ward_map(c,t,u,cm)
    )

for column,title,units,color in [
    (
        "high_relative_population",
        "Ward Prioritisation by Relative Population Exposure",
        "Estimated population",RED
    ),
    (
        "high_relative_road_km",
        "Ward Prioritisation by Relative Road Exposure",
        "Mapped road length (km)",BLUE
    ),
    (
        "high_relative_facilities",
        "Ward Prioritisation by Relative Facility Exposure",
        "Mapped facility records",PURPLE
    )
]:

    d = ward_exp.nlargest(15,column).copy()

    d["ward_label"] = (
        "Ward "+d.ward_number.astype(str)
    )

    add_bar(
        d,"ward_label",column,
        "11_ward_prioritisation",
        f"ranking_{column}",
        title,"Municipal ward",units,
        "Source: Integrated FloodWatch exposure database",
        color=color,horizontal=True,
        note="Individual exposure ranking; not a comprehensive flood risk ranking."
    )

# ============================================================
# 12 | LIVE RAINFALL SNAPSHOT
# ============================================================

def live_rainfall():

    data = pd.read_csv(
        LIVE/"85_live_rainfall_context.csv"
    )

    fig,ax = figure()

    durations = sorted(
        data.duration_hours.unique()
    )

    x = np.arange(len(durations))

    for i,period in enumerate(["Recent","Forecast"]):

        d = data[
            data.period==period
        ].set_index("duration_hours").reindex(durations)

        offset = -0.18 if i==0 else 0.18

        ax.bar(
            x+offset,d.rainfall_mm,
            width=0.36,
            color=[BLUE,ORANGE][i],
            label=period
        )

        for j,value in enumerate(d.rainfall_mm):

            if np.isfinite(value):
                ax.annotate(
                    f"{value:.1f}",
                    (x[j]+offset,value),
                    xytext=(0,5),
                    textcoords="offset points",
                    ha="center",fontsize=10
                )
            else:
                ax.annotate(
                    "N/A",
                    (x[j]+offset,0),
                    ha="center",fontsize=9
                )

    ax.set_xticks(
        x,[f"{h} h" for h in durations]
    )

    chart_style(
        ax,"Accumulation duration",
        "Rainfall (mm)",
        "Recent and Forecast Rainfall Snapshot"
    )

    ax.legend()

    export(
        fig,"12_live_surveillance","rainfall_snapshot",
        "Source: Open-Meteo | Step 85 stored rainfall snapshot",
        "Stored snapshot, not a continuously refreshed observation."
    )

register(
    "12_live_surveillance",
    "rainfall_snapshot",live_rainfall
)

# ============================================================
# RENDERING, CACHING AND OUTPUT VALIDATION
# ============================================================

def verify_outputs(png,pdf):

    if not png.exists() or not pdf.exists():
        return False

    if png.stat().st_size==0 or pdf.stat().st_size==0:
        return False

    try:

        with Image.open(png) as image:

            if image.format!="JPEG":
                return False

            dpi = image.info.get("dpi",(0,0))

            if not all(abs(v-DPI)<1 for v in dpi):
                return False

            if image.width<3000 or image.height<3000:
                return False

            image.verify()

        with pdf.open("rb") as handle:
            return handle.read(5)==b"%PDF-"

    except Exception:
        return False

print("\nRegistered figures:",len(tasks))
print("Font:",FONT)
print("JPG resolution:",DPI)
print("Output directory:",OUT)
print("Force regeneration:",args.force)

for category,name,fn in tqdm(
    tasks,desc="Rendering DejaVu Sans publication figures"
):

    directory = OUT/category
    png = OUT/"JPG"/category/f"{name}.jpg"
    pdf = OUT/"PDF"/category/f"{name}.pdf"
    stamp = OUT/".render_cache"/category/f"{name}.render.json"
    stamp.parent.mkdir(parents=True,exist_ok=True)

    try:

        cached = False

        if not args.force and stamp.exists():

            try:
                record = json.loads(stamp.read_text())

                cached = (
                    record.get("font")==FONT
                    and record.get("dpi")==DPI
                    and record.get("regular_font")==Path(REGULAR.fname).name
                    and record.get("bold_font")==Path(BOLD.fname).name
                    and verify_outputs(png,pdf)
                )
            except Exception:
                cached = False

        if not cached:

            stamp.unlink(missing_ok=True)

            fn()

            assert verify_outputs(png,pdf),(
                "Export validation failed"
            )

            stamp.write_text(
                json.dumps({
                    "font":FONT,
                    "dpi":DPI,
                    "regular_font":Path(REGULAR.fname).name,
                    "bold_font":Path(BOLD.fname).name
                },indent=2)
            )

        with Image.open(png) as image:
            width,height = image.size

        inventory.append({
            "category":category,
            "name":name,
            "font":FONT,
            "dpi":DPI,
            "width_px":width,
            "height_px":height,
            "jpg":str(png),
            "pdf":str(pdf),
            "jpg_mb":png.stat().st_size/1e6,
            "pdf_mb":pdf.stat().st_size/1e6,
            "cached":cached
        })

    except Exception as exc:

        failures.append({
            "category":category,
            "name":name,
            "error":str(exc)
        })

        tqdm.write(f"FAILED | {name}: {exc}")

    finally:

        plt.close("all")
        gc.collect()

pd.DataFrame(inventory).to_csv(
    REPORTS/"90_figure_inventory.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["category","name","error"]
).to_csv(
    REPORTS/"90_figure_failures.csv",
    index=False
)

metadata = {
    "step":90,
    "registered_figures":len(tasks),
    "completed_figures":len(inventory),
    "failed_figures":len(failures),
    "cached_figures":sum(
        row["cached"] for row in inventory
    ),
    "font":FONT,
    "regular_font":Path(REGULAR.fname).name,
    "bold_font":Path(BOLD.fname).name,
    "jpg_dpi":DPI,
    "formats":["JPG","PDF"],
    "geographic_display_crs":"EPSG:4326",
    "figure_numbers":False,
    "synthetic_data_created":False,
    "new_downloads":False,
    "scientific_adoption_hold_preserved":True,
    "elapsed_minutes":(time.time()-START)/60,
    "status":(
        "PUBLICATION_FIGURES_COMPLETE"
        if not failures
        else "FIGURE_REVIEW_REQUIRED"
    )
}

(REPORTS/"90_visualisation_metadata.json").write_text(
    json.dumps(metadata,indent=2)
)

print("\n"+"="*78)
print("STEP 90 | DejaVu Sans VISUALISATION ENGINE COMPLETE")
print("Registered figures:",len(tasks))
print("Completed figures:",len(inventory))
print("Failed figures:",len(failures))
print("Cached figures:",metadata["cached_figures"])
print("JPG files:",len(inventory))
print("PDF files:",len(inventory))
print("Font:",FONT)
print("JPG resolution:",DPI)
print("Figure numbers: NO")
print("New downloads: NO")
print("Synthetic data created: NO")
print("Scientific adoption hold preserved: YES")
print("Elapsed minutes:",round((time.time()-START)/60,2))
print("Status:",metadata["status"])
print("Outputs:",OUT)
print("="*78)

if failures:
    print(pd.DataFrame(failures).to_string(index=False))
    sys.exit(1)
