
import sys
import json
import time
from pathlib import Path
from datetime import datetime

import ee
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import osmnx as ox

from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from scipy.ndimage import (
    distance_transform_edt,
    uniform_filter
)
from shapely.geometry import mapping
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 65)
print("FLOODWATCH GUWAHATI")
print("STEP 60 | SPATIAL FEATURE DATABASE")
print("=" * 65)

ee.Initialize(project=GEE_PROJECT)

ENV = RAW / "environmental"
INFRA = RAW / "infrastructure"
DEST = PROCESSED / "spatial_database"

for directory in [ENV, INFRA, DEST]:
    directory.mkdir(parents=True, exist_ok=True)

RES = 100
NODATA = -9999.0

wards = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_wards.gpkg"
).to_crs(CRS_PROJECTED)

boundary = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_boundary.gpkg"
).to_crs(CRS_PROJECTED)

extended = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_extended_aoi.gpkg"
).to_crs(CRS_PROJECTED)

municipal_geom = boundary.geometry.union_all()
extended_geom = extended.geometry.union_all()

xmin, ymin, xmax, ymax = extended.total_bounds

xmin = np.floor(xmin / RES) * RES
ymin = np.floor(ymin / RES) * RES
xmax = np.ceil(xmax / RES) * RES
ymax = np.ceil(ymax / RES) * RES

WIDTH = int((xmax - xmin) / RES)
HEIGHT = int((ymax - ymin) / RES)

SHAPE = (HEIGHT, WIDTH)

TRANSFORM = from_origin(
    xmin, ymax, RES, RES
)

region = ee.Geometry.Rectangle(
    [xmin, ymin, xmax, ymax],
    proj=CRS_PROJECTED,
    geodesic=False
)

aoi_mask = rasterize(
    [(extended_geom, 1)],
    out_shape=SHAPE,
    transform=TRANSFORM,
    fill=0,
    dtype="uint8"
).astype(bool)

municipal_mask = rasterize(
    [(municipal_geom, 1)],
    out_shape=SHAPE,
    transform=TRANSFORM,
    fill=0,
    dtype="uint8"
).astype(bool)

ward_grid = rasterize(
    [
        (geom, int(number))
        for geom, number in zip(
            wards.geometry,
            wards["ward_number"]
        )
    ],
    out_shape=SHAPE,
    transform=TRANSFORM,
    fill=0,
    dtype="uint8"
)

print(f"Analysis grid: {WIDTH} x {HEIGHT}")
print(f"Resolution: {RES} m")
print(f"Municipal cells: {municipal_mask.sum():,}")

features = {}
inventory = []
failures = []


# =====================================================
# COMMON FUNCTIONS
# =====================================================

def save_raster(path, array, name):

    array = np.asarray(array, dtype=np.float32)

    output = np.where(
        np.isfinite(array),
        array,
        NODATA
    ).astype(np.float32)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=HEIGHT,
        width=WIDTH,
        count=1,
        dtype="float32",
        crs=CRS_PROJECTED,
        transform=TRANSFORM,
        nodata=NODATA,
        compress="deflate"
    ) as dst:

        dst.write(output, 1)
        dst.set_band_description(1, name)


def align_raster(path, band=1, method=Resampling.average):

    result = np.full(
        SHAPE, np.nan, dtype=np.float32
    )

    with rasterio.open(path) as src:

        source = src.read(
            band, masked=True
        ).astype(np.float32).filled(np.nan)

        reproject(
            source=source,
            destination=result,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=TRANSFORM,
            dst_crs=CRS_PROJECTED,
            dst_nodata=np.nan,
            resampling=method
        )

    return result


def add_feature(name, array, source, role="predictor"):

    array = np.asarray(
        array, dtype=np.float32
    ).copy()

    array[~aoi_mask] = np.nan
    array[~np.isfinite(array)] = np.nan

    valid = np.isfinite(array) & municipal_mask

    if not valid.any():
        raise ValueError(
            f"No valid municipal values: {name}"
        )

    if name == "surface_water_occurrence":
        role = "supplementary_water_evidence"

    features[name] = array

    save_raster(
        DEST / f"{name}.tif",
        array,
        name
    )

    coverage = (
        100 * valid.sum() / municipal_mask.sum()
    )

    inventory.append({
        "feature": name,
        "source": source,
        "role": role,
        "analysis_resolution_m": RES,
        "municipal_valid_pct": float(coverage),
        "minimum": float(array[valid].min()),
        "maximum": float(array[valid].max())
    })

    print(
        f"[PASS] {name} | "
        f"{coverage:.2f}% coverage",
        flush=True
    )


def download_ee(name, image, scale, method):

    path = ENV / f"{name}.tif"

    if path.exists():

        try:
            with rasterio.open(path) as src:
                assert src.crs is not None
                assert src.count == 1

            print(f"[CACHE] {name}")

            return align_raster(
                path, method=method
            )

        except Exception:
            print(f"[RETRY] Invalid cache: {name}")

    for attempt in range(3):

        temporary = path.with_suffix(".part")

        try:

            url = image.toFloat().getDownloadURL({
                "name": name,
                "region": region,
                "scale": scale,
                "crs": CRS_PROJECTED,
                "format": "GEO_TIFF"
            })

            with requests.get(
                url,
                stream=True,
                timeout=(30, 300)
            ) as response:

                if not response.ok:
                    raise RuntimeError(
                        f"HTTP {response.status_code}: "
                        f"{response.text[:1500]}"
                    )

                total = int(
                    response.headers.get(
                        "Content-Length", 0
                    )
                )

                with temporary.open("wb") as file:

                    with tqdm(
                        total=total or None,
                        desc=name,
                        unit="B",
                        unit_scale=True,
                        leave=False
                    ) as progress:

                        for chunk in response.iter_content(
                            chunk_size=65536
                        ):
                            if chunk:
                                file.write(chunk)
                                progress.update(len(chunk))

            with rasterio.open(temporary) as src:
                assert src.count == 1
                assert src.crs is not None

            temporary.replace(path)

            return align_raster(
                path, method=method
            )

        except Exception as error:

            temporary.unlink(missing_ok=True)

            if attempt == 2:
                raise RuntimeError(
                    f"{name}: {error}"
                )

            time.sleep(3 * (attempt + 1))


def collect(name, image, scale, source,
            method=Resampling.average):

    try:

        array = download_ee(
            name, image, scale, method
        )

        add_feature(name, array, source)

    except Exception as error:

        failures.append({
            "dataset": name,
            "error": str(error)
        })

        print(f"[FAILED] {name}: {error}")


# =====================================================
# 1. TERRAIN AND HYDROLOGICAL PARAMETERS
# =====================================================

print("\n01 | TERRAIN AND HYDROLOGY")

dem = ee.Image(
    "USGS/SRTMGL1_003"
).select("elevation")

terrain = ee.Terrain.products(dem)

slope = terrain.select("slope")
aspect = terrain.select("aspect")

aspect_rad = aspect.multiply(np.pi / 180)

kernel = ee.Kernel.square(
    radius=1,
    units="pixels"
)

ruggedness = dem.reduceNeighborhood(
    reducer=ee.Reducer.stdDev(),
    kernel=kernel
)

curvature_proxy = dem.convolve(
    ee.Kernel.fixed(
        3, 3,
        [
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ],
        1, 1, False
    )
).divide(30 ** 2)

merit = ee.Image("MERIT/Hydro/v1_0_1")

terrain_datasets = [
    (
        "elevation_m", dem, 30,
        "SRTM 30 m"
    ),
    (
        "slope_deg", slope, 30,
        "SRTM terrain derivative"
    ),
    (
        "aspect_sin", aspect_rad.sin(), 30,
        "SRTM aspect sine"
    ),
    (
        "aspect_cos", aspect_rad.cos(), 30,
        "SRTM aspect cosine"
    ),
    (
        "terrain_ruggedness_m", ruggedness, 30,
        "SRTM local elevation standard deviation"
    ),
    (
        "curvature_proxy", curvature_proxy, 30,
        "SRTM discrete Laplacian approximation"
    ),
    (
        "upstream_area_km2",
        merit.select("upa"), 90,
        "MERIT Hydro upstream drainage area"
    ),
    (
        "hand_m",
        merit.select("hnd"), 90,
        "MERIT Hydro height above nearest drainage"
    )
]

for name, image, scale, source in tqdm(
    terrain_datasets,
    desc="Terrain datasets"
):
    collect(name, image, scale, source)

if (
    "upstream_area_km2" in features
    and "slope_deg" in features
):

    contributing_area = np.maximum(
        features["upstream_area_km2"] * 1e6 / RES,
        1.0
    )

    slope_rad = np.deg2rad(
        np.maximum(
            features["slope_deg"], 0.1
        )
    )

    tangent = np.tan(slope_rad)

    twi = np.log(
        contributing_area / tangent
    )

    spi = np.log1p(
        contributing_area * tangent
    )

    add_feature(
        "twi_proxy", twi,
        "MERIT Hydro upstream area and SRTM slope"
    )

    add_feature(
        "log_spi_proxy", spi,
        "MERIT Hydro upstream area and SRTM slope"
    )


# =====================================================
# 2. LAND COVER, VEGETATION, SOIL AND WATER
# =====================================================

print("\n02 | ENVIRONMENTAL PARAMETERS")

# Recent snapshot, not historical land-cover reconstruction.

start = "2026-01-01"
end = "2026-12-01"

dw = (
    ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    .filterBounds(region)
    .filterDate(start, end)
)

print("Dynamic World images:", dw.size().getInfo())

lulc = dw.select("label").mode()

collect(
    "lulc_2026",
    lulc,
    10,
    "Dynamic World 2026 modal land cover",
    Resampling.mode
)

built_fraction = dw.select("built").mean()


built_fraction = (
    built_fraction
    .setDefaultProjection("EPSG:32646", None, 10)
    .reduceResolution(
        reducer=ee.Reducer.mean(),
        maxPixels=1024
    )
    .reproject("EPSG:32646", None, 100)
)

collect(
    "built_probability_2026",
    built_fraction,
    100,
    "Dynamic World mean built-class probability"
)


def mask_sentinel2(image):

    scl = image.select("SCL")

    valid = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(7))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    return image.updateMask(valid)


s2 = (
    ee.ImageCollection(
        "COPERNICUS/S2_SR_HARMONIZED"
    )
    .filterBounds(region)
    .filterDate(start, end)
    .filter(
        ee.Filter.lt(
            "CLOUDY_PIXEL_PERCENTAGE", 80
        )
    )
    .map(mask_sentinel2)
)


def monthly_ndvi(month):

    beginning = ee.Date.fromYMD(2026, month, 1)
    ending = beginning.advance(1, "month")

    collection = s2.filterDate(beginning, ending)

    empty = (
        ee.Image.constant(0)
        .rename("ndvi")
        .selfMask()
    )

    composite = ee.Image(
        ee.Algorithms.If(
            collection.size().gt(0),
            collection.map(
                lambda image: image.normalizedDifference(
                    ["B8", "B4"]
                ).rename("ndvi")
            ).median(),
            empty
        )
    )

    return composite.setDefaultProjection(
        "EPSG:32646", None, 100
    )

monthly = ee.ImageCollection.fromImages(
    ee.List.sequence(1, 11).map(monthly_ndvi)
)

ndvi = monthly.median().rename("ndvi")

collect(
    "ndvi_2026",
    ndvi,
    100,
    "Sentinel-2 median of monthly NDVI composites, 2026"
)


soil = ee.Image(
    "OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02"
).select("b0")

collect(
    "soil_texture",
    soil,
    250,
    "OpenLandMap USDA surface soil texture",
    Resampling.nearest
)

water = ee.Image(
    "JRC/GSW1_4/GlobalSurfaceWater"
).select("occurrence")

collect(
    "surface_water_occurrence",
    water,
    30,
    "JRC Global Surface Water 1984–2021"
)


# =====================================================
# 3. HISTORICAL RAINFALL
# =====================================================

print("\n03 | HISTORICAL RAINFALL")

rainfall_path = (
    RAW / "spatial_rainfall"
    / "chirps_climatology_2017_2026.tif"
)

with rasterio.open(rainfall_path) as src:

    print(
        "Rainfall band descriptions:",
        src.descriptions
    )

    rainfall_band = next(
        (
            i for i, name in enumerate(
                src.descriptions, start=1
            )
            if name and "mean" in name.lower()
        ),
        1
    )

rainfall = align_raster(
    rainfall_path,
    band=rainfall_band,
    method=Resampling.nearest
)

add_feature(
    "mean_monsoon_rainfall_mm",
    rainfall,
    "CHIRPS 2017–2026 monsoon climatology"
)


# =====================================================
# 4. OPENSTREETMAP INFRASTRUCTURE
# =====================================================

print("\n04 | ROADS AND DRAINAGE")

ox.settings.use_cache = True
ox.settings.requests_timeout = 180
ox.settings.cache_folder = str(
    INFRA / "osm_cache"
)

osm_polygon = gpd.GeoSeries(
    [extended_geom],
    crs=CRS_PROJECTED
).to_crs(CRS_GEOGRAPHIC).iloc[0]


def get_lines(name, tags):

    path = INFRA / f"{name}.gpkg"

    if path.exists():

        frame = gpd.read_file(path)

        print(f"[CACHE] {name}: {len(frame):,}")

    else:

        frame = ox.features_from_polygon(
            osm_polygon,
            tags=tags
        )

        frame = frame[
            frame.geometry.geom_type.isin(
                ["LineString", "MultiLineString"]
            )
        ].copy()

        frame = frame.reset_index()

        keep = [
            col for col in [
                "element", "id", "osmid",
                "name", "highway", "waterway",
                "geometry"
            ]
            if col in frame.columns
        ]

        frame = frame[keep]

        for col in frame.columns:
            if col != "geometry":
                frame[col] = frame[col].astype(str)

        frame = frame.to_crs(CRS_PROJECTED)

        frame = gpd.clip(frame, extended_geom)

        frame = frame[
            ~frame.geometry.is_empty
            & frame.geometry.geom_type.isin(
                ["LineString", "MultiLineString"]
            )
        ]

        if frame.empty:
            raise RuntimeError(
                f"No usable OSM lines: {name}"
            )

        frame.to_file(
            path,
            driver="GPKG"
        )

    return frame.to_crs(CRS_PROJECTED)


def line_metrics(frame, prefix):

    mask = rasterize(
        [
            (geom, 1)
            for geom in frame.geometry
            if not geom.is_empty
        ],
        out_shape=SHAPE,
        transform=TRANSFORM,
        all_touched=True,
        fill=0,
        dtype="uint8"
    )

    if not mask.any():
        raise RuntimeError(
            f"No rasterized features: {prefix}"
        )

    distance = distance_transform_edt(
        mask == 0,
        sampling=RES
    )

    # Distance to rasterized network, not exact
    # vector-to-point distance.

    add_feature(
        f"distance_to_{prefix}_m",
        distance,
        f"Current OSM {prefix} network"
    )

    # Network occupancy within approximately 1 km.
    # This is not exact vector length density.

    occupancy = uniform_filter(
        mask.astype(np.float32),
        size=11,
        mode="constant"
    ) * 100

    add_feature(
        f"{prefix}_network_occupancy_pct",
        occupancy,
        f"Current OSM {prefix}, 1.1 km window"
    )


for name, tags in [
    ("roads", {"highway": True}),
    (
        "drainage",
        {
            "waterway": [
                "river", "stream", "canal",
                "drain", "ditch"
            ]
        }
    )
]:

    try:

        frame = get_lines(name, tags)

        print(
            f"[PASS] {name}: "
            f"{len(frame):,} features | "
            f"{frame.length.sum() / 1000:.2f} km"
        )

        line_metrics(frame, name)

        if name == "drainage":

            rivers = frame[
                frame["waterway"] == "river"
            ]

            if not rivers.empty:

                line_metrics(rivers, "rivers")

    except Exception as error:

        failures.append({
            "dataset": name,
            "error": str(error)
        })

        print(f"[FAILED] {name}: {error}")


# =====================================================
# 5. HISTORICAL FLOOD EVIDENCE
# =====================================================

print("\n05 | HISTORICAL FLOOD EVIDENCE")

evidence_path = (
    HISTORICAL / "06_flood_recurrence"
    / "06_observation_detection_counts.tif"
)

# Aggregate numerator and denominator separately.
# Do not average individual recurrence percentages.

observation_count = align_raster(
    evidence_path,
    band=2,
    method=Resampling.sum
)

detection_count = align_raster(
    evidence_path,
    band=4,
    method=Resampling.sum
)

recurrence = np.full(
    SHAPE, np.nan, dtype=np.float32
)

np.divide(
    detection_count * 100,
    observation_count,
    out=recurrence,
    where=observation_count > 0
)

add_feature(
    "historical_detection_frequency_pct",
    recurrence,
    "Experimental Sentinel-1 candidates, 2017–2026",
    role="descriptive_evidence_only"
)

add_feature(
    "historical_valid_pixel_observations",
    observation_count,
    "Sentinel-1 mappable pixel-observation count",
    role="observation_support"
)

add_feature(
    "historical_candidate_pixel_observations",
    detection_count,
    "Sentinel-1 candidate pixel-observation count",
    role="descriptive_evidence_only"
)


# =====================================================
# 6. BUILD SPATIAL FEATURE DATABASE
# =====================================================

print("\n06 | BUILD SPATIAL DATABASE")

rows, cols = np.where(municipal_mask)

eastings = xmin + (cols + 0.5) * RES
northings = ymax - (rows + 0.5) * RES

database = pd.DataFrame({
    "cell_id": [
        f"R{r:04d}_C{c:04d}"
        for r, c in zip(rows, cols)
    ],
    "row": rows,
    "column": cols,
    "easting": eastings,
    "northing": northings,
    "ward_number": ward_grid[rows, cols]
})

for name, array in features.items():
    database[name] = array[rows, cols]

predictors = [
    item["feature"]
    for item in inventory
    if item["role"] == "predictor"
    and item["feature"] != "surface_water_occurrence"
]

database["predictor_complete"] = (
    database[predictors].notna().all(axis=1)
)

geo = gpd.GeoDataFrame(
    database.copy(),
    geometry=gpd.points_from_xy(
        eastings, northings
    ),
    crs=CRS_PROJECTED
)

geographic = geo.to_crs(CRS_GEOGRAPHIC)

database["longitude"] = geographic.geometry.x
database["latitude"] = geographic.geometry.y

database.to_parquet(
    DEST / "09_spatial_features.parquet",
    index=False
)

database.to_csv(
    DEST / "09_spatial_features.csv",
    index=False
)

geo.to_file(
    DEST / "09_spatial_features.gpkg",
    driver="GPKG"
)

pd.DataFrame(inventory).to_csv(
    REPORTS / "09_feature_inventory.csv",
    index=False
)

missing = database.isna().sum().rename(
    "missing_values"
)

missing.to_csv(
    REPORTS / "09_missing_values.csv"
)

# Save predictor stack without historical flood evidence.

with rasterio.open(
    DEST / "09_predictor_stack.tif",
    "w",
    driver="GTiff",
    height=HEIGHT,
    width=WIDTH,
    count=len(predictors),
    dtype="float32",
    crs=CRS_PROJECTED,
    transform=TRANSFORM,
    nodata=NODATA,
    compress="deflate"
) as dst:

    for i, name in enumerate(
        predictors, start=1
    ):

        array = features[name]

        dst.write(
            np.where(
                np.isfinite(array),
                array,
                NODATA
            ).astype(np.float32),
            i
        )

        dst.set_band_description(i, name)


# =====================================================
# 7. VALIDATION AND METADATA
# =====================================================

print("\n07 | FINAL VALIDATION")

assert database["cell_id"].is_unique
assert len(database) == municipal_mask.sum()

complete = int(
    database["predictor_complete"].sum()
)

required = {
    "elevation_m",
    "slope_deg",
    "upstream_area_km2",
    "hand_m",
    "twi_proxy",
    "lulc_2026",
    "ndvi_2026",
    "soil_texture",
    "mean_monsoon_rainfall_mm",
    "distance_to_roads_m",
    "distance_to_drainage_m"
}

missing_required = sorted(
    required - set(predictors)
)

summary = {
    "step": "07-09",
    "timestamp": datetime.now().astimezone().isoformat(),
    "resolution_m": RES,
    "crs": CRS_PROJECTED,
    "grid_cells": len(database),
    "predictor_count": len(predictors),
    "complete_predictor_cells": complete,
    "complete_predictor_pct": (
        100 * complete / len(database)
    ),
    "predictors": predictors,
    "failed_downloads": failures,
    "missing_required_predictors": missing_required,
    "outstanding_datasets": [
        "lithology",
        "geomorphology",
        "exact drainage length density"
    ],
    "historical_flood_evidence_is_predictor": False,
    "supervised_training_labels_approved": False,
    "current_osm_is_historical": False,
    "status": (
        "PARTIAL"
        if failures or missing_required
        else "FEATURE_DATABASE_READY"
    )
}

(REPORTS / "09_spatial_database_metadata.json").write_text(
    json.dumps(summary, indent=2, default=str)
)

print("=" * 65)
print("STEP 60 | SPATIAL DATABASE")
print(f"Grid cells         : {len(database):,}")
print(f"Predictors         : {len(predictors)}")
print(f"Complete cells     : {complete:,}")
print(f"Failed datasets    : {len(failures)}")
print(f"Missing required   : {missing_required}")
print(f"Status             : {summary['status']}")
print(f"Outputs            : {DEST}")
print("=" * 65)

for failure in failures:
    print(
        f"[REVIEW] {failure['dataset']}: "
        f"{failure['error']}"
    )
