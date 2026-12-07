import sys
import json
import time
from pathlib import Path
from datetime import datetime

import ee
import requests
import osmnx as ox
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 65)
print("FLOODWATCH GUWAHATI")
print("STEP 62 | POPULATION AND INFRASTRUCTURE")
print("=" * 65)

ee.Initialize(project=GEE_PROJECT)

DEST = RAW / "exposure"
DB = PROCESSED / "exposure_database"

DEST.mkdir(parents=True, exist_ok=True)
DB.mkdir(parents=True, exist_ok=True)

inventory = []
failures = []

wards = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_wards.gpkg"
).to_crs(CRS_PROJECTED)

boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_boundary.gpkg"
).to_crs(CRS_PROJECTED)

municipal_geom = boundary.geometry.union_all()

from shapely import make_valid
from shapely.ops import unary_union
from shapely.geometry import Polygon, MultiPolygon

def polygon_parts(geom):
    if isinstance(geom, Polygon):
        return [geom]
    if hasattr(geom, "geoms"):
        return [
            p for g in geom.geoms
            for p in polygon_parts(g)
        ]
    return []

# Repair after geographic reprojection.
raw_query = boundary.to_crs(
    CRS_GEOGRAPHIC
).geometry.union_all()

query_geom = unary_union(
    polygon_parts(make_valid(raw_query))
).buffer(0)

# Use a valid enclosing rectangle for OSM downloads
# if the repaired municipal geometry is unsuitable.
if (
    query_geom.is_empty
    or not query_geom.is_valid
    or not isinstance(query_geom, (Polygon, MultiPolygon))
):
    from shapely.geometry import box
    query_geom = box(
        *boundary.to_crs(CRS_GEOGRAPHIC).total_bounds
    )

assert query_geom.is_valid
assert not query_geom.is_empty

print("[PASS] Geographic query geometry validated")
print("Query geometry:", query_geom.geom_type)
print("Query bounds:", query_geom.bounds)


region = ee.Geometry(
    query_geom.__geo_interface__
).bounds()

session = requests.Session()

ox.settings.use_cache = True
ox.settings.cache_folder = str(DEST / "osm_cache")
ox.settings.requests_timeout = 300

# =====================================================
# 1. POPULATION
# =====================================================

print("\n01 | POPULATION DISTRIBUTION")

population = ee.ImageCollection(
    "WorldPop/GP/100m/pop"
).filter(
    ee.Filter.eq("country", "IND")
)

population_stats = []

def population_download(name, image, scale, source):

    path = DEST / f"{name}.tif"

    if not path.exists():

        temporary = path.with_suffix(".part")

        try:

            url = image.toFloat().unmask(
                -9999
            ).getDownloadURL({
                "name": name,
                "region": region,
                "scale": scale,
                "crs": CRS_GEOGRAPHIC,
                "format": "GEO_TIFF"
            })

            with session.get(
                url,
                stream=True,
                timeout=(30, 180)
            ) as response:

                response.raise_for_status()

                with temporary.open("wb") as f:

                    for chunk in response.iter_content(
                        chunk_size=65536
                    ):
                        if chunk:
                            f.write(chunk)

            with rasterio.open(temporary) as src:

                assert src.count == 1
                assert src.crs is not None

            temporary.replace(path)

        finally:

            temporary.unlink(missing_ok=True)

    else:

        print(f"[CACHE] {name}")

    with rasterio.open(path) as src:

        arr = src.read(1).astype(float)

        valid = np.isfinite(arr) & (arr >= 0)

        if src.nodata is not None:
            valid &= arr != src.nodata

        if not valid.any():
            raise ValueError("No valid population cells")

        local_wards = wards.to_crs(src.crs)

        zones = rasterize(
            [
                (geom, int(number))
                for geom, number in zip(
                    local_wards.geometry,
                    local_wards.ward_number
                )
            ],
            out_shape=src.shape,
            transform=src.transform,
            fill=0,
            dtype="uint16"
        )

        total = 0

        for number in wards.ward_number:

            mask = valid & (zones == int(number))

            estimate = float(arr[mask].sum())

            total += estimate

            population_stats.append({
                "dataset": name,
                "source": source,
                "ward_number": int(number),
                "estimated_population": estimate,
                "valid_cells": int(mask.sum()),
                "ward_grid_cells":
                    int((zones == int(number)).sum())
            })

        inventory.append({
            "dataset": name,
            "source": source,
            "path": str(path),
            "municipal_population_estimate": total,
            "status": "AVAILABLE"
        })

        print(
            f"[PASS] {name}: "
            f"{total:,.0f} estimated residents"
        )


for year in tqdm(
    range(2017, 2021),
    desc="WorldPop years"
):

    name = f"worldpop_{year}"

    try:

        collection = population.filter(
            ee.Filter.eq("year", year)
        )

        if collection.size().getInfo() == 0:
            raise ValueError("No matching image")

        image = collection.mosaic().select(
            "population"
        )

        population_download(
            name,
            image,
            100,
            "WorldPop GP 100m"
        )

    except Exception as error:

        failures.append({
            "dataset": name,
            "error": str(error)
        })

        print(f"[FAILED] {name}: {error}")


# GHS-POP 2025 is a modelled population estimate.
# It is not a new census observation.

try:

    image = ee.Image(
        "JRC/GHSL/P2023A/GHS_POP/2025"
    ).select("population_count")

    population_download(
        "ghs_population_2025",
        image,
        100,
        "GHSL GHS-POP R2023A"
    )

except Exception as error:

    failures.append({
        "dataset": "ghs_population_2025",
        "error": str(error)
    })

    print(f"[FAILED] GHS-POP: {error}")

pd.DataFrame(population_stats).to_csv(
    REPORTS / "62_ward_population.csv",
    index=False
)

# =====================================================
# 2. BUILDINGS AND CRITICAL INFRASTRUCTURE
# =====================================================

print("\n02 | INFRASTRUCTURE DATABASE")

queries = {
    "buildings": {
        "building": True
    },
    "healthcare": {
        "amenity": [
            "hospital", "clinic", "doctors"
        ],
        "healthcare": True
    },
    "education": {
        "amenity": [
            "school", "college", "university",
            "kindergarten"
        ]
    },
    "emergency_services": {
        "amenity": [
            "police", "fire_station",
            "ambulance_station"
        ],
        "emergency": "ambulance_station"
    },
    "shelter_candidates": {
        "amenity": [
            "shelter", "community_centre",
            "social_facility"
        ]
    },
    "transport_facilities": {
        "amenity": "bus_station",
        "railway": "station",
        "public_transport": "station"
    },
    "essential_services": {
        "amenity": [
            "pharmacy", "fuel",
            "drinking_water", "marketplace"
        ]
    }
}

facility_stats = []

def clean_features(gdf):

    gdf = gdf.reset_index()

    gdf = gdf.to_crs(CRS_PROJECTED)

    gdf = gdf[
        gdf.geometry.notna()
        & ~gdf.geometry.is_empty
    ].copy()

    gdf.geometry = gdf.geometry.make_valid()

    gdf = gdf[
        gdf.geometry.intersects(municipal_geom)
    ].copy()

    keep = [
        "element", "element_type", "id", "osmid",
        "name", "building", "amenity",
        "healthcare", "emergency",
        "railway", "public_transport",
        "operator", "geometry"
    ]

    gdf = gdf[
        [c for c in keep if c in gdf.columns]
    ].copy()

    for column in gdf.columns:

        if column != "geometry":

            gdf[column] = gdf[column].map(
                lambda x:
                "" if x is None else str(x)
            )

    return gdf


for name, tags in tqdm(
    queries.items(),
    desc="Infrastructure datasets"
):

    print(f"\nDownloading: {name}")

    path = DEST / f"{name}.gpkg"

    try:

        if path.exists():

            gdf = gpd.read_file(path)

            print(f"[CACHE] {name}")

        else:

            raw = ox.features_from_polygon(
                query_geom, tags
            )

            gdf = clean_features(raw)

            if gdf.empty:
                raise ValueError("No usable features")

            if name == "buildings":

                gdf = gdf[
                    gdf.geom_type.isin([
                        "Polygon", "MultiPolygon"
                    ])
                ].copy()

            if gdf.empty:
                raise ValueError("No eligible geometry")

            gdf.to_file(
                path,
                driver="GPKG",
                index=False
            )

        gdf = gdf.to_crs(CRS_PROJECTED)

        gdf = gdf.reset_index(drop=True)

        gdf["feature_id"] = [
            f"{name}_{i}"
            for i in range(len(gdf))
        ]

        if name == "buildings":

            gdf["footprint_area_m2"] = (
                gdf.geometry.area
            )

        # Assign each mapped feature to one ward
        # using a representative point.

        points = gdf.copy()

        points.geometry = (
            points.geometry.representative_point()
        )

        joined = gpd.sjoin(
            points,
            wards[["ward_number", "geometry"]],
            how="left",
            predicate="intersects"
        )

        joined = joined.sort_values(
            "ward_number"
        ).drop_duplicates("feature_id")

        assignments = joined.set_index(
            "feature_id"
        )["ward_number"]

        gdf["ward_number"] = gdf[
            "feature_id"
        ].map(assignments)

        output = DB / f"{name}.gpkg"

        gdf.to_file(
            output,
            driver="GPKG",
            index=False
        )

        for number in wards.ward_number:

            subset = gdf[
                gdf.ward_number == number
            ]

            record = {
                "dataset": name,
                "ward_number": int(number),
                "mapped_features": len(subset)
            }

            if name == "buildings":

                record["assigned_footprint_area_m2"] = (
                    float(
                        subset.footprint_area_m2.sum()
                    )
                )

            facility_stats.append(record)

        inventory.append({
            "dataset": name,
            "source": "OpenStreetMap contributors",
            "path": str(output),
            "features": len(gdf),
            "unassigned_features": int(
                gdf.ward_number.isna().sum()
            ),
            "status": "AVAILABLE"
        })

        print(f"[PASS] {name}: {len(gdf):,} features")

    except Exception as error:

        failures.append({
            "dataset": name,
            "error": str(error)
        })

        print(f"[FAILED] {name}: {error}")

    time.sleep(2)

pd.DataFrame(facility_stats).to_csv(
    REPORTS / "62_ward_infrastructure.csv",
    index=False
)

# =====================================================
# 3. BUILDING COVERAGE ON THE 100 M GRID
# =====================================================

print("\n03 | BUILDING COVERAGE")

try:

    buildings = gpd.read_file(
        DB / "buildings.gpkg"
    ).to_crs(CRS_PROJECTED)

    with rasterio.open(
        PROCESSED /
        "spatial_database/09_predictor_stack.tif"
    ) as src:

        profile = src.profile.copy()
        transform = src.transform
        shape = src.shape

    # Rasterize at 10 m, then aggregate to 100 m.
    # Overlapping footprints are counted only once.

    factor = 10

    fine_transform = (
        transform *
        transform.scale(
            1 / factor, 1 / factor
        )
    )

    fine = rasterize(
        [
            (geom, 1)
            for geom in buildings.geometry
        ],
        out_shape=(
            shape[0] * factor,
            shape[1] * factor
        ),
        transform=fine_transform,
        fill=0,
        dtype="uint8"
    )

    coverage = fine.reshape(
        shape[0], factor,
        shape[1], factor
    ).mean(axis=(1, 3)) * 100

    profile.update(
        count=1,
        dtype="float32",
        nodata=-9999,
        compress="deflate"
    )

    municipal = rasterize(
        [(municipal_geom, 1)],
        out_shape=shape,
        transform=transform,
        dtype="uint8"
    ).astype(bool)

    coverage[~municipal] = -9999

    output = DB / "building_coverage_pct.tif"

    with rasterio.open(
        output, "w", **profile
    ) as dst:

        dst.write(
            coverage.astype("float32"), 1
        )

        dst.set_band_description(
            1, "mapped_building_coverage_pct"
        )

    inventory.append({
        "dataset": "building_coverage_pct",
        "source": "Derived OSM footprint coverage",
        "path": str(output),
        "status": "AVAILABLE"
    })

    print("[PASS] Building coverage raster")

except Exception as error:

    failures.append({
        "dataset": "building_coverage_pct",
        "error": str(error)
    })

    print(f"[FAILED] Building coverage: {error}")

# =====================================================
# 4. EXISTING HISTORICAL FLOOD REFERENCES
# =====================================================

print("\n04 | HISTORICAL FLOOD REFERENCE INVENTORY")

references = []

for root in [RAW, HISTORICAL, REPORTS]:

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        name = str(
            path.relative_to(ROOT)
        ).lower()

        if any(term in name for term in [
            "alos", "sentinel_asia",
            "sentinel-asia", "nrsc",
            "asdma", "mbrsc",
            "validation", "reference"
        ]):

            references.append({
                "path": str(path.relative_to(ROOT)),
                "extension": path.suffix,
                "size_bytes": path.stat().st_size,
                "validation_status":
                    "REQUIRES_SOURCE_REVIEW"
            })

pd.DataFrame(
    references,
    columns=[
        "path", "extension", "size_bytes",
        "validation_status"
    ]
).to_csv(
    REPORTS / "62_historical_reference_inventory.csv",
    index=False
)

print(
    f"[INFO] Existing reference files: "
    f"{len(references)}"
)

# =====================================================
# 5. FINAL REPORT
# =====================================================

pd.DataFrame(inventory).to_csv(
    REPORTS / "62_exposure_inventory.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["dataset", "error"]
).to_csv(
    REPORTS / "62_failed_datasets.csv",
    index=False
)

metadata = {
    "step": 62,
    "timestamp": datetime.now().astimezone().isoformat(),
    "available_datasets": len(inventory),
    "failed_datasets": len(failures),
    "historical_reference_files": len(references),
    "population_years_requested": [
        2017, 2018, 2019, 2020, 2025
    ],
    "population_estimates_not_census": True,
    "osm_completeness_verified": False,
    "official_relief_shelters_verified": False,
    "independent_flood_validation_completed": False,
    "status": (
        "PARTIAL" if failures
        else "EXPOSURE_DATABASE_READY"
    ),
    "failures": failures
}

(
    REPORTS / "62_exposure_metadata.json"
).write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 65)
print("STEP 62 | EXPOSURE DATABASE")
print(f"Available datasets : {len(inventory)}")
print(f"Failed datasets    : {len(failures)}")
print(f"Reference files    : {len(references)}")
print(f"Status             : {metadata['status']}")
print(f"Outputs            : {DB}")
print("=" * 65)

for failure in failures:
    print(f"[REVIEW] {failure}")

