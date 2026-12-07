import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.features import rasterize, shapes
from rasterio.transform import xy, rowcol
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import unary_union
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RAW, PROCESSED, HISTORICAL, REPORTS

START = time.time()

GEO = PROCESSED / "geoai/refined_outputs"
EXP = PROCESSED / "exposure_database"
OUT = PROCESSED / "integrated_exposure"

OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    0: "Unmodelled",
    1: "Very Low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very High"
}

print("=" * 78)
print("STEP 80-82 | INTEGRATED EXPOSURE ANALYSIS")
print("=" * 78)

# 01 | VERIFIED SPATIAL DATABASE

meta = json.loads(
    (REPORTS / "73_geoai_refinement_metadata.json").read_text()
)

assert meta["complementary_skill_pass"]
assert meta["populated_classes"] == 5
assert meta["scientific_adoption_hold_preserved"]
assert not meta["operational_flood_model_approved"]

wards = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_wards.gpkg"
).to_crs(32646)

wards = wards[["ward_number", "geometry"]].copy()

wards["ward_number"] = wards.ward_number.astype(int)

assert len(wards) == 60
assert wards.geometry.is_valid.all()

municipal = unary_union(wards.geometry)

pred = pd.read_parquet(
    GEO / "73_refined_spatial_predictions.parquet"
)

assert len(pred) == 17363

with rasterio.open(
    GEO / "73_refined_susceptibility.tif"
) as src:

    profile = src.profile.copy()
    transform = src.transform
    crs = src.crs
    grid_shape = src.shape

    raw_classes = src.read(1)

ward_grid = rasterize(
    [
        (geom, int(number))
        for geom, number in zip(
            wards.geometry, wards.ward_number
        )
    ],
    out_shape=grid_shape,
    transform=transform,
    fill=0,
    dtype="uint8"
)

classes = np.where(
    np.isin(raw_classes, [1, 2, 3, 4, 5]),
    raw_classes, 0
).astype(np.uint8)

with rasterio.open(
    GEO / "73_reliability_warning.tif"
) as src:

    assert src.shape == grid_shape
    assert src.transform == transform
    assert src.crs == crs

    warning = src.read(1) == 1

warning &= ward_grid > 0

assert int(warning.sum()) == 3340

municipal_cells = int((ward_grid > 0).sum())

print("\n01 | SPATIAL DATABASE VERIFIED")
print("Wards:", len(wards))
print("Municipal analytical cells:", municipal_cells)
print("Modelled cells:", len(pred))
print("Reliability warning cells:", int(warning.sum()))

# 02 | HISTORICAL DETECTION EVIDENCE

print("\n02 | HISTORICAL DETECTION EVIDENCE")

history_path = (
    HISTORICAL / "06_flood_recurrence" /
    "06_observation_detection_counts.tif"
)

with rasterio.open(history_path) as src:

    descriptions = list(src.descriptions)

    nominal_band = descriptions.index(
        "nominal_detection_count"
    ) + 1

    support_band = descriptions.index(
        "mappable_observation_count"
    ) + 1

    detection = src.read(nominal_band)
    support = src.read(support_band)

    historical_transform = src.transform
    historical_crs = src.crs
    historical_shape = src.shape

    valid = (
        (detection != src.nodata) &
        (support != src.nodata)
    )

    historical_positive = (
        valid & (support > 0) & (detection > 0)
    )

    historical_observed = valid & (support > 0)

print("Historical evidence loaded")
print("Independent flood validation: NO")

# 03 | SPATIAL SAMPLING UTILITIES

def sample_grid(x, y, array, affine, default=0):

    x = np.asarray(x)
    y = np.asarray(y)

    rr, cc = rowcol(affine, x, y)

    rr = np.asarray(rr, dtype=int)
    cc = np.asarray(cc, dtype=int)

    inside = (
        (rr >= 0) & (rr < array.shape[0]) &
        (cc >= 0) & (cc < array.shape[1])
    )

    result = np.full(
        len(x), default, dtype=array.dtype
    )

    result[inside] = array[
        rr[inside], cc[inside]
    ]

    return result

def assign_scores(x, y):

    ward = sample_grid(
        x, y, ward_grid, transform
    )

    category = sample_grid(
        x, y, classes, transform
    )

    unreliable = sample_grid(
        x, y, warning, transform
    )

    hx, hy = Transformer.from_crs(
        crs, historical_crs, always_xy=True
    ).transform(x, y)

    detected = sample_grid(
        hx, hy,
        historical_positive,
        historical_transform
    )

    observed = sample_grid(
        hx, hy,
        historical_observed,
        historical_transform
    )

    return ward, category, unreliable, detected, observed

# 04 | WORLDPOP POPULATION EXPOSURE

print("\n03 | POPULATION EXPOSURE")

population_records = []
population_quality = []

for year in tqdm(
    range(2017, 2027),
    desc="WorldPop population"
):

    path = (
        RAW / "supplementary" /
        f"worldpop_r2025a_{year}.tif"
    )

    assert path.exists(), path

    with rasterio.open(path) as src:

        pop = src.read(1).astype(float)

        native_wards = wards.to_crs(src.crs)

        native_ward_grid = rasterize(
            [
                (geom, int(number))
                for geom, number in zip(
                    native_wards.geometry,
                    native_wards.ward_number
                )
            ],
            out_shape=src.shape,
            transform=src.transform,
            fill=0,
            dtype="uint8"
        )

        valid = (
            np.isfinite(pop) &
            (pop >= 0) &
            (native_ward_grid > 0)
        )

        if src.nodata is not None:
            valid &= pop != src.nodata

        rr, cc = np.where(valid)

        x, y = xy(
            src.transform, rr, cc, offset="center"
        )

        x, y = Transformer.from_crs(
            src.crs, crs, always_xy=True
        ).transform(x, y)

        _, category, unreliable, detected, observed = (
            assign_scores(x, y)
        )

        # Native-grid ward allocation preserves
        # the original population count values.
        frame = pd.DataFrame({
            "year": year,
            "ward_number": native_ward_grid[rr, cc],
            "susceptibility_class": category,
            "population": pop[rr, cc],
            "reliability_warning": unreliable,
            "historical_detection": detected,
            "historically_mappable": observed
        })

    frame["warning_population"] = np.where(
        frame.reliability_warning,
        frame.population, 0
    )

    frame["historical_overlap_population"] = np.where(
        frame.historical_detection,
        frame.population, 0
    )

    frame["historically_mappable_population"] = np.where(
        frame.historically_mappable,
        frame.population, 0
    )

    summary = frame.groupby([
        "year", "ward_number", "susceptibility_class"
    ]).agg(
        estimated_population=("population", "sum"),
        warning_population=("warning_population", "sum"),
        historical_overlap_population=(
            "historical_overlap_population", "sum"
        ),
        historically_mappable_population=(
            "historically_mappable_population", "sum"
        ),
        native_population_cells=("population", "size")
    ).reset_index()

    assert np.isclose(
        summary.estimated_population.sum(),
        frame.population.sum()
    )

    population_records.append(summary)

    population_quality.append({
        "year": year,
        "estimated_population": frame.population.sum(),
        "native_cells": len(frame),
        "missing_native_ward_cells": int(
            ((native_ward_grid > 0) & ~valid).sum()
        ),
        "source": "WorldPop R2025A"
    })

population = pd.concat(
    population_records, ignore_index=True
)

population["class_name"] = (
    population.susceptibility_class.map(LABELS)
)

population.to_csv(
    REPORTS / "80_population_exposure_2017_2026.csv",
    index=False
)

pd.DataFrame(population_quality).to_csv(
    REPORTS / "80_population_quality.csv",
    index=False
)

current = population[
    population.year == 2026
].copy()

print("\n2026 estimated population:",
      round(current.estimated_population.sum()))

print(
    "High-relative population:",
    round(current.loc[
        current.susceptibility_class >= 4,
        "estimated_population"
    ].sum())
)

# 05 | BUILDING FOOTPRINT COVERAGE

print("\n04 | BUILDING FOOTPRINT EXPOSURE")

with rasterio.open(
    EXP / "open_buildings_coverage_pct.tif"
) as src:

    assert src.shape == grid_shape
    assert src.transform == transform
    assert src.crs == crs

    building = src.read(1).astype(float)

valid_building = (
    (ward_grid > 0) &
    np.isfinite(building) &
    (building >= 0) &
    (building <= 100)
)

rr, cc = np.where(valid_building)

cell_area = abs(
    transform.a * transform.e -
    transform.b * transform.d
)

buildings = pd.DataFrame({
    "ward_number": ward_grid[rr, cc],
    "susceptibility_class": classes[rr, cc],
    "mapped_building_area_m2":
        building[rr, cc] / 100 * cell_area,
    "reliability_warning": warning[rr, cc]
})

buildings["warning_building_area_m2"] = np.where(
    buildings.reliability_warning,
    buildings.mapped_building_area_m2, 0
)

building_summary = buildings.groupby([
    "ward_number", "susceptibility_class"
]).agg(
    mapped_building_area_m2=(
        "mapped_building_area_m2", "sum"
    ),
    warning_building_area_m2=(
        "warning_building_area_m2", "sum"
    ),
    valid_cells=("ward_number", "size")
).reset_index()

building_summary["class_name"] = (
    building_summary.susceptibility_class.map(LABELS)
)

building_summary.to_csv(
    REPORTS / "81_building_exposure.csv",
    index=False
)

print(
    "Mapped building coverage area (km²):",
    round(building_summary.mapped_building_area_m2.sum()/1e6, 4)
)

# 06 | EXACT ROAD LENGTH INTERSECTION

print("\n05 | ROAD NETWORK EXPOSURE")

# Polygonise the combined ward, class and warning grid.
# Intersect road geometry rather than counting road pixels.

zone_codes = (
    ward_grid.astype(np.int32) * 100 +
    classes.astype(np.int32) * 10 +
    warning.astype(np.int32)
)

zone_records = []

for geom, value in shapes(
    zone_codes,
    mask=ward_grid > 0,
    transform=transform
):

    value = int(value)

    zone_records.append({
        "ward_number": value // 100,
        "susceptibility_class": (value % 100) // 10,
        "reliability_warning": bool(value % 10),
        "geometry": shape(geom)
    })

zones = gpd.GeoDataFrame(
    zone_records, crs=crs
)

zones = zones.dissolve(
    by=[
        "ward_number",
        "susceptibility_class",
        "reliability_warning"
    ],
    as_index=False
)

roads = gpd.read_file(
    RAW / "infrastructure/roads.gpkg"
).to_crs(crs)

roads = roads[
    roads.geometry.geom_type.isin([
        "LineString", "MultiLineString"
    ])
].copy()

roads = gpd.clip(roads, municipal)

roads = roads[
    ~roads.geometry.is_empty
].copy()

roads["road_id"] = np.arange(len(roads))

if "highway" not in roads.columns:
    roads["highway"] = "unclassified"

road_input_km = roads.geometry.length.sum() / 1000

road_segments = gpd.overlay(
    roads[["road_id", "highway", "geometry"]],
    zones,
    how="intersection",
    keep_geom_type=True
)

road_segments["road_length_km"] = (
    road_segments.geometry.length / 1000
)

road_segments = road_segments[
    road_segments.road_length_km > 0
].copy()

road_segments["warning_road_km"] = np.where(
    road_segments.reliability_warning,
    road_segments.road_length_km, 0
)

road_summary = road_segments.groupby([
    "ward_number", "susceptibility_class"
]).agg(
    road_length_km=("road_length_km", "sum"),
    warning_road_km=("warning_road_km", "sum")
).reset_index()

road_summary["class_name"] = (
    road_summary.susceptibility_class.map(LABELS)
)

road_summary.to_csv(
    REPORTS / "81_road_exposure.csv",
    index=False
)

road_segments.to_file(
    OUT / "81_road_exposure_segments.gpkg",
    driver="GPKG"
)

road_allocated_km = road_summary.road_length_km.sum()

road_difference_km = (
    road_input_km - road_allocated_km
)

print("Municipal mapped roads (km):",
      round(road_input_km, 4))

print("Grid-allocated road length (km):",
      round(road_allocated_km, 4))

print("Allocation difference (km):",
      round(road_difference_km, 4))

# 07 | CRITICAL INFRASTRUCTURE

print("\n06 | CRITICAL INFRASTRUCTURE EXPOSURE")

datasets = [
    "healthcare",
    "education",
    "emergency_services",
    "shelter_candidates",
    "transport_facilities",
    "essential_services"
]

facility_records = []

for name in tqdm(
    datasets, desc="Infrastructure exposure"
):

    path = EXP / f"{name}.gpkg"

    assert path.exists(), path

    facilities = gpd.read_file(path).to_crs(crs)

    facilities = facilities[
        facilities.geometry.notna() &
        ~facilities.geometry.is_empty
    ].copy()

    facilities["geometry"] = (
        facilities.geometry.representative_point()
    )

    facilities = facilities.drop(
        columns=["ward_number"],
        errors="ignore"
    )

    facilities = gpd.sjoin(
        facilities,
        wards,
        how="left",
        predicate="intersects"
    )

    facilities = facilities.sort_values(
        "ward_number"
    )

    facilities = facilities.loc[
        ~facilities.index.duplicated(keep="first")
    ].copy()

    facilities["dataset"] = name

    x = facilities.geometry.x.to_numpy()
    y = facilities.geometry.y.to_numpy()

    _, category, unreliable, detected, observed = (
        assign_scores(x, y)
    )

    facilities["susceptibility_class"] = category
    facilities["class_name"] = (
        facilities.susceptibility_class.map(LABELS)
    )

    facilities["reliability_warning"] = unreliable
    facilities["historical_detection_overlap"] = detected
    facilities["historically_mappable"] = observed

    facilities["outside_assigned_ward"] = (
        facilities.ward_number.isna()
    )

    facility_records.append(
        facilities[[
            "dataset",
            "feature_id",
            "ward_number",
            "susceptibility_class",
            "class_name",
            "reliability_warning",
            "historical_detection_overlap",
            "historically_mappable",
            "outside_assigned_ward",
            "geometry"
        ]]
    )

facilities = gpd.GeoDataFrame(
    pd.concat(facility_records, ignore_index=True),
    crs=crs
)

facilities.to_file(
    OUT / "81_critical_infrastructure_exposure.gpkg",
    driver="GPKG"
)

facility_summary = facilities.groupby([
    "dataset",
    "ward_number",
    "susceptibility_class"
], dropna=False).agg(
    mapped_facilities=("feature_id", "size"),
    warning_facilities=("reliability_warning", "sum"),
    historical_overlap_facilities=(
        "historical_detection_overlap", "sum"
    )
).reset_index()

facility_summary.to_csv(
    REPORTS / "81_facility_exposure.csv",
    index=False
)

print("Mapped facility records:", len(facilities))

print(
    facilities.groupby("dataset")
    .size().to_string()
)

# 08 | INTEGRATED WARD EXPOSURE

print("\n07 | INTEGRATED WARD EXPOSURE")

ward = pd.read_csv(
    REPORTS / "73_refined_ward_susceptibility.csv"
)

def aggregate(frame, value, name, high=False):

    data = frame.copy()

    if high:
        data = data[
            data.susceptibility_class >= 4
        ]

    return data.groupby("ward_number")[value].sum().rename(
        name
    ).reset_index()

tables = [
    aggregate(
        current, "estimated_population",
        "estimated_population_2026"
    ),
    aggregate(
        current, "estimated_population",
        "high_relative_population", True
    ),
    aggregate(
        current, "warning_population",
        "warning_population"
    ),
    aggregate(
        current, "historical_overlap_population",
        "historical_overlap_population"
    ),
    aggregate(
        current[current.susceptibility_class == 0],
        "estimated_population",
        "unmodelled_population"
    ),
    aggregate(
        building_summary,
        "mapped_building_area_m2",
        "mapped_building_area_m2"
    ),
    aggregate(
        building_summary,
        "mapped_building_area_m2",
        "high_relative_building_area_m2", True
    ),
    aggregate(
        road_summary,
        "road_length_km",
        "mapped_road_length_km"
    ),
    aggregate(
        road_summary,
        "road_length_km",
        "high_relative_road_km", True
    ),
    aggregate(
        facility_summary,
        "mapped_facilities",
        "mapped_facilities"
    ),
    aggregate(
        facility_summary,
        "mapped_facilities",
        "high_relative_facilities", True
    )
]

for table in tables:

    ward = ward.merge(
        table, on="ward_number", how="left",
        validate="one_to_one"
    )

def ratio(numerator, denominator):

    a = ward[numerator].to_numpy(dtype=float)
    b = ward[denominator].to_numpy(dtype=float)

    return np.divide(
        a, b,
        out=np.full(len(a), np.nan),
        where=np.isfinite(b) & (b > 0)
    ) * 100

# A missing high-class intersection means zero only
# when the corresponding total is available.

pairs = [
    (
        "high_relative_population",
        "estimated_population_2026",
        "high_relative_population_pct"
    ),
    (
        "high_relative_building_area_m2",
        "mapped_building_area_m2",
        "high_relative_building_pct"
    ),
    (
        "high_relative_road_km",
        "mapped_road_length_km",
        "high_relative_road_pct"
    ),
    (
        "high_relative_facilities",
        "mapped_facilities",
        "high_relative_facilities_pct"
    )
]

for numerator, denominator, percentage in pairs:

    mask = ward[denominator].notna()

    ward.loc[mask, numerator] = (
        ward.loc[mask, numerator].fillna(0)
    )

    ward[percentage] = ratio(
        numerator, denominator
    )

# Keep absolute exposure and relative exposure
# rankings separate. No arbitrary composite weights.

ward["population_exposure_rank"] = (
    ward.high_relative_population.rank(
        ascending=False, method="min"
    ).astype("Int64")
)

ward["road_exposure_rank"] = (
    ward.high_relative_road_km.rank(
        ascending=False, method="min"
    ).astype("Int64")
)

ward["facility_exposure_rank"] = (
    ward.high_relative_facilities.rank(
        ascending=False, method="min"
    ).astype("Int64")
)

ward = ward.sort_values(
    "population_exposure_rank"
)

ward.to_csv(
    REPORTS / "82_integrated_ward_exposure.csv",
    index=False
)

ward_map = wards.merge(
    ward, on="ward_number", how="left",
    validate="one_to_one"
)

assert len(ward_map) == 60

ward_map.to_file(
    OUT / "82_integrated_ward_exposure.gpkg",
    driver="GPKG"
)

print("\nTop 10 wards by high-relative population:")

print(ward[[
    "ward_number",
    "population_exposure_rank",
    "estimated_population_2026",
    "high_relative_population",
    "high_relative_population_pct",
    "high_relative_road_km",
    "high_relative_facilities"
]].head(10).round(2).to_string(index=False))

# 09 | CITYWIDE EXPOSURE SUMMARY

print("\n08 | CITYWIDE EXPOSURE SUMMARY")

city_records = []

for category in range(6):

    p = current[
        current.susceptibility_class == category
    ]

    b = building_summary[
        building_summary.susceptibility_class == category
    ]

    r = road_summary[
        road_summary.susceptibility_class == category
    ]

    f = facilities[
        facilities.susceptibility_class == category
    ]

    city_records.append({
        "susceptibility_class": category,
        "class_name": LABELS[category],
        "estimated_population_2026":
            p.estimated_population.sum(),
        "mapped_building_area_km2":
            b.mapped_building_area_m2.sum() / 1e6,
        "mapped_road_length_km":
            r.road_length_km.sum(),
        "mapped_facility_records": len(f)
    })

city = pd.DataFrame(city_records)

city.to_csv(
    REPORTS / "82_citywide_exposure_summary.csv",
    index=False
)

print(city.round(3).to_string(index=False))

# 10 | QUALITY AND SCIENTIFIC METADATA

population_reference = pd.read_csv(
    REPORTS / "64_updated_ward_population.csv"
)

reference_total = population_reference.loc[
    population_reference.year == 2026,
    "estimated_population"
].sum()

population_difference = float(
    current.estimated_population.sum() -
    reference_total
)

population_consistent = bool(
    np.isclose(
        current.estimated_population.sum(),
        reference_total,
        rtol=1e-6,
        atol=1
    )
)

road_difference_pct = (
    abs(road_difference_km) /
    max(road_input_km, 1e-9) * 100
)

road_allocation_pass = bool(
    road_difference_pct <= 1
)

quality = {
    "population_total_consistent": population_consistent,
    "population_difference": population_difference,
    "road_input_km": float(road_input_km),
    "road_allocated_km": float(road_allocated_km),
    "road_allocation_difference_km": float(road_difference_km),
    "road_allocation_difference_pct": float(road_difference_pct),
    "road_allocation_pass": road_allocation_pass,
    "building_valid_cells": int(valid_building.sum()),
    "building_missing_cells": int(
        municipal_cells - valid_building.sum()
    ),
    "unassigned_facility_records": int(
        facilities.outside_assigned_ward.sum()
    ),
    "ward_count": len(ward)
}

quality_pass = (
    population_consistent and
    road_allocation_pass and
    len(ward) == 60
)

metadata = {
    "step": "80-82",
    "population_source": "WorldPop R2025A",
    "population_years": list(range(2017, 2027)),
    "population_is_census_count": False,
    "population_allocation": "Native-grid cell centre",
    "building_source": "Google Open Buildings v3",
    "building_measure": "Approximate mapped footprint coverage",
    "road_source": "OpenStreetMap",
    "facility_source": "OpenStreetMap",
    "osm_completeness_verified": False,
    "official_shelters_verified": False,
    "susceptibility_source": "Step 73 complementary RF",
    "susceptibility_classes": LABELS,
    "historical_overlap_period": "2017-2026",
    "historical_overlap_is_annual_event_exposure": False,
    "historical_overlap_method": "Native population or facility centre sampling",
    "historical_building_overlap_calculated": False,
    "historical_road_overlap_calculated": False,
    "historical_asset_inventory_verified": False,
    "historical_population_uses_fixed_susceptibility": True,
    "confirmed_flood_exposure": False,
    "composite_risk_weights_used": False,
    "operational_flood_model_approved": False,
    "scientific_adoption_hold_preserved": True,
    "synthetic_data_created": False,
    "quality": quality,
    "elapsed_seconds": time.time() - START,
    "status": (
        "EXPERIMENTAL_EXPOSURE_DATABASE_READY"
        if quality_pass else
        "EXPOSURE_QUALITY_REVIEW_REQUIRED"
    )
}

(REPORTS / "82_exposure_quality.json").write_text(
    json.dumps(quality, indent=2)
)

(REPORTS / "82_integrated_exposure_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 78)
print("STEP 80-82 | INTEGRATED EXPOSURE COMPLETE")
print("Population years: 10")
print("Ward outputs:", len(ward))
print("Infrastructure categories:", len(datasets))
print("Mapped facility records:", len(facilities))
print("Population total consistency:", population_consistent)
print("Road allocation quality:", road_allocation_pass)
print("Road allocation difference (%):",
      round(road_difference_pct, 4))
print("Building valid cells:", int(valid_building.sum()))
print("Unassigned facility records:",
      quality["unassigned_facility_records"])
print("Synthetic data created: NO")
print("New downloads: NO")
print("Operational flood model approved: NO")
print("Scientific adoption hold preserved: YES")
print("Elapsed seconds:", round(time.time()-START, 2))
print("Status:", metadata["status"])
print("Outputs:", OUT)
print("=" * 78)
