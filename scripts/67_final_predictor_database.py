import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from tqdm import tqdm
from rasterio.features import rasterize
import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROCESSED, REPORTS

DB = PROCESSED / "spatial_database"
TERRAIN = PROCESSED / "terrain_hydrology"
DEST = PROCESSED / "final_predictor_database"

DEST.mkdir(parents=True, exist_ok=True)

NODATA = -9999.0

print("=" * 75)
print("STEP 67 | FINAL PREDICTOR DATABASE")
print("=" * 75)

PREDICTORS = {
    "elevation_m": ("terrain", "NASA SRTM", "continuous"),
    "slope_deg": ("terrain", "Horn gradient", "continuous"),
    "aspect_sin": ("terrain", "SRTM-derived", "continuous"),
    "aspect_cos": ("terrain", "SRTM-derived", "continuous"),
    "riley_tri_m": ("terrain", "Riley TRI", "continuous"),
    "surface_laplacian_m_inv": (
        "terrain", "SRTM-derived Laplacian", "continuous"
    ),
    "upstream_area_km2": (
        "terrain", "MERIT Hydro", "continuous"
    ),
    "hand_m": ("terrain", "MERIT Hydro", "continuous"),
    "twi": ("terrain", "SRTM and MERIT Hydro", "continuous"),
    "log_spi": (
        "terrain", "SRTM and MERIT Hydro", "continuous"
    ),
    "drainage_length_density_km_km2": (
        "terrain", "OSM mapped drainage", "continuous"
    ),
    "distance_to_drainage_m": (
        "database", "OSM raster distance", "continuous"
    ),
    "distance_to_rivers_m": (
        "database", "OSM raster distance", "continuous"
    ),
    "lulc_2026": (
        "database", "Dynamic World 2026", "categorical"
    ),
    "built_probability_2026": (
        "database", "Dynamic World 2026", "continuous"
    ),
    "ndvi_2026": (
        "database", "Sentinel-2 2026", "continuous"
    ),
    "soil_texture": (
        "database", "OpenLandMap", "categorical"
    ),
    "mean_monsoon_rainfall_mm": (
        "database", "CHIRPS 2017-2026", "continuous"
    ),
    "distance_to_roads_m": (
        "database", "OSM raster distance", "continuous"
    )
}

TARGET = "historical_detection_frequency_pct"
SUPPORT = "historical_valid_pixel_observations"

print("\n01 | LOAD VERIFIED TERRAIN DATABASE")

table = pd.read_parquet(
    TERRAIN /
    "66_spatial_features_terrain_enriched.parquet"
)

with rasterio.open(DB / "09_predictor_stack.tif") as src:
    profile = src.profile.copy()

shape = (profile["height"], profile["width"])

assert profile["crs"].to_epsg() == 32646
assert len(table) == 17614

rows = table.row.to_numpy(dtype=int)
cols = table.column.to_numpy(dtype=int)

assert not table.duplicated(["row", "column"]).any()
assert np.all((rows >= 0) & (rows < shape[0]))
assert np.all((cols >= 0) & (cols < shape[1]))

boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_boundary.gpkg"
).to_crs(32646)

municipal = rasterize(
    [(g, 1) for g in boundary.geometry],
    out_shape=shape,
    transform=profile["transform"],
    fill=0,
    dtype="uint8"
).astype(bool)

assert municipal.sum() == len(table)
assert municipal[rows, cols].all()

print("Municipal cells:", len(table))
print("Candidate predictors:", len(PREDICTORS))

print("\n02 | RASTER AND TABLE CONSISTENCY")

inventory = []
arrays = {}
failures = []

for name, (folder, source, kind) in tqdm(
    PREDICTORS.items(), desc="Predictor verification"
):

    try:

        path = (
            TERRAIN / "aligned_100m" / f"{name}.tif"
            if folder == "terrain"
            else DB / f"{name}.tif"
        )

        assert name in table.columns, "Missing table column"

        with rasterio.open(path) as src:

            assert src.crs == profile["crs"]
            assert src.transform == profile["transform"]
            assert src.shape == shape

            arr = src.read(1, masked=True).astype(
                "float64"
            ).filled(np.nan)

        arr[~np.isfinite(arr)] = np.nan
        arr[~municipal] = np.nan

        raster_values = arr[rows, cols]

        table_values = pd.to_numeric(
            table[name], errors="coerce"
        ).to_numpy(dtype=float, copy=True)

        table_values[
            ~np.isfinite(table_values)
        ] = np.nan

        assert np.allclose(
            raster_values,
            table_values,
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True
        ), "Raster-table mismatch"

        values = raster_values[
            np.isfinite(raster_values)
        ]

        assert len(values), "No valid values"
        assert np.unique(values).size > 1, "Constant predictor"

        if kind == "categorical":
            assert np.allclose(
                values, np.round(values)
            ), "Non-integer class values"

        if name == "lulc_2026":
            assert set(np.unique(values)).issubset(
                set(range(9))
            )

        if name == "built_probability_2026":
            assert values.min() >= 0
            assert values.max() <= 1.00001

        if name == "ndvi_2026":
            assert values.min() >= -1.00001
            assert values.max() <= 1.00001

        if name.startswith("distance_to_"):
            assert values.min() >= 0

        if name == "mean_monsoon_rainfall_mm":
            assert values.min() >= 0

        coverage = len(values) / len(table) * 100

        arrays[name] = arr

        inventory.append({
            "feature": name,
            "source": source,
            "role": "candidate_predictor",
            "type": kind,
            "analysis_resolution_m": 100,
            "municipal_valid_pct": coverage,
            "missing_cells": len(table) - len(values),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "unique_values": int(np.unique(values).size),
            "raster_table_consistent": True,
            "status": (
                "PASS" if coverage >= 95
                else "REVIEW_REQUIRED"
            ),
            "path": str(path)
        })

        print(f"[PASS] {name}: {coverage:.2f}%")

    except Exception as e:

        failures.append({
            "feature": name,
            "error": str(e)
        })

        print("[FAILED]", name, e)

inv = pd.DataFrame(inventory)

inv.to_csv(
    REPORTS / "67_predictor_inventory.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["feature", "error"]
).to_csv(
    REPORTS / "67_predictor_failures.csv",
    index=False
)

if failures:
    raise RuntimeError(
        "Predictor verification failed. "
        "See 67_predictor_failures.csv"
    )

print("\n03 | TARGET AND OBSERVATION SUPPORT")

assert TARGET in table.columns
assert SUPPORT in table.columns

target = table[TARGET].to_numpy(dtype=float)
support = table[SUPPORT].to_numpy(dtype=float)

finite_target = np.isfinite(target)

assert np.all(
    (target[finite_target] >= 0) &
    (target[finite_target] <= 100)
)

assert np.all(np.isfinite(support))
assert np.all(support >= 0)
assert np.all(support[finite_target] > 0)

features = list(PREDICTORS)

assert TARGET not in features
assert SUPPORT not in features

assert not any(
    name.startswith("historical_")
    for name in features
)

X = table[features].replace(
    [np.inf, -np.inf], np.nan
)

complete = X.notna().all(axis=1)

# Previously proposed observation support threshold.
MIN_SUPPORT = 1000

eligible = (
    complete &
    finite_target &
    (support >= MIN_SUPPORT)
)

print("Complete predictor cells:", int(complete.sum()))
print("Cells with historical target:", int(finite_target.sum()))
print("Provisional training-eligible cells:", int(eligible.sum()))

print("\n04 | PREDICTOR REDUNDANCY ASSESSMENT")

continuous = [
    name for name, (_, _, kind)
    in PREDICTORS.items()
    if kind == "continuous"
]

corr = X[continuous].corr(method="spearman")

corr.to_csv(
    REPORTS / "67_spearman_correlation.csv"
)

pairs = []

for i, a in enumerate(continuous):
    for b in continuous[i+1:]:

        value = corr.loc[a, b]

        if np.isfinite(value) and abs(value) >= 0.85:

            pairs.append({
                "feature_a": a,
                "feature_b": b,
                "spearman_rho": value,
                "absolute_rho": abs(value)
            })

pairs = pd.DataFrame(
    pairs,
    columns=[
        "feature_a", "feature_b",
        "spearman_rho", "absolute_rho"
    ]
).sort_values("absolute_rho", ascending=False)

pairs.to_csv(
    REPORTS / "67_high_correlation_pairs.csv",
    index=False
)

print("Highly correlated pairs:", len(pairs))

if len(pairs):
    print(pairs.round(4).to_string(index=False))

print("Automatic correlation-based deletion: NO")

print("\n05 | CANDIDATE FEATURE DATABASE")

identifiers = [
    "cell_id", "row", "column",
    "easting", "northing",
    "longitude", "latitude", "ward_number"
]

assert all(c in table.columns for c in identifiers)

final = table[
    identifiers + features + [TARGET, SUPPORT]
].copy()

final["predictor_complete"] = complete
final["historical_target_available"] = finite_target
final["provisional_training_eligible"] = eligible

final.to_parquet(
    DEST / "67_final_spatial_features.parquet",
    index=False
)

final.to_csv(
    DEST / "67_final_spatial_features.csv",
    index=False
)

print("\n06 | MULTIBAND PREDICTOR STACK")

profile.update(
    driver="GTiff",
    dtype="float32",
    count=len(features),
    nodata=NODATA,
    compress="deflate",
    predictor=3
)

with rasterio.open(
    DEST / "67_final_predictor_stack.tif",
    "w",
    **profile
) as dst:

    for i, name in enumerate(
        tqdm(features, desc="Predictor stack"),
        start=1
    ):

        arr = arrays[name]

        dst.write(
            np.where(
                np.isfinite(arr), arr, NODATA
            ).astype("float32"),
            i
        )

        dst.set_band_description(i, name)

print("\n07 | WARD COVERAGE")

ward = final.groupby("ward_number").agg(
    analytical_cells=("cell_id", "count"),
    complete_predictor_cells=("predictor_complete", "sum"),
    historical_target_cells=("historical_target_available", "sum"),
    provisional_training_cells=("provisional_training_eligible", "sum")
).reset_index()

ward["complete_predictor_pct"] = (
    ward.complete_predictor_cells /
    ward.analytical_cells * 100
)

ward.to_csv(
    REPORTS / "67_ward_predictor_coverage.csv",
    index=False
)

metadata = {
    "step": 67,
    "municipal_cells": len(final),
    "candidate_predictors": len(features),
    "predictors": features,
    "categorical_predictors": [
        n for n, (_, _, k)
        in PREDICTORS.items()
        if k == "categorical"
    ],
    "complete_predictor_cells": int(complete.sum()),
    "complete_predictor_pct": float(complete.mean()*100),
    "historical_target_cells": int(finite_target.sum()),
    "provisional_training_cells": int(eligible.sum()),
    "minimum_pixel_observation_support": MIN_SUPPORT,
    "target": TARGET,
    "target_is_confirmed_flood_probability": False,
    "target_leakage_check_passed": True,
    "high_correlation_pairs": len(pairs),
    "missing_values_imputed": False,
    "synthetic_data_created": False,
    "lithology_included": False,
    "geomorphology_included": False,
    "independent_flood_validation": False,
    "historical_predictive_validation": False,
    "modelling_authorised": False,
    "status": "CANDIDATE_DATABASE_READY_FOR_REVIEW"
}

(REPORTS / "67_predictor_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 75)
print("STEP 67 | PROCESSING COMPLETE")
print("Municipal cells:", len(final))
print("Candidate predictors:", len(features))
print("Raster-table checks passed:", len(arrays))
print("Failed checks:", len(failures))
print("Complete predictor cells:", int(complete.sum()))
print(f"Complete coverage: {complete.mean()*100:.2f}%")
print("Historical target cells:", int(finite_target.sum()))
print("Provisional training cells:", int(eligible.sum()))
print("Highly correlated pairs:", len(pairs))
print("Target leakage check: PASS")
print("Missing values imputed: NO")
print("Synthetic data created: NO")
print("GeoAI modelling authorised: NO")
print("Status:", metadata["status"])
print("Outputs:", DEST)
print("=" * 75)
