import sys
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import joblib
import shap

from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    average_precision_score,
    roc_auc_score
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PROCESSED, REPORTS, MODELS

START = time.time()
SEED = 42
JOBS = min(6, os.cpu_count() or 2)
NODATA = -9999.0
TARGET = "historical_detection_frequency_pct"
SUPPORT = "historical_valid_pixel_observations"

DB = PROCESSED / "final_predictor_database"
DEST = PROCESSED / "geoai"
OUT = DEST / "spatial_outputs"

OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)

print("=" * 78)
print("STEP 71-72 | GEOAI EXPLAINABILITY AND SPATIAL ANALYSIS")
print("=" * 78)

# 01 | LOAD AND VERIFY MODEL

meta = json.loads(
    (REPORTS / "70_geoai_metadata.json").read_text()
)

assert meta["selected_model"] == "XGB"
assert meta["baseline_skill_pass"]
assert meta["scientific_adoption_hold_preserved"]
assert not meta["operational_flood_model_approved"]

FEATURES = meta["predictors"]
BUFFER = meta["buffer_m"]

bundle = joblib.load(
    MODELS / "70_selected_geoai_model.joblib"
)

prep = bundle["preprocessor"]
model = bundle["model"]

df = pd.read_parquet(
    DB / "69_experimental_model_features.parquet"
)

pred = pd.read_parquet(
    DEST / "70_geoai_predictions.parquet"
)

cv = pd.read_parquet(
    DEST / "70_spatial_cv_predictions.parquet"
)

train = df.set_index("cell_id").loc[
    cv.cell_id
].reset_index()

prediction_data = df.set_index("cell_id").loc[
    pred.cell_id
].reset_index()

X = train[FEATURES]
XP = prediction_data[FEATURES]

y = train[TARGET].to_numpy(dtype=float)
binary = (y > 0).astype(int)
coords = train[["easting", "northing"]].to_numpy()

assert len(train) == 14023
assert len(pred) == 17363
assert len(FEATURES) == 18
assert np.isfinite(X.to_numpy(dtype=float)).all()
assert np.isfinite(XP.to_numpy(dtype=float)).all()

def infer(b, data):
    xx = b["preprocessor"].transform(data)
    return np.clip(b["model"].predict(xx), 0, 100)

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def metrics(a, b):
    return {
        "RMSE": rmse(a, b),
        "MAE": float(mean_absolute_error(a, b)),
        "R2": float(r2_score(a, b)),
        "Spearman": float(spearmanr(a, b).statistic),
        "AP": float(average_precision_score(a > 0, b)),
        "ROC_AUC": float(roc_auc_score(a > 0, b))
    }

assert np.allclose(
    infer(bundle, XP),
    pred.modelled_detection_frequency_pct,
    atol=1e-5
)

print("\n01 | MODEL AND DATABASE VERIFIED")
print("Selected model: XGBoost")
print("Predictors:", len(FEATURES))
print("Training cells:", len(train))
print("Prediction cells:", len(pred))

# 02 | SHAP EXPLAINABILITY

print("\n02 | SHAP EXPLAINABILITY")

encoded = prep.transform(XP)
encoded_names = prep.get_feature_names_out()

explainer = shap.TreeExplainer(model)

parts = []

for start in tqdm(
    range(0, len(encoded), 1024),
    desc="TreeSHAP"
):
    values = explainer.shap_values(
        encoded[start:start + 1024]
    )
    parts.append(np.asarray(values))

shap_encoded = np.concatenate(parts, axis=0)

base = float(
    np.asarray(explainer.expected_value).reshape(-1)[0]
)

raw_prediction = model.predict(encoded)
reconstructed = base + shap_encoded.sum(axis=1)

max_error = float(
    np.max(np.abs(raw_prediction - reconstructed))
)

assert np.allclose(
    raw_prediction,
    reconstructed,
    atol=1e-3,
    rtol=1e-4
), "SHAP additivity verification failed"

grouped = np.zeros(
    (len(pred), len(FEATURES)),
    dtype=np.float32
)

assigned = []

for j, name in enumerate(encoded_names):

    clean = name.split("__", 1)[-1]

    matches = [
        f for f in FEATURES
        if clean == f or clean.startswith(f + "_")
    ]

    assert len(matches) == 1, name

    feature = matches[0]
    grouped[:, FEATURES.index(feature)] += shap_encoded[:, j]
    assigned.append(feature)

assert set(assigned) == set(FEATURES)

assert np.allclose(
    grouped.sum(axis=1),
    shap_encoded.sum(axis=1),
    atol=1e-3
)

importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": np.abs(grouped).mean(axis=0),
    "mean_signed_shap": grouped.mean(axis=0)
}).sort_values("mean_absolute_shap", ascending=False)

importance["importance_pct"] = (
    importance.mean_absolute_shap /
    importance.mean_absolute_shap.sum() * 100
)

importance.to_csv(
    REPORTS / "71_shap_importance.csv", index=False
)

shap_table = pd.DataFrame(grouped, columns=FEATURES)
shap_table.insert(0, "cell_id", pred.cell_id.to_numpy())

shap_table.to_parquet(
    OUT / "71_grouped_shap_values.parquet",
    index=False
)

np.savez_compressed(
    OUT / "71_encoded_shap_values.npz",
    shap_values=shap_encoded,
    feature_names=np.asarray(encoded_names, dtype=str),
    feature_values=encoded,
    cell_id=pred.cell_id.to_numpy(dtype=str),
    base_value=base
)

top5 = importance.feature.head(5).tolist()

dependence = pred[
    ["cell_id", "longitude", "latitude", "ward_number"]
].copy()

for feature in top5:
    dependence[feature] = XP[feature].to_numpy()
    dependence[f"shap_{feature}"] = grouped[
        :, FEATURES.index(feature)
    ]

dependence.to_parquet(
    OUT / "71_shap_dependence.parquet", index=False
)

dominant = np.abs(grouped).argmax(axis=1)

pred["dominant_predictor_code"] = dominant + 1
pred["dominant_predictor"] = np.asarray(FEATURES)[dominant]

pred["dominant_shap_value"] = grouped[
    np.arange(len(pred)), dominant
]

pred["raw_model_prediction"] = raw_prediction
pred["prediction_clipped"] = (
    (raw_prediction < 0) | (raw_prediction > 100)
)

print("SHAP explained cells:", len(grouped))
print("Maximum SHAP additivity error:", max_error)
print("Clipped predictions:", pred.prediction_clipped.sum())
print("\nTop 10 environmental predictors:")
print(importance.head(10).round(5).to_string(index=False))

# 03 | HELD-OUT PERMUTATION IMPORTANCE

print("\n03 | SPATIAL PERMUTATION IMPORTANCE")

records = []

for fold, path in enumerate(
    tqdm(
        meta["fold_models"]["XGB"],
        desc="Spatial permutation importance"
    ), 1
):

    b = joblib.load(path)
    mask = cv.outer_fold.to_numpy() == fold

    xv = X.loc[mask].reset_index(drop=True)
    yv = y[mask]

    baseline = rmse(yv, infer(b, xv))

    for feature in FEATURES:
        for repeat in range(3):

            shuffled = xv.copy()
            shuffled[feature] = rng.permutation(
                xv[feature].to_numpy()
            )

            score = rmse(yv, infer(b, shuffled))

            records.append({
                "fold": fold,
                "feature": feature,
                "repeat": repeat + 1,
                "validation_cells": len(yv),
                "rmse_increase": score - baseline
            })

permutation = pd.DataFrame(records)

permutation.to_csv(
    REPORTS / "71_permutation_fold_results.csv",
    index=False
)

perm_summary = permutation.groupby("feature").agg(
    mean_rmse_increase=("rmse_increase", "mean"),
    std_rmse_increase=("rmse_increase", "std")
).reset_index().sort_values(
    "mean_rmse_increase", ascending=False
)

perm_summary.to_csv(
    REPORTS / "71_permutation_importance.csv",
    index=False
)

print(perm_summary.head(10).round(5).to_string(index=False))

# 04 | SECONDARY 3 KM SPATIAL VALIDATION

print("\n04 | SECONDARY 3 KM SPATIAL VALIDATION")

block_xy = np.floor(coords / 3000).astype(int)

groups = np.array([
    f"{a}_{b}" for a, b in block_xy
])

splits = None

for seed in range(SEED, SEED + 50):

    candidate = []

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    for tr, va in splitter.split(X, binary, groups):

        distance = cKDTree(coords[va]).query(
            coords[tr], k=1
        )[0]

        tr = tr[distance > BUFFER]

        if (
            len(tr) == 0 or
            np.unique(binary[tr]).size < 2 or
            np.unique(binary[va]).size < 2
        ):
            break

        candidate.append((tr, va))

    if len(candidate) == 5:
        splits = candidate
        secondary_seed = seed
        break

assert splits is not None, "No valid secondary partition"

secondary = np.full(len(y), np.nan)
secondary_fold = np.zeros(len(y), dtype=int)
secondary_baseline = np.full(len(y), np.nan)

secondary_records = []

for fold, (tr, va) in enumerate(
    tqdm(splits, desc="3 km spatial sensitivity"), 1
):

    p = clone(prep)
    xx = p.fit_transform(X.iloc[tr])

    m = clone(model)
    m.set_params(n_jobs=JOBS)
    m.fit(xx, y[tr])

    values = np.clip(
        m.predict(p.transform(X.iloc[va])),
        0, 100
    )

    secondary[va] = values
    secondary_fold[va] = fold
    secondary_baseline[va] = y[tr].mean()

    secondary_records.append({
        "fold": fold,
        "training_cells": len(tr),
        "validation_cells": len(va),
        "validation_positive": int(binary[va].sum()),
        **metrics(y[va], values)
    })

assert np.isfinite(secondary).all()

secondary_metrics = metrics(y, secondary)

secondary_metrics["mean_baseline_RMSE"] = rmse(
    y, secondary_baseline
)

secondary_metrics["zero_baseline_RMSE"] = rmse(
    y, np.zeros(len(y))
)

secondary_metrics["beats_both_baselines"] = bool(
    secondary_metrics["RMSE"] <
    min(
        secondary_metrics["mean_baseline_RMSE"],
        secondary_metrics["zero_baseline_RMSE"]
    )
)

pd.DataFrame(secondary_records).to_csv(
    REPORTS / "71_secondary_spatial_folds.csv",
    index=False
)

cv["oof_XGB_3000m"] = secondary
cv["secondary_fold"] = secondary_fold

primary_metrics = metrics(y, cv.oof_XGB.to_numpy())

sensitivity = pd.DataFrame([
    {
        "design": "2000m_nested_XGB",
        **primary_metrics
    },
    {
        "design": "3000m_fixed_parameters_XGB",
        **secondary_metrics
    }
])

sensitivity.to_csv(
    REPORTS / "71_spatial_sensitivity.csv",
    index=False
)

print(sensitivity.round(5).to_string(index=False))

# 05 | RESIDUAL SPATIAL AUTOCORRELATION

print("\n05 | MORAN'S I RESIDUAL ANALYSIS")

pairs = cKDTree(coords).query_pairs(
    r=142,
    output_type="ndarray"
)

assert len(pairs) > 0

i, j = pairs.T
connected = np.unique(pairs.ravel())

def moran(values):

    z = values - values.mean()
    denominator = np.square(z).sum()

    return float(
        len(z) / len(pairs) *
        np.sum(z[i] * z[j]) /
        denominator
    )

residual = y - cv.oof_XGB.to_numpy()
observed = moran(residual)
expected = -1 / (len(residual) - 1)

simulated = np.asarray([
    moran(rng.permutation(residual))
    for _ in tqdm(
        range(999), desc="Moran permutations"
    )
])

p_value = (
    1 + np.sum(
        np.abs(simulated - expected) >=
        abs(observed - expected)
    )
) / 1000

moran_result = {
    "moran_I": observed,
    "expected_I": expected,
    "permutation_p_value": float(p_value),
    "permutations": 999,
    "neighbour_pairs": len(pairs),
    "isolated_cells": len(y) - len(connected),
    "weights": "Binary symmetric queen contiguity",
    "residual_source": "XGB outer-fold predictions"
}

(REPORTS / "71_residual_moran.json").write_text(
    json.dumps(moran_result, indent=2)
)

cv["residual_XGB"] = residual

cv.to_parquet(
    OUT / "71_spatial_validation_enriched.parquet",
    index=False
)

print("Moran's I:", round(observed, 5))
print("Permutation p-value:", p_value)
print("Neighbour pairs:", len(pairs))

# 06 | RELATIVE SUSCEPTIBILITY CLASSIFICATION

print("\n06 | RELATIVE SUSCEPTIBILITY CLASSIFICATION")

score = pred.modelled_detection_frequency_pct

percentile = score.rank(
    method="average", pct=True
) * 100

classes = np.clip(
    np.ceil(percentile / 20), 1, 5
).astype(int)

classes.loc[score == 0] = 1

pred["relative_susceptibility_percentile"] = percentile
pred["relative_susceptibility_class"] = classes

labels = {
    1: "Very Low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very High"
}

pred["relative_susceptibility_label"] = classes.map(labels)
pred["high_relative_susceptibility"] = classes >= 4

pred["reliability_warning"] = (
    pred.extrapolation_flag |
    ~pred.historical_support_sufficient
)

class_summary = pred.groupby(
    "relative_susceptibility_class"
).agg(
    cells=("cell_id", "size"),
    minimum_score=("modelled_detection_frequency_pct", "min"),
    maximum_score=("modelled_detection_frequency_pct", "max"),
    mean_score=("modelled_detection_frequency_pct", "mean")
).reindex(range(1, 6)).reset_index()

class_summary["cells"] = (
    class_summary.cells.fillna(0).astype(int)
)

class_summary["class_name"] = (
    class_summary.relative_susceptibility_class.map(labels)
)

class_summary["area_km2"] = class_summary.cells * 0.01

class_summary["modelled_area_pct"] = (
    class_summary.cells / len(pred) * 100
)

class_summary.to_csv(
    REPORTS / "72_susceptibility_class_summary.csv",
    index=False
)

print(class_summary.round(5).to_string(index=False))

# 07 | GEOSPATIAL RASTER EXPORTS

print("\n07 | GEOSPATIAL EXPORTS")

with rasterio.open(
    DB / "67_final_predictor_stack.tif"
) as src:
    profile = src.profile.copy()

profile.update(
    count=1,
    dtype="float32",
    nodata=NODATA,
    compress="deflate",
    predictor=3
)

shape = (profile["height"], profile["width"])

def export_raster(name, data, column, units):

    arr = np.full(shape, NODATA, dtype=np.float32)

    rr = data.row.to_numpy(dtype=int)
    cc = data.column.to_numpy(dtype=int)
    values = data[column].to_numpy(dtype=float)

    assert not data.duplicated(["row", "column"]).any()

    arr[rr, cc] = np.where(
        np.isfinite(values), values, NODATA
    )

    path = OUT / f"{name}.tif"

    with rasterio.open(path, "w", **profile) as dst:

        dst.write(arr, 1)
        dst.set_band_description(1, column)

        dst.update_tags(
            units=units,
            scientific_status="EXPERIMENTAL",
            confirmed_flood_probability="NO"
        )

    with rasterio.open(path) as check:
        assert check.crs.to_epsg() == 32646
        assert check.shape == shape
        assert check.transform == profile["transform"]

    return str(path)

layers = [
    (
        "72_modelled_detection_frequency",
        pred, "modelled_detection_frequency_pct", "%"
    ),
    (
        "72_relative_susceptibility",
        pred, "relative_susceptibility_class", "class 1-5"
    ),
    (
        "72_relative_percentile",
        pred, "relative_susceptibility_percentile", "%"
    ),
    (
        "72_model_variability",
        pred, "spatial_model_variability", "percentage points"
    ),
    (
        "72_historical_observation_support",
        df, SUPPORT, "pixel-observations"
    ),
    (
        "72_support_sufficient",
        pred, "historical_support_sufficient", "binary"
    ),
    (
        "72_extrapolation_warning",
        pred, "extrapolation_flag", "binary"
    ),
    (
        "72_reliability_warning",
        pred, "reliability_warning", "binary"
    ),
    (
        "72_dominant_predictor",
        pred, "dominant_predictor_code", "category"
    ),
    (
        "72_dominant_shap_value",
        pred, "dominant_shap_value", "percentage points"
    ),
    (
        "72_spatial_cv_residual",
        cv, "residual_XGB", "percentage points"
    )
]

raster_inventory = []

for name, data, column, units in tqdm(
    layers, desc="GeoTIFF export"
):

    path = export_raster(name, data, column, units)

    raster_inventory.append({
        "layer": name,
        "feature": column,
        "units": units,
        "resolution_m": 100,
        "path": path
    })

pd.DataFrame(raster_inventory).to_csv(
    REPORTS / "72_raster_inventory.csv",
    index=False
)

pd.DataFrame({
    "code": np.arange(1, len(FEATURES) + 1),
    "feature": FEATURES
}).to_csv(
    REPORTS / "72_dominant_predictor_legend.csv",
    index=False
)

# 08 | WARD-LEVEL SUSCEPTIBILITY

print("\n08 | WARD-LEVEL SUSCEPTIBILITY")

ward = pred.groupby("ward_number").agg(
    modelled_cells=("cell_id", "size"),
    mean_detection_score=("modelled_detection_frequency_pct", "mean"),
    median_detection_score=("modelled_detection_frequency_pct", "median"),
    maximum_detection_score=("modelled_detection_frequency_pct", "max"),
    mean_relative_percentile=("relative_susceptibility_percentile", "mean"),
    mean_model_variability=("spatial_model_variability", "mean"),
    high_relative_cells=("high_relative_susceptibility", "sum"),
    sufficient_support_cells=("historical_support_sufficient", "sum"),
    extrapolation_cells=("extrapolation_flag", "sum"),
    reliability_warning_cells=("reliability_warning", "sum")
).reset_index()

total = df.groupby("ward_number").size().rename(
    "total_analytical_cells"
).reset_index()

ward = total.merge(ward, on="ward_number", how="left")

ward["modelled_coverage_pct"] = (
    ward.modelled_cells.fillna(0) /
    ward.total_analytical_cells * 100
)

ward["high_relative_area_km2"] = (
    ward.high_relative_cells * 0.01
)

ward["high_relative_cell_pct"] = (
    ward.high_relative_cells /
    ward.modelled_cells * 100
)

ward["sufficient_support_pct"] = (
    ward.sufficient_support_cells /
    ward.modelled_cells * 100
)

ward["susceptibility_rank"] = ward[
    "mean_detection_score"
].rank(
    ascending=False,
    method="min"
).astype("Int64")

ward = ward.sort_values("susceptibility_rank")

ward.to_csv(
    REPORTS / "72_ward_susceptibility.csv",
    index=False
)

wards = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_wards.gpkg"
).to_crs(32646)

wards = wards.merge(
    ward, on="ward_number", how="left",
    validate="one_to_one"
)

assert len(wards) == 60

wards.to_file(
    OUT / "72_ward_susceptibility.gpkg",
    driver="GPKG"
)

pred.to_parquet(
    OUT / "72_geoai_spatial_predictions.parquet",
    index=False
)

points = gpd.GeoDataFrame(
    pred,
    geometry=gpd.points_from_xy(
        pred.easting, pred.northing
    ),
    crs="EPSG:32646"
)

points.to_file(
    OUT / "72_geoai_spatial_predictions.gpkg",
    driver="GPKG"
)

print("\nTop 10 wards by mean experimental score:")

print(ward[[
    "ward_number",
    "susceptibility_rank",
    "mean_detection_score",
    "high_relative_cell_pct",
    "modelled_coverage_pct"
]].head(10).round(4).to_string(index=False))

# 09 | FINAL METADATA

metadata = {
    "step": "71-72",
    "model": "XGB",
    "predictors": FEATURES,
    "prediction_cells": len(pred),
    "training_cells": len(train),
    "shap_explained_cells": len(grouped),
    "shap_additivity_maximum_error": max_error,
    "shap_base_value": base,
    "shap_explains_raw_unclipped_predictions": True,
    "clipped_prediction_cells": int(
        pred.prediction_clipped.sum()
    ),
    "top_five_shap_predictors": top5,
    "permutation_repeats": 3,
    "primary_spatial_metrics": primary_metrics,
    "secondary_spatial_metrics": secondary_metrics,
    "secondary_block_size_m": 3000,
    "secondary_partition_seed": secondary_seed,
    "secondary_validation_reuses_selected_parameters": True,
    "secondary_validation_is_independent_test": False,
    "moran_residual_analysis": moran_result,
    "susceptibility_classes": labels,
    "classification_method": (
        "Relative average percentile ranks; "
        "zero predictions assigned class 1"
    ),
    "raster_outputs": len(raster_inventory),
    "ward_outputs": len(ward),
    "extrapolation_cells": int(
        pred.extrapolation_flag.sum()
    ),
    "reliability_warning_cells": int(
        pred.reliability_warning.sum()
    ),
    "model_variability_is_confidence_interval": False,
    "ward_rank_is_exposure_or_risk_rank": False,
    "independent_flood_validation": False,
    "confirmed_flood_probability": False,
    "operational_flood_model_approved": False,
    "scientific_adoption_hold_preserved": True,
    "synthetic_data_created": False,
    "missing_values_imputed": False,
    "elapsed_minutes": (time.time() - START) / 60,
    "status": "EXPERIMENTAL_GEOAI_SPATIAL_OUTPUTS_COMPLETE"
}

(REPORTS / "72_geoai_spatial_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 78)
print("STEP 71-72 | PROCESSING COMPLETE")
print("Selected model: XGBoost")
print("SHAP explained cells:", len(grouped))
print("Environmental predictors:", len(FEATURES))
print("Primary XGB RMSE:", round(primary_metrics["RMSE"], 5))
print("Secondary 3 km RMSE:", round(secondary_metrics["RMSE"], 5))
print("Secondary baseline skill:",
      secondary_metrics["beats_both_baselines"])
print("Moran's I:", round(observed, 5))
print("Moran p-value:", p_value)
print("Susceptibility classes: 5 defined")
print("Raster outputs:", len(raster_inventory))
print("Ward outputs:", len(ward))
print("Extrapolation cells:", int(pred.extrapolation_flag.sum()))
print("Reliability warning cells:", int(pred.reliability_warning.sum()))
print("Synthetic data created: NO")
print("New downloads: NO")
print("Operational flood model approved: NO")
print("Scientific adoption hold preserved: YES")
print("Elapsed minutes:", round((time.time()-START)/60, 2))
print("Status:", metadata["status"])
print("Outputs:", OUT)
print("=" * 78)
