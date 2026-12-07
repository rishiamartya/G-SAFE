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

from sklearn.base import clone
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)
from scipy.spatial import cKDTree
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
GEO = PROCESSED / "geoai"
PREV = GEO / "spatial_outputs"
OUT = GEO / "refined_outputs"

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 78)
print("STEP 73 | FINAL GEOAI REFINEMENT")
print("=" * 78)

# 01 | LOAD EXISTING VERIFIED DATABASE

meta = json.loads(
    (REPORTS / "70_geoai_metadata.json").read_text()
)

assert meta["baseline_skill_pass"]
assert meta["scientific_adoption_hold_preserved"]
assert not meta["operational_flood_model_approved"]

FEATURES = meta["predictors"]
MIN_SUPPORT = meta["minimum_support"]

df = pd.read_parquet(
    DB / "69_experimental_model_features.parquet"
)

pred = pd.read_parquet(
    PREV / "72_geoai_spatial_predictions.parquet"
)

cv = pd.read_parquet(
    GEO / "70_spatial_cv_predictions.parquet"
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

assert len(train) == 14023
assert len(pred) == 17363
assert np.isfinite(X.to_numpy(dtype=float)).all()
assert np.isfinite(XP.to_numpy(dtype=float)).all()

print("\n01 | DATABASE VERIFIED")
print("Training cells:", len(train))
print("Prediction cells:", len(pred))
print("Predictors:", len(FEATURES))

# 02 | EXISTING VALIDATION PERFORMANCE

print("\n02 | COMPLEMENTARY MODEL VALIDATION")

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def evaluate(score):
    return {
        "RMSE": rmse(y, score),
        "MAE": float(mean_absolute_error(y, score)),
        "AP": float(average_precision_score(binary, score)),
        "ROC_AUC": float(roc_auc_score(binary, score))
    }

xgb_oof = cv.oof_XGB.to_numpy()
rf_oof = cv.oof_HURDLE_RF.to_numpy()
occ_oof = cv.oof_occurrence_probability.to_numpy()

assert np.isfinite(rf_oof).all()
assert np.isfinite(occ_oof).all()
assert np.all((occ_oof >= 0) & (occ_oof <= 1))

xgb_metrics = evaluate(xgb_oof)
rf_metrics = evaluate(rf_oof)

occ_metrics = {
    "AP": float(average_precision_score(binary, occ_oof)),
    "ROC_AUC": float(roc_auc_score(binary, occ_oof)),
    "Brier": float(brier_score_loss(binary, occ_oof)),
    "prevalence": float(binary.mean())
}

fold_prevalence = np.full(len(y), np.nan)

coords = train[["easting", "northing"]].to_numpy()
fold_ids = cv.outer_fold.to_numpy()

for fold in sorted(np.unique(fold_ids)):
    va = np.flatnonzero(fold_ids == fold)
    tr = np.flatnonzero(fold_ids != fold)

    distance = cKDTree(coords[va]).query(coords[tr])[0]
    tr = tr[distance > meta["buffer_m"]]

    fold_prevalence[va] = binary[tr].mean()

assert np.isfinite(fold_prevalence).all()

occ_metrics["baseline_Brier"] = float(
    brier_score_loss(binary, fold_prevalence)
)

occ_metrics["Brier_skill"] = float(
    1 - occ_metrics["Brier"] /
    occ_metrics["baseline_Brier"]
)

skill_pass = bool(
    rf_metrics["RMSE"] <
    min(rmse(y, np.zeros(len(y))),
        rmse(y, cv.baseline_mean.to_numpy()))
    and occ_metrics["AP"] > binary.mean()
    and occ_metrics["Brier_skill"] > 0
)

print("XGBoost:", xgb_metrics)
print("Two-stage RF:", rf_metrics)
print("Occurrence model:", occ_metrics)
print("Complementary skill gate:", skill_pass)

assert skill_pass, "Complementary model requires review"

# 03 | FIT EXISTING OPTIMISED TWO-STAGE MODEL

print("\n03 | FINAL COMPLEMENTARY MODEL FIT")

params = meta["final_search"]["HURDLE_RF"]["params"]

template = joblib.load(
    meta["fold_models"]["HURDLE_RF"][0]
)

prep = clone(template["preprocessor"])
xx = prep.fit_transform(X)

classifier = clone(template["model"]["classifier"])
regressor = clone(template["model"]["regressor"])

classifier.set_params(
    **params, n_jobs=JOBS, random_state=SEED
)

regressor.set_params(
    **params, n_jobs=JOBS, random_state=SEED
)

classifier.fit(xx, binary)
regressor.fit(xx[binary == 1], y[binary == 1])

bundle = {
    "family": "HURDLE_RF",
    "preprocessor": prep,
    "model": {
        "classifier": classifier,
        "regressor": regressor
    },
    "params": params,
    "features": FEATURES
}

joblib.dump(
    bundle,
    MODELS / "73_complementary_hurdle_rf.joblib",
    compress=3
)

def infer(b, data):
    z = b["preprocessor"].transform(data)
    models = b["model"]

    probability = models["classifier"].predict_proba(z)[:, 1]
    magnitude = models["regressor"].predict(z)

    return probability, magnitude, probability * magnitude

probability, magnitude, combined = infer(bundle, XP)

assert np.isfinite(combined).all()
assert np.all((probability >= 0) & (probability <= 1))
assert np.all((combined >= 0) & (combined <= 100))

pred["rf_detection_occurrence_score"] = probability
pred["rf_conditional_frequency_pct"] = magnitude
pred["rf_expected_detection_frequency_pct"] = combined

print("Selected parameters:", params)
print("Negative combined predictions:", int((combined < 0).sum()))
print("Zero occurrence scores:", int((probability == 0).sum()))
print("Zero combined predictions:", int((combined == 0).sum()))

# 04 | CROSS-FOLD MODEL VARIABILITY

print("\n04 | COMPLEMENTARY MODEL VARIABILITY")

occ_folds = []
combined_folds = []

for path in tqdm(
    meta["fold_models"]["HURDLE_RF"],
    desc="Fold predictions"
):
    b = joblib.load(path)
    p, m, c = infer(b, XP)

    occ_folds.append(p)
    combined_folds.append(c)

pred["rf_occurrence_variability"] = np.std(
    occ_folds, axis=0, ddof=1
)

pred["rf_frequency_variability"] = np.std(
    combined_folds, axis=0, ddof=1
)

# 05 | TIE-AWARE RELATIVE CLASSIFICATION

print("\n05 | REFINED SUSCEPTIBILITY CLASSIFICATION")

# Zero scores form class 1.
# Positive scores are divided into four relative groups.
# Identical scores remain in the same class.

score = pred.rf_detection_occurrence_score
positive = score > 0

classes = pd.Series(1, index=pred.index, dtype=int)
percentile = pd.Series(0.0, index=pred.index)

positive_rank = score.loc[positive].rank(
    method="average", pct=True
)

percentile.loc[positive] = positive_rank * 100

classes.loc[positive] = (
    np.ceil(positive_rank * 4)
    .clip(1, 4).astype(int) + 1
)

labels = {
    1: "Very Low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very High"
}

pred["refined_susceptibility_class"] = classes
pred["refined_susceptibility_label"] = classes.map(labels)
pred["positive_score_percentile"] = percentile
pred["refined_high_relative"] = classes >= 4

# Preserve original reliability warnings.
pred["refined_reliability_warning"] = (
    pred.reliability_warning.astype(bool)
)

summary = pred.groupby(
    "refined_susceptibility_class"
).agg(
    cells=("cell_id", "size"),
    minimum_score=("rf_detection_occurrence_score", "min"),
    maximum_score=("rf_detection_occurrence_score", "max"),
    mean_score=("rf_detection_occurrence_score", "mean")
).reindex(range(1, 6)).reset_index()

summary["cells"] = summary.cells.fillna(0).astype(int)

summary["class_name"] = (
    summary.refined_susceptibility_class.map(labels)
)

summary["area_km2"] = summary.cells * 0.01
summary["modelled_area_pct"] = summary.cells / len(pred) * 100

summary.to_csv(
    REPORTS / "73_refined_class_summary.csv",
    index=False
)

populated = int((summary.cells > 0).sum())

assert summary.cells.sum() == len(pred)

print(summary.round(6).to_string(index=False))
print("Populated classes:", populated)

# 06 | RESIDUAL SPATIAL DIAGNOSTIC

print("\n06 | RESIDUAL SPATIAL DIAGNOSTIC")

pairs = cKDTree(coords).query_pairs(
    r=142, output_type="ndarray"
)

i, j = pairs.T

def moran(values):
    z = values - values.mean()

    return float(
        len(z) / len(pairs) *
        np.sum(z[i] * z[j]) /
        np.square(z).sum()
    )

xgb_moran = moran(y - xgb_oof)
rf_moran = moran(y - rf_oof)

print("XGBoost residual Moran's I:", round(xgb_moran, 5))
print("Two-stage RF residual Moran's I:", round(rf_moran, 5))

# 07 | ALIGNED GEOSPATIAL OUTPUTS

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
rr = pred.row.to_numpy(dtype=int)
cc = pred.column.to_numpy(dtype=int)

assert not pred.duplicated(["row", "column"]).any()

layers = {
    "73_detection_occurrence_score":
        ("rf_detection_occurrence_score", "0-1 model score"),

    "73_expected_detection_frequency":
        ("rf_expected_detection_frequency_pct", "%"),

    "73_conditional_detection_frequency":
        ("rf_conditional_frequency_pct", "%"),

    "73_refined_susceptibility":
        ("refined_susceptibility_class", "class 1-5"),

    "73_occurrence_variability":
        ("rf_occurrence_variability", "score standard deviation"),

    "73_frequency_variability":
        ("rf_frequency_variability", "percentage points"),

    "73_reliability_warning":
        ("refined_reliability_warning", "binary")
}

inventory = []

for name, (column, units) in tqdm(
    layers.items(), desc="Raster exports"
):
    arr = np.full(shape, NODATA, dtype=np.float32)
    arr[rr, cc] = pred[column].to_numpy(dtype=np.float32)

    path = OUT / f"{name}.tif"

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)
        dst.set_band_description(1, column)

        dst.update_tags(
            units=units,
            scientific_status="EXPERIMENTAL",
            confirmed_flood_probability="NO"
        )

    with rasterio.open(path) as src:
        assert src.shape == shape
        assert src.crs.to_epsg() == 32646
        assert src.transform == profile["transform"]

    inventory.append({
        "layer": name,
        "column": column,
        "units": units,
        "resolution_m": 100,
        "path": str(path)
    })

pd.DataFrame(inventory).to_csv(
    REPORTS / "73_raster_inventory.csv",
    index=False
)

# 08 | REFINED WARD PRIORITISATION

print("\n08 | WARD PRIORITISATION")

ward = pred.groupby("ward_number").agg(
    modelled_cells=("cell_id", "size"),
    mean_occurrence_score=("rf_detection_occurrence_score", "mean"),
    mean_expected_frequency=("rf_expected_detection_frequency_pct", "mean"),
    mean_xgb_frequency=("modelled_detection_frequency_pct", "mean"),
    high_relative_cells=("refined_high_relative", "sum"),
    mean_occurrence_variability=("rf_occurrence_variability", "mean"),
    reliability_warning_cells=("refined_reliability_warning", "sum")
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

ward["reliability_warning_pct"] = (
    ward.reliability_warning_cells /
    ward.modelled_cells * 100
)

ward["refined_susceptibility_rank"] = (
    ward.mean_occurrence_score.rank(
        ascending=False, method="min"
    ).astype("Int64")
)

ward = ward.sort_values("refined_susceptibility_rank")

ward.to_csv(
    REPORTS / "73_refined_ward_susceptibility.csv",
    index=False
)

wards = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_wards.gpkg"
).to_crs(32646)

wards = wards.merge(
    ward, on="ward_number", how="left",
    validate="one_to_one"
)

assert len(wards) == 60

wards.to_file(
    OUT / "73_refined_ward_susceptibility.gpkg",
    driver="GPKG"
)

pred.to_parquet(
    OUT / "73_refined_spatial_predictions.parquet",
    index=False
)

print(ward[[
    "ward_number",
    "refined_susceptibility_rank",
    "mean_occurrence_score",
    "high_relative_cell_pct",
    "modelled_coverage_pct"
]].head(10).round(5).to_string(index=False))

# 09 | FINAL SCIENTIFIC METADATA

metadata = {
    "step": 73,
    "primary_frequency_model": "XGB",
    "complementary_model": "HURDLE_RF",
    "prioritisation_variable": "rf_detection_occurrence_score",
    "predictors": FEATURES,
    "training_cells": len(train),
    "prediction_cells": len(pred),
    "xgb_metrics": xgb_metrics,
    "hurdle_rf_metrics": rf_metrics,
    "occurrence_metrics": occ_metrics,
    "complementary_skill_pass": skill_pass,
    "xgb_residual_moran_I": xgb_moran,
    "hurdle_rf_residual_moran_I": rf_moran,
    "defined_classes": 5,
    "populated_classes": populated,
    "classification": "Zero class plus four positive-score rank groups",
    "class_labels": labels,
    "raster_outputs": len(inventory),
    "ward_outputs": len(ward),
    "reliability_warning_cells": int(
        pred.refined_reliability_warning.sum()
    ),
    "original_xgb_outputs_preserved": True,
    "original_shap_explains_xgb_only": True,
    "model_selection_refinement_post_hoc": True,
    "independent_flood_validation": False,
    "confirmed_flood_probability": False,
    "probability_calibration_completed": False,
    "operational_flood_model_approved": False,
    "scientific_adoption_hold_preserved": True,
    "synthetic_data_created": False,
    "missing_values_imputed": False,
    "hyperparameter_search_repeated": False,
    "elapsed_seconds": time.time() - START,
    "status": (
        "REFINED_EXPERIMENTAL_GEOAI_READY"
        if populated == 5 else
        "REFINED_CLASSIFICATION_REVIEW_REQUIRED"
    )
}

(REPORTS / "73_geoai_refinement_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 78)
print("STEP 73 | REFINEMENT COMPLETE")
print("Primary frequency model: XGBoost")
print("Complementary model: Two-stage RF")
print("Prediction cells:", len(pred))
print("Populated susceptibility classes:", populated)
print("Occurrence AP:", round(occ_metrics["AP"], 5))
print("Occurrence ROC-AUC:", round(occ_metrics["ROC_AUC"], 5))
print("Occurrence Brier skill:", round(occ_metrics["Brier_skill"], 5))
print("Complementary RMSE:", round(rf_metrics["RMSE"], 5))
print("Complementary residual Moran's I:", round(rf_moran, 5))
print("Raster outputs:", len(inventory))
print("Ward outputs:", len(ward))
print("Negative combined predictions:", int((combined < 0).sum()))
print("Reliability warning cells:", int(pred.refined_reliability_warning.sum()))
print("Original XGBoost outputs preserved: YES")
print("Hyperparameter optimisation repeated: NO")
print("New downloads: NO")
print("Synthetic data created: NO")
print("Operational flood model approved: NO")
print("Scientific adoption hold preserved: YES")
print("Elapsed seconds:", round(time.time() - START, 2))
print("Status:", metadata["status"])
print("Outputs:", OUT)
print("=" * 78)
