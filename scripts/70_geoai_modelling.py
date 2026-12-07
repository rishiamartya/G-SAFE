
cat > scripts/70_geoai_modelling.py <<'PY'
import sys
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
import joblib
import shap

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.inspection import permutation_importance
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

warnings.filterwarnings("ignore", category=FutureWarning)

print("=" * 65)
print("FLOODWATCH GUWAHATI")
print("STEP 70 | GEOAI MODELLING AND EXPLAINABILITY")
print("=" * 65)

SEED = 42
BLOCK_SIZE = 2000
MIN_SUPPORT = 1000
N_TREES = 200
N_FOLDS = 5

SOURCE = PROCESSED / "spatial_database"
DEST = PROCESSED / "geoai"

for folder in [DEST, MODELS, MAPS, CHARTS, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

TARGET = "historical_detection_frequency_pct"
SUPPORT = "historical_valid_pixel_observations"

df = pd.read_parquet(
    SOURCE / "09_spatial_features.parquet"
)

inventory = pd.read_csv(
    REPORTS / "09_feature_inventory.csv"
)

# =====================================================
# 1. PREDICTOR SCREENING
# =====================================================

print("\n01 | PREDICTOR SCREENING")

predictors = inventory.loc[
    inventory["role"].eq("predictor"),
    "feature"
].tolist()

# Exclude unverified rainfall band.
# Exclude all historical evidence from predictors.

excluded = {
    "mean_monsoon_rainfall_mm":
        "Rainfall band order not independently verified",
    "surface_water_occurrence":
        "Sparse supplementary layer",
    "historical_detection_frequency_pct":
        "Target leakage",
    "historical_valid_pixel_observations":
        "Observation support only",
    "historical_candidate_pixel_observations":
        "Target leakage"
}

predictors = [
    name for name in predictors
    if name not in excluded
    and name in df.columns
]

screening = []

for name in predictors.copy():

    values = df[name].replace(
        [np.inf, -np.inf], np.nan
    )

    df[name] = values

    missing = values.isna().mean() * 100
    unique = values.nunique()

    status = "RETAINED"

    if missing > 20 or unique <= 1:

        predictors.remove(name)
        status = "EXCLUDED"

    screening.append({
        "predictor": name,
        "missing_pct": missing,
        "unique_values": unique,
        "status": status
    })

    print(
        f"[{status}] {name} | "
        f"Missing: {missing:.2f}%"
    )

pd.DataFrame(screening).to_csv(
    REPORTS / "70_predictor_screening.csv",
    index=False
)

assert len(predictors) > 0
assert TARGET not in predictors
assert SUPPORT not in predictors

categorical = [
    name for name in predictors
    if name.startswith("lulc")
    or name == "soil_texture"
]

continuous = [
    name for name in predictors
    if name not in categorical
]

print(f"Retained predictors: {len(predictors)}")
print(f"Continuous: {len(continuous)}")
print(f"Categorical: {len(categorical)}")

# =====================================================
# 2. TRAINING DATABASE
# =====================================================

print("\n02 | TRAINING DATABASE")

complete = df[predictors].notna().all(axis=1)

eligible = (
    complete
    & df[TARGET].notna()
    & df[TARGET].between(0, 100)
    & df[SUPPORT].ge(MIN_SUPPORT)
)

train = df.loc[eligible].copy().reset_index(drop=True)

assert len(train) > 100, "Insufficient training cells"
assert train[TARGET].nunique() > 1

# Spatial blocks of 2 km x 2 km.

train["spatial_block"] = (
    np.floor(
        train["easting"] / BLOCK_SIZE
    ).astype(int).astype(str)
    + "_"
    + np.floor(
        train["northing"] / BLOCK_SIZE
    ).astype(int).astype(str)
)

X = train[predictors]
y = train[TARGET].to_numpy()

groups = train["spatial_block"].to_numpy()

# Support is a reliability proxy, not an independent
# sample count. Square-root weighting limits dominance.

weights = np.sqrt(
    train[SUPPORT].to_numpy(dtype=float)
)

weights /= weights.mean()

print(f"Municipal cells: {len(df):,}")
print(f"Training cells: {len(train):,}")
print(f"Spatial blocks: {len(np.unique(groups))}")
print(f"Minimum support: {MIN_SUPPORT}")
print(f"Mean target: {y.mean():.4f}%")
print(f"Maximum target: {y.max():.4f}%")

assert len(np.unique(groups)) >= N_FOLDS

# =====================================================
# 3. MODEL DEFINITION
# =====================================================

def make_model():

    transformers = []

    if continuous:

        transformers.append(
            ("continuous", "passthrough", continuous)
        )

    if categorical:

        transformers.append((
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical
        ))

    preprocessing = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )

    model = RandomForestRegressor(
        n_estimators=N_TREES,
        max_depth=16,
        min_samples_leaf=5,
        max_features=0.7,
        random_state=SEED,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model)
    ])


def evaluate(actual, predicted):

    rho = spearmanr(
        actual, predicted
    ).statistic

    return {
        "mae": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "r2": float(
            r2_score(actual, predicted)
        ),
        "spearman_rho": float(rho)
    }


# =====================================================
# 4. SPATIAL CROSS-VALIDATION
# =====================================================

print("\n03 | SPATIAL CROSS-VALIDATION")

cv = GroupKFold(n_splits=N_FOLDS)

oof = np.full(len(train), np.nan)
baseline_oof = np.full(len(train), np.nan)

fold_records = []
fold_predictions = []
importance_records = []

prediction_cells = df.loc[complete].copy()

for fold, (tr, te) in enumerate(
    tqdm(
        cv.split(X, y, groups),
        total=N_FOLDS,
        desc="Spatial folds"
    ),
    start=1
):

    model = make_model()

    model.fit(
        X.iloc[tr],
        y[tr],
        model__sample_weight=weights[tr]
    )

    pred = model.predict(X.iloc[te])

    oof[te] = pred

    baseline = np.average(
        y[tr], weights=weights[tr]
    )

    baseline_oof[te] = baseline

    metrics = evaluate(y[te], pred)

    metrics.update({
        "fold": fold,
        "training_cells": len(tr),
        "testing_cells": len(te),
        "baseline_rmse": float(
            np.sqrt(
                mean_squared_error(
                    y[te],
                    baseline_oof[te]
                )
            )
        )
    })

    fold_records.append(metrics)

    fold_predictions.append(
        model.predict(
            prediction_cells[predictors]
        )
    )

    importance = permutation_importance(
        model,
        X.iloc[te],
        y[te],
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=SEED,
        n_jobs=1
    )

    for name, value in zip(
        predictors,
        importance.importances_mean
    ):

        importance_records.append({
            "fold": fold,
            "predictor": name,
            "importance": float(value)
        })

    print(
        f"\nFold {fold} | "
        f"R2: {metrics['r2']:.4f} | "
        f"RMSE: {metrics['rmse']:.4f} | "
        f"MAE: {metrics['mae']:.4f}"
    )

assert np.isfinite(oof).all()

overall = evaluate(y, oof)
baseline_metrics = evaluate(y, baseline_oof)

train["oof_prediction"] = oof
train["oof_residual"] = y - oof
train["baseline_prediction"] = baseline_oof

train.to_parquet(
    DEST / "70_spatial_cv_predictions.parquet",
    index=False
)

pd.DataFrame(fold_records).to_csv(
    REPORTS / "70_spatial_cv_metrics.csv",
    index=False
)

importance_df = (
    pd.DataFrame(importance_records)
    .groupby("predictor")["importance"]
    .agg(["mean", "std"])
    .sort_values("mean", ascending=False)
    .reset_index()
)

importance_df.to_csv(
    REPORTS / "70_permutation_importance.csv",
    index=False
)

print("\nOverall spatial CV:")
for key, value in overall.items():
    print(f"{key}: {value:.4f}")

print(
    "Baseline RMSE:",
    round(baseline_metrics["rmse"], 4)
)

# =====================================================
# 5. FINAL RANDOM FOREST
# =====================================================

print("\n04 | FINAL RANDOM FOREST")

final_model = make_model()

final_model.fit(
    X,
    y,
    model__sample_weight=weights
)

joblib.dump(
    final_model,
    MODELS / "70_random_forest.joblib"
)

prediction_cells["modelled_detection_frequency_pct"] = (
    final_model.predict(
        prediction_cells[predictors]
    )
)

# Variability between spatial-fold models.
# This is not a calibrated prediction interval.

prediction_cells["spatial_model_variability"] = (
    np.std(
        np.asarray(fold_predictions),
        axis=0
    )
)

# =====================================================
# 6. SHAP EXPLAINABILITY
# =====================================================

print("\n05 | SHAP EXPLAINABILITY")

shap_status = "COMPLETE"

try:

    sample = X.sample(
        n=min(500, len(X)),
        random_state=SEED
    )

    preprocessing = final_model.named_steps[
        "preprocessing"
    ]

    transformed = preprocessing.transform(sample)

    names = preprocessing.get_feature_names_out()

    explainer = shap.TreeExplainer(
        final_model.named_steps["model"]
    )

    explanation = explainer(transformed)

    explanation.feature_names = list(names)

    shap_df = pd.DataFrame({
        "feature": names,
        "mean_absolute_shap": np.abs(
            explanation.values
        ).mean(axis=0)
    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    shap_df.to_csv(
        REPORTS / "70_shap_importance.csv",
        index=False
    )

    np.savez_compressed(
        DEST / "70_shap_values.npz",
        values=explanation.values,
        data=transformed,
        feature_names=np.asarray(
            names, dtype=str
        )
    )

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False
    )

    plt.gcf().set_size_inches(11, 8)
    plt.title("GeoAI Predictor Contributions")
    plt.tight_layout()

    plt.savefig(
        CHARTS / "70_shap_beeswarm.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close("all")

    shap.plots.bar(
        explanation,
        max_display=15,
        show=False
    )

    plt.gcf().set_size_inches(10, 7)
    plt.tight_layout()

    plt.savefig(
        CHARTS / "70_shap_importance.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close("all")

    print("[PASS] SHAP analysis completed")

except Exception as error:

    shap_status = f"FAILED: {error}"
    print(f"[WARNING] SHAP: {error}")

# =====================================================
# 7. RELATIVE SUSCEPTIBILITY CLASSIFICATION
# =====================================================

print("\n06 | SUSCEPTIBILITY CLASSIFICATION")

score = prediction_cells[
    "modelled_detection_frequency_pct"
]

# Empirical percentile classes relative to the city.
# Not absolute flood probabilities or hazard thresholds.

percentile = score.rank(
    method="average",
    pct=True
) * 100

prediction_cells["relative_susceptibility_percentile"] = (
    percentile
)

prediction_cells["susceptibility_class"] = (
    np.ceil(percentile / 20)
    .clip(1, 5)
    .astype(int)
)

labels = {
    1: "Very Low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very High"
}

prediction_cells["susceptibility_label"] = (
    prediction_cells["susceptibility_class"]
    .map(labels)
)

prediction_cells["historical_support_sufficient"] = (
    prediction_cells[SUPPORT].ge(MIN_SUPPORT)
)

prediction_cells["historical_support_sufficient"] = (
    prediction_cells["historical_support_sufficient"]
    .fillna(False)
)

# =====================================================
# 8. SPATIAL EXPORTS
# =====================================================

print("\n07 | SPATIAL EXPORTS")

with rasterio.open(
    SOURCE / "09_predictor_stack.tif"
) as src:

    profile = src.profile.copy()
    shape = (src.height, src.width)
    transform = src.transform
    crs = src.crs

profile.update(
    count=1,
    dtype="float32",
    nodata=-9999.0,
    compress="deflate"
)

rows = prediction_cells["row"].to_numpy(dtype=int)
cols = prediction_cells["column"].to_numpy(dtype=int)


def export_grid(column, filename):

    grid = np.full(
        shape, -9999.0, dtype=np.float32
    )

    grid[rows, cols] = prediction_cells[
        column
    ].to_numpy(dtype=np.float32)

    with rasterio.open(
        DEST / filename,
        "w",
        **profile
    ) as dst:

        dst.write(grid, 1)
        dst.set_band_description(1, column)

    return grid


score_grid = export_grid(
    "modelled_detection_frequency_pct",
    "70_modelled_detection_frequency.tif"
)

class_grid = export_grid(
    "susceptibility_class",
    "70_relative_susceptibility.tif"
)

variability_grid = export_grid(
    "spatial_model_variability",
    "70_spatial_model_variability.tif"
)

export_grid(
    "relative_susceptibility_percentile",
    "70_relative_susceptibility_percentile.tif"
)

export_grid(
    "historical_support_sufficient",
    "70_historical_support_flag.tif"
)

prediction_cells.to_parquet(
    DEST / "70_geoai_predictions.parquet",
    index=False
)

geo = gpd.GeoDataFrame(
    prediction_cells.copy(),
    geometry=gpd.points_from_xy(
        prediction_cells["easting"],
        prediction_cells["northing"]
    ),
    crs=CRS_PROJECTED
)

geo.to_file(
    DEST / "70_geoai_predictions.gpkg",
    driver="GPKG"
)

# =====================================================
# 9. WARD STATISTICS
# =====================================================

print("\n08 | WARD STATISTICS")

ward_stats = prediction_cells.groupby(
    "ward_number"
).agg(
    modelled_cells=(
        "cell_id", "count"
    ),
    mean_detection_score=(
        "modelled_detection_frequency_pct", "mean"
    ),
    mean_relative_percentile=(
        "relative_susceptibility_percentile", "mean"
    ),
    mean_model_variability=(
        "spatial_model_variability", "mean"
    ),
    sufficient_support_pct=(
        "historical_support_sufficient", "mean"
    )
).reset_index()

high = prediction_cells.loc[
    prediction_cells["susceptibility_class"].ge(4)
].groupby("ward_number").size()

ward_stats["high_relative_cells"] = (
    ward_stats["ward_number"]
    .map(high)
    .fillna(0)
    .astype(int)
)

ward_stats["high_relative_area_km2"] = (
    ward_stats["high_relative_cells"] * 0.01
)

ward_stats["high_relative_cell_pct"] = (
    100 * ward_stats["high_relative_cells"]
    / ward_stats["modelled_cells"]
)

ward_stats["sufficient_support_pct"] *= 100

ward_stats = ward_stats.sort_values(
    "mean_relative_percentile",
    ascending=False
)

ward_stats.to_csv(
    REPORTS / "70_ward_susceptibility.csv",
    index=False
)

wards = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_wards.gpkg"
)

wards = wards.merge(
    ward_stats,
    on="ward_number",
    how="left"
)

wards.to_file(
    DEST / "70_ward_susceptibility.gpkg",
    driver="GPKG"
)

# =====================================================
# 10. MAPS AND CHARTS
# =====================================================

print("\n09 | MAPS AND CHARTS")

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.plot import plotting_extent

extent = plotting_extent(
    class_grid, transform
)

colors = [
    "#1A9850",
    "#91CF60",
    "#FEE08B",
    "#FC8D59",
    "#D73027"
]

cmap = ListedColormap(colors)

fig, ax = plt.subplots(figsize=(12, 10))

ax.imshow(
    np.ma.masked_equal(class_grid, -9999),
    extent=extent,
    cmap=cmap,
    vmin=0.5,
    vmax=5.5,
    interpolation="nearest"
)

wards.boundary.plot(
    ax=ax,
    color="#555555",
    linewidth=0.35
)

ax.legend(
    handles=[
        Patch(
            facecolor=colors[i-1],
            label=labels[i]
        )
        for i in range(1, 6)
    ],
    title="Relative susceptibility",
    loc="lower left"
)

ax.set_title(
    "Guwahati | Experimental Radar-Detection Susceptibility",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.set_aspect("equal")

fig.text(
    0.5, 0.025,
    "Relative model classes, not validated flood probabilities",
    ha="center",
    fontsize=9
)

fig.savefig(
    MAPS / "70_relative_susceptibility.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

for grid, title, filename, palette in [
    (
        score_grid,
        "Modelled Historical Radar Detection Frequency (%)",
        "70_modelled_detection_frequency.png",
        "YlOrRd"
    ),
    (
        variability_grid,
        "Spatial Model Variability (Percentage Points)",
        "70_spatial_model_variability.png",
        "magma"
    )
]:

    fig, ax = plt.subplots(figsize=(11, 9))

    im = ax.imshow(
        np.ma.masked_equal(grid, -9999),
        extent=extent,
        cmap=palette
    )

    wards.boundary.plot(
        ax=ax,
        color="#555555",
        linewidth=0.35
    )

    fig.colorbar(
        im, ax=ax, shrink=0.7
    )

    ax.set_title(title)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_aspect("equal")

    fig.savefig(
        MAPS / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 7))

ax.scatter(
    y,
    oof,
    s=8,
    alpha=0.25,
    color="#2878B5"
)

limit = max(y.max(), oof.max())

ax.plot(
    [0, limit],
    [0, limit],
    "--",
    color="#444444"
)

ax.set_xlabel(
    "Observed radar detection frequency (%)"
)

ax.set_ylabel(
    "Spatial holdout prediction (%)"
)

ax.set_title(
    "Spatial Cross-Validation"
)

ax.text(
    0.04, 0.96,
    f"R² = {overall['r2']:.3f}\n"
    f"RMSE = {overall['rmse']:.3f}\n"
    f"MAE = {overall['mae']:.3f}",
    transform=ax.transAxes,
    va="top"
)

fig.savefig(
    CHARTS / "70_spatial_cv_scatter.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close(fig)

top = importance_df.head(15).sort_values("mean")

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top["predictor"],
    top["mean"],
    xerr=top["std"],
    color="#398042",
    alpha=0.85
)

ax.axvline(0, color="#555555", linewidth=0.8)

ax.set_xlabel(
    "Increase in holdout MAE after permutation"
)

ax.set_title(
    "Spatial Holdout Predictor Importance"
)

fig.tight_layout()

fig.savefig(
    CHARTS / "70_permutation_importance.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close(fig)

# =====================================================
# 11. FINAL VALIDATION
# =====================================================

print("\n10 | FINAL VALIDATION")

assert prediction_cells["cell_id"].is_unique

assert prediction_cells[
    "modelled_detection_frequency_pct"
].between(0, 100).all()

assert prediction_cells[
    "susceptibility_class"
].between(1, 5).all()

assert np.isfinite(
    prediction_cells["spatial_model_variability"]
).all()

beats_baseline = (
    overall["rmse"] < baseline_metrics["rmse"]
)

metadata = {
    "step": 70,
    "timestamp": datetime.now().astimezone().isoformat(),
    "algorithm": "Random Forest regression",
    "target": TARGET,
    "predictors": predictors,
    "excluded_predictors": excluded,
    "training_cells": len(train),
    "prediction_cells": len(prediction_cells),
    "spatial_block_size_m": BLOCK_SIZE,
    "spatial_blocks": len(np.unique(groups)),
    "spatial_cv_folds": N_FOLDS,
    "minimum_pixel_observation_support": MIN_SUPPORT,
    "observation_weighting": "square-root support",
    "spatial_cv_metrics": overall,
    "baseline_metrics": baseline_metrics,
    "beats_mean_baseline": bool(beats_baseline),
    "shap_status": shap_status,
    "classification": "Relative empirical quintiles",
    "independent_flood_validation": False,
    "confirmed_flood_probability": False,
    "historical_predictive_validation": False,
    "scientific_adoption_hold_preserved": True,
    "status": (
        "EXPERIMENTAL_MODEL_COMPLETE"
        if beats_baseline
        else "MODEL_SKILL_REVIEW_REQUIRED"
    )
}

(REPORTS / "70_geoai_metadata.json").write_text(
    json.dumps(metadata, indent=2, default=str)
)

print("=" * 65)
print("STEP 70 | GEOAI MODELLING")
print(f"Predictors       : {len(predictors)}")
print(f"Training cells   : {len(train):,}")
print(f"Prediction cells : {len(prediction_cells):,}")
print(f"Spatial blocks   : {len(np.unique(groups))}")
print(f"Spatial CV R2    : {overall['r2']:.4f}")
print(f"Spatial CV RMSE  : {overall['rmse']:.4f}")
print(f"Spatial CV MAE   : {overall['mae']:.4f}")
print(f"Spearman rho     : {overall['spearman_rho']:.4f}")
print(f"Baseline RMSE    : {baseline_metrics['rmse']:.4f}")
print(f"Beats baseline   : {beats_baseline}")
print(f"SHAP             : {shap_status}")
print(f"Status           : {metadata['status']}")
print(f"Outputs          : {DEST}")
print("=" * 65)

print("\nSusceptibility class distribution:")

print(
    prediction_cells[
        "susceptibility_label"
    ].value_counts().to_string()
)

print("\nTop 10 wards by mean relative score:")

print(
    ward_stats[
        [
            "ward_number",
            "mean_relative_percentile",
            "high_relative_area_km2"
        ]
    ].head(10).to_string(index=False)
)

PY

python -u scripts/70_geoai_modelling.py
