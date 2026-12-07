import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROCESSED, REPORTS

DB = PROCESSED / "final_predictor_database"

TARGET = "historical_detection_frequency_pct"
SUPPORT = "historical_valid_pixel_observations"

print("=" * 75)
print("STEP 68-69 | FINAL SCIENTIFIC QUALITY AND ADOPTION REVIEW")
print("=" * 75)

table = pd.read_parquet(
    DB / "67_final_spatial_features.parquet"
)

inventory = pd.read_csv(
    REPORTS / "67_predictor_inventory.csv"
)

features = inventory.feature.tolist()

assert len(features) == 19
assert len(table) == 17614
assert not table.cell_id.duplicated().any()
assert inventory.raster_table_consistent.all()

# --------------------------------------------------
# 01 | Final predictor selection
# --------------------------------------------------

print("\n01 | FINAL PREDICTOR SELECTION")

excluded = {
    "riley_tri_m":
        "Near-perfect correlation with slope; rho=0.9901"
}

selected = [
    f for f in features
    if f not in excluded
]

inventory["role"] = inventory.feature.map(
    lambda f: (
        "excluded_redundant"
        if f in excluded
        else "experimental_predictor"
    )
)

inventory["selection_reason"] = inventory.feature.map(
    lambda f: excluded.get(f, "Retained")
)

inventory.to_csv(
    REPORTS / "68_final_feature_inventory.csv",
    index=False
)

print("Available predictors:", len(features))
print("Selected predictors:", len(selected))
print("Excluded redundant predictors:", len(excluded))

# --------------------------------------------------
# 02 | Target integrity
# --------------------------------------------------

print("\n02 | HISTORICAL TARGET INTEGRITY")

target = table[TARGET].to_numpy(dtype=float)
support = table[SUPPORT].to_numpy(dtype=float)

complete = np.isfinite(
    table[selected].to_numpy(dtype=float)
).all(axis=1)

valid_target = np.isfinite(target)

assert np.all(target[valid_target] >= 0)
assert np.all(target[valid_target] <= 100)
assert np.all(np.isfinite(support))
assert np.all(support >= 0)
assert np.all(support[valid_target] > 0)
assert TARGET not in selected
assert SUPPORT not in selected

eligible = (
    complete &
    valid_target &
    (support >= 1000)
)

y = target[eligible]

assert len(y) > 0
assert np.unique(y).size > 1

summary = {
    "municipal_cells": len(table),
    "complete_predictor_cells": int(complete.sum()),
    "target_available_cells": int(valid_target.sum()),
    "training_eligible_cells": int(eligible.sum()),
    "zero_detection_cells": int((y == 0).sum()),
    "positive_detection_cells": int((y > 0).sum()),
    "minimum": float(y.min()),
    "maximum": float(y.max()),
    "mean": float(y.mean()),
    "median": float(np.median(y)),
    "standard_deviation": float(y.std()),
    "p25": float(np.percentile(y, 25)),
    "p75": float(np.percentile(y, 75)),
    "p90": float(np.percentile(y, 90)),
    "p95": float(np.percentile(y, 95)),
    "p99": float(np.percentile(y, 99))
}

for key, value in summary.items():
    print(f"{key}: {value}")

(REPORTS / "68_target_distribution.json").write_text(
    json.dumps(summary, indent=2)
)

# --------------------------------------------------
# 03 | Observation support sensitivity
# --------------------------------------------------

print("\n03 | OBSERVATION SUPPORT SENSITIVITY")

sensitivity = []

for threshold in [100, 500, 1000, 2000, 5000, 10000]:

    mask = (
        complete &
        valid_target &
        (support >= threshold)
    )

    values = target[mask]

    sensitivity.append({
        "minimum_pixel_observations": threshold,
        "eligible_cells": int(mask.sum()),
        "municipal_coverage_pct": float(mask.mean()*100),
        "positive_detection_cells": int((values > 0).sum()),
        "zero_detection_cells": int((values == 0).sum()),
        "mean_detection_pct": (
            float(values.mean()) if len(values) else None
        )
    })

sensitivity = pd.DataFrame(sensitivity)

sensitivity.to_csv(
    REPORTS / "68_observation_support_sensitivity.csv",
    index=False
)

print(sensitivity.round(4).to_string(index=False))

# --------------------------------------------------
# 04 | Spatial block assessment
# --------------------------------------------------

print("\n04 | SPATIAL BLOCK ASSESSMENT")

block_results = []

for size in [1000, 2000, 3000, 5000]:

    bx = np.floor(
        table.easting.to_numpy() / size
    ).astype(int)

    by = np.floor(
        table.northing.to_numpy() / size
    ).astype(int)

    block_id = pd.Series(
        bx.astype(str)
    ) + "_" + pd.Series(by.astype(str))

    blocks = pd.DataFrame({
        "block_id": block_id,
        "eligible": eligible,
        "positive": eligible & (target > 0)
    })

    grouped = blocks.groupby("block_id").agg(
        cells=("eligible", "size"),
        training_cells=("eligible", "sum"),
        positive_cells=("positive", "sum")
    ).reset_index()

    grouped.to_csv(
        REPORTS / f"68_spatial_blocks_{size}m.csv",
        index=False
    )

    usable = grouped[grouped.training_cells > 0]

    block_results.append({
        "block_size_m": size,
        "total_blocks": len(grouped),
        "training_blocks": len(usable),
        "positive_blocks": int(
            (usable.positive_cells > 0).sum()
        ),
        "minimum_training_cells": int(
            usable.training_cells.min()
        ),
        "maximum_training_cells": int(
            usable.training_cells.max()
        ),
        "median_training_cells": float(
            usable.training_cells.median()
        )
    })

block_results = pd.DataFrame(block_results)

block_results.to_csv(
    REPORTS / "68_spatial_block_summary.csv",
    index=False
)

print(block_results.to_string(index=False))

# --------------------------------------------------
# 05 | Source and adoption gate verification
# --------------------------------------------------

print("\n05 | SCIENTIFIC ADOPTION GATES")

required_metadata = [
    "05_adoption_gate.json",
    "06_flood_evidence_metadata.json",
    "64_final_data_metadata.json",
    "66_terrain_metadata.json",
    "67_predictor_metadata.json"
]

source_records = {}

for name in required_metadata:

    path = REPORTS / name

    assert path.exists(), f"Missing metadata: {name}"

    source_records[name] = json.loads(
        path.read_text()
    )

    print("[PASS]", name)

gate = source_records["05_adoption_gate.json"]
evidence = source_records["06_flood_evidence_metadata.json"]

assert gate.get("downstream_approved") is False

assert evidence.get(
    "supervised_training_labels_approved"
) is False

assert evidence.get(
    "independent_validation_completed"
) is False

print("[PASS] Original scientific adoption hold preserved")
print("[PASS] Historical evidence remains experimental")

# --------------------------------------------------
# 06 | Final experimental feature table
# --------------------------------------------------

print("\n06 | EXPERIMENTAL FEATURE TABLE")

identifiers = [
    "cell_id", "row", "column",
    "easting", "northing",
    "longitude", "latitude", "ward_number"
]

final = table[
    identifiers + selected + [TARGET, SUPPORT]
].copy()

final["predictor_complete"] = complete
final["experimental_training_eligible"] = eligible

final["spatial_block_2000m"] = (
    np.floor(final.easting / 2000).astype(int).astype(str)
    + "_" +
    np.floor(final.northing / 2000).astype(int).astype(str)
)

final.to_parquet(
    DB / "69_experimental_model_features.parquet",
    index=False
)

# --------------------------------------------------
# 07 | Final scientific limitations
# --------------------------------------------------

limitations = [
    "No independently validated pixel-level flood inventory",
    "Historical target represents candidate SAR detection frequency",
    "Zero detection does not establish flood absence",
    "Urban SAR detection limitations remain unresolved",
    "Current environmental predictors are not historical snapshots",
    "Historical temporal predictive skill is not established",
    "Lithology and geomorphology unavailable",
    "Soil texture is a modelled product",
    "OSM drainage completeness is unverified",
    "TWI and SPI combine SRTM and MERIT Hydro",
    "Rainfall products are not local station observations",
    "Pixel-observation support is not independent event count",
    "No verified official river gauge observations"
]

metadata = {
    "step": "68-69",
    "municipal_cells": len(final),
    "selected_predictors": selected,
    "predictor_count": len(selected),
    "excluded_predictors": excluded,
    "categorical_predictors": [
        "lulc_2026", "soil_texture"
    ],
    "target": TARGET,
    "target_summary": summary,
    "provisional_minimum_support": 1000,
    "provisional_spatial_block_size_m": 2000,
    "independent_flood_validation": False,
    "confirmed_flood_probability": False,
    "validated_flood_forecasting": False,
    "scientific_adoption_hold_preserved": True,
    "supervised_flood_labels_approved": False,
    "operational_flood_model_approved": False,
    "experimental_model_review_required": True,
    "synthetic_data_created": False,
    "missing_values_imputed": False,
    "limitations": limitations,
    "status": "EXPERIMENTAL_DATABASE_REVIEW_COMPLETE"
}

(REPORTS / "69_scientific_adoption_review.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 75)
print("STEP 68-69 | SCIENTIFIC REVIEW COMPLETE")
print("Municipal cells:", len(final))
print("Final proposed predictors:", len(selected))
print("Complete predictor cells:", int(complete.sum()))
print("Experimental training cells:", int(eligible.sum()))
print("Positive detection cells:", int((y > 0).sum()))
print("Zero detection cells:", int((y == 0).sum()))
print("Documented scientific limitations:", len(limitations))
print("Synthetic data created: NO")
print("Missing values imputed: NO")
print("Confirmed flood labels approved: NO")
print("Original scientific hold preserved: YES")
print("Status:", metadata["status"])
print("=" * 75)
