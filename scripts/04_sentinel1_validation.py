
import sys
import json
from pathlib import Path
from collections import Counter
from datetime import datetime

import pandas as pd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 65)
print("FLOODWATCH GUWAHATI")
print("STEP 04 | SENTINEL-1 VALIDATION")
print("=" * 65)

checks = []


def check(name, condition, detail="", warning=False):
    status = "PASS" if condition else (
        "WARNING" if warning else "FAIL"
    )
    checks.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })
    print(f"[{status}] {name}: {detail}", flush=True)


# 1. LOAD EXISTING INVENTORIES

print("\n01 | LOAD SENTINEL-1 INVENTORIES")

scenes = pd.read_csv(
    PROCESSED / "04_01_sentinel1_inventory.csv"
)

acquisitions = pd.read_csv(
    PROCESSED / "04_01_orbit_date_inventory.csv"
)

manifest = pd.read_csv(
    PROCESSED / "04_02_flood_processing_manifest.csv"
)

references = json.loads(
    (PROCESSED / "04_02_reference_groups.json").read_text()
)

print(f"Satellite scenes       : {len(scenes)}")
print(f"Orbit-date acquisitions: {len(acquisitions)}")
print(f"Monsoon acquisitions   : {len(manifest)}")
print(f"Reference groups       : {len(references)}")

check("Scene count", len(scenes) == 577, len(scenes))
check("Acquisition count", len(acquisitions) == 557, len(acquisitions))
check("Monsoon count", len(manifest) == 279, len(manifest))

check(
    "Unique satellite scenes",
    scenes["image_id"].is_unique
)

check(
    "Unique monsoon acquisition IDs",
    manifest["acquisition_id"].is_unique
)

check(
    "Historical year coverage",
    set(manifest["year"]) == set(HISTORICAL_YEARS)
)

check(
    "Reference group count",
    len(references) == 30,
    len(references)
)


# 2. TEMPORAL AND ORBIT VALIDATION

print("\n02 | TEMPORAL AND ORBIT VALIDATION")

dates = pd.to_datetime(scenes["date_utc"])

check(
    "Valid reference months",
    dates[scenes["season"] == "reference"]
    .dt.month.isin([1, 2, 3, 4]).all()
)

check(
    "Valid monsoon months",
    dates[scenes["season"] == "monsoon"]
    .dt.month.isin(MONSOON_MONTHS).all()
)

check(
    "Scene year consistency",
    (dates.dt.year == scenes["year"]).all()
)

check(
    "Nominal radar resolution",
    (scenes["resolution_m"] == 10).all()
)

orbit_groups = set(
    zip(scenes["orbit_direction"], scenes["relative_orbit"])
)

check(
    "Expected orbit groups",
    orbit_groups == {
        ("ASCENDING", 41),
        ("DESCENDING", 77),
        ("DESCENDING", 150)
    },
    sorted(orbit_groups)
)

group_cols = [
    "year", "season", "date_utc", "platform",
    "orbit_direction", "relative_orbit", "absolute_orbit"
]

check(
    "Unique orbit-date groups",
    not acquisitions.duplicated(group_cols).any()
)


# 3. SCENE AND ACQUISITION CONSISTENCY

print("\n03 | SCENE-TO-ACQUISITION MATCHING")

scene_lookup = scenes.set_index("image_id")
scene_errors = []
assigned_ids = []

for row in tqdm(
    acquisitions.itertuples(index=False),
    total=len(acquisitions),
    desc="Checking acquisitions",
    unit="acquisition"
):

    ids = str(row.image_ids).split("|")
    assigned_ids.extend(ids)

    if len(ids) != row.scene_count:
        scene_errors.append(
            f"{row.date_utc}: scene count mismatch"
        )
        continue

    if not set(ids).issubset(scene_lookup.index):
        scene_errors.append(
            f"{row.date_utc}: unknown image ID"
        )
        continue

    matched = scene_lookup.loc[ids]

    for col in group_cols:
        if not matched[col].eq(getattr(row, col)).all():
            scene_errors.append(
                f"{row.date_utc}: {col} mismatch"
            )

check(
    "Scene-to-acquisition consistency",
    len(scene_errors) == 0,
    f"{len(scene_errors)} mismatches"
)

check(
    "All scenes assigned exactly once",
    Counter(assigned_ids) == Counter(scenes["image_id"])
)

monsoon = acquisitions[
    acquisitions["season"] == "monsoon"
]

check(
    "Complete monsoon manifest",
    set(map(tuple, monsoon[group_cols].to_numpy()))
    == set(map(tuple, manifest[group_cols].to_numpy()))
)


# 4. SAME-ORBIT REFERENCE SUPPORT

print("\n04 | REFERENCE SUPPORT")

reference_lookup = {
    item["reference_id"]: item
    for item in references
}

reference_errors = []

for ref in tqdm(
    references,
    desc="Checking reference groups",
    unit="group"
):

    ids = ref["acquisition_ids"]
    groups = ref["image_groups"]

    if (
        len(ids) != ref["selected_acquisitions"]
        or len(groups) != len(ids)
        or len(set(ids)) != len(ids)
        or len(ids) < 3
    ):
        reference_errors.append(
            f"{ref['reference_id']}: invalid group size"
        )

    for group in groups:

        image_ids = group.split("|")

        if not set(image_ids).issubset(scene_lookup.index):
            reference_errors.append(
                f"{ref['reference_id']}: missing image"
            )
            continue

        matched = scene_lookup.loc[image_ids]

        valid = (
            matched["season"].eq("reference").all()
            and matched["year"].eq(ref["year"]).all()
            and matched["orbit_direction"]
            .eq(ref["orbit_direction"]).all()
            and matched["relative_orbit"]
            .eq(ref["relative_orbit"]).all()
        )

        if not valid:
            reference_errors.append(
                f"{ref['reference_id']}: incompatible reference"
            )

for row in manifest.itertuples(index=False):

    ref = reference_lookup.get(row.reference_id)

    if ref is None:
        reference_errors.append(
            f"{row.acquisition_id}: missing reference group"
        )
        continue

    valid = (
        row.year == ref["year"]
        and row.orbit_direction == ref["orbit_direction"]
        and row.relative_orbit == ref["relative_orbit"]
        and row.reference_count == ref["selected_acquisitions"]
        and row.reference_count >= 3
    )

    if not valid:
        reference_errors.append(
            f"{row.acquisition_id}: reference mismatch"
        )

check(
    "Same-year and same-orbit reference matching",
    len(reference_errors) == 0,
    f"{len(reference_errors)} errors"
)


# 5. SPATIAL COVERAGE

print("\n05 | VALID OBSERVATION COVERAGE")

coverage_cols = [
    "valid_gmc_pct",
    "valid_extended_pct",
    "reference_gmc_at_least_three_pct",
    "reference_extended_at_least_three_pct",
    "joint_gmc_pct",
    "joint_extended_pct"
]

for col in coverage_cols:

    values = pd.to_numeric(
        manifest[col], errors="coerce"
    )

    check(
        col,
        np.isfinite(values).all()
        and values.between(0, 100).all(),
        f"{values.min():.2f}% to {values.max():.2f}%"
    )

check(
    "All acquisitions have usable joint coverage",
    (manifest["joint_gmc_pct"] > 0).all()
)

# Allow 1 percentage point for approximate
# Earth Engine coverage calculations.

check(
    "Municipal joint coverage consistency",
    (
        manifest["joint_gmc_pct"]
        <= manifest[
            [
                "valid_gmc_pct",
                "reference_gmc_at_least_three_pct"
            ]
        ].min(axis=1) + 1.0
    ).all()
)

check(
    "Extended joint coverage consistency",
    (
        manifest["joint_extended_pct"]
        <= manifest[
            [
                "valid_extended_pct",
                "reference_extended_at_least_three_pct"
            ]
        ].min(axis=1) + 1.0
    ).all()
)

check(
    "Processing readiness",
    manifest["processing_status"]
    .str.startswith("ready_").all()
)

limited = manifest[
    manifest["processing_status"] == "ready_limited"
]

print(f"Limited-coverage acquisitions: {len(limited)}")

if len(limited):
    print(
        "Limited usable coverage: "
        f"{limited['joint_gmc_pct'].min():.2f}%–"
        f"{limited['joint_gmc_pct'].max():.2f}%"
    )

print("\nProcessing status:")
print(manifest["processing_status"].value_counts().to_string())


# 6. ANNUAL INVENTORY

print("\n06 | ANNUAL ACQUISITION SUMMARY")

annual = acquisitions.groupby(
    ["year", "season"]
).size().unstack(fill_value=0)

annual["total"] = annual.sum(axis=1)

print(annual.to_string())

annual.to_csv(
    REPORTS / "04_validated_annual_inventory.csv"
)


# 7. FINAL REPORT

passed = sum(c["status"] == "PASS" for c in checks)
failed = sum(c["status"] == "FAIL" for c in checks)
warnings = sum(c["status"] == "WARNING" for c in checks)

report = {
    "step": "04",
    "timestamp": datetime.now().astimezone().isoformat(),
    "scenes": len(scenes),
    "acquisitions": len(acquisitions),
    "monsoon_acquisitions": len(manifest),
    "reference_groups": len(references),
    "limited_acquisitions": len(limited),
    "passed": passed,
    "failed": failed,
    "warnings": warnings,
    "status": "PASS" if failed == 0 else "HOLD",
    "scene_errors": scene_errors,
    "reference_errors": reference_errors,
    "checks": checks,
    "flood_classification_validated": False
}

path = REPORTS / "04_sentinel1_validation.json"

path.write_text(
    json.dumps(report, indent=2, default=str)
)

print("\n" + "=" * 65)
print(f"Passed   : {passed}")
print(f"Failed   : {failed}")
print(f"Warnings : {warnings}")
print(f"Status   : {report['status']}")
print(f"Report   : {path}")

for error in (scene_errors + reference_errors)[:10]:
    print(f"[ERROR] {error}")

print("=" * 65)

sys.exit(1 if failed else 0)
