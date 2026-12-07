
import sys
import json
from pathlib import Path
from datetime import datetime
from itertools import combinations

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt

from shapely import make_valid
from shapely.ops import unary_union
from shapely.geometry import Point
from shapely.validation import explain_validity
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *

print("=" * 70)
print("FLOODWATCH GUWAHATI")
print("STEP 02_01 | BOUNDARY REVALIDATION")
print("=" * 70)

checks = []


def record(name, status, detail):
    checks.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })
    print(f"[{status}] {name}: {detail}", flush=True)


def polygon_only(geometry):
    if geometry is None or geometry.is_empty:
        return None

    geometry = make_valid(geometry)

    if geometry.geom_type in ["Polygon", "MultiPolygon"]:
        return geometry

    if hasattr(geometry, "geoms"):
        parts = [
            polygon_only(part)
            for part in geometry.geoms
        ]

        parts = [
            part for part in parts
            if part is not None and not part.is_empty
        ]

        return unary_union(parts) if parts else None

    return None


def load_boundary(path):
    if not path.exists():
        raise FileNotFoundError(path)

    frame = gpd.read_file(path)

    if frame.crs is None:
        raise ValueError(f"Missing CRS: {path.name}")

    print(
        f"[LOADED] {path.name} | "
        f"{len(frame)} features | {frame.crs}"
    )

    return frame.to_crs(CRS_PROJECTED)


print("\n01 | LOAD EXISTING BOUNDARIES")

raw = load_boundary(
    RAW / "guwahati_wards_2022.geojson"
)

wards = load_boundary(
    PROCESSED / "guwahati_wards.geojson"
)

municipal = load_boundary(
    PROCESSED / "guwahati_boundary.geojson"
)

extended = load_boundary(
    PROCESSED / "guwahati_extended_aoi.geojson"
)

print("\n02 | WARD ATTRIBUTES")

print(wards.drop(columns="geometry").head().to_string())
print(f"\nAvailable attributes: {wards.columns.tolist()}")

record(
    "Original ward count",
    "PASS" if len(raw) == 60 else "FAIL",
    len(raw)
)

record(
    "Processed ward count",
    "PASS" if len(wards) == 60 else "FAIL",
    len(wards)
)

print("\n03 | GEOMETRY VALIDITY")

diagnostics = []

datasets = {
    "raw_wards": raw,
    "processed_wards": wards,
    "municipal": municipal,
    "extended": extended
}

repaired = {}

for name, frame in datasets.items():

    invalid = int((~frame.geometry.is_valid).sum())

    record(
        f"{name} original geometry validity",
        "PASS" if invalid == 0 else "WARNING",
        f"{invalid} invalid geometries"
    )

    fixed = frame.copy()
    geometries = []

    for idx, geom in tqdm(
        frame.geometry.items(),
        total=len(frame),
        desc=f"Checking {name}",
        unit="feature"
    ):
        clean = polygon_only(geom)

        original_area = (
            geom.area if geom is not None else 0
        )

        repaired_area = (
            clean.area if clean is not None else 0
        )

        diagnostics.append({
            "dataset": name,
            "feature_index": str(idx),
            "original_type": (
                geom.geom_type if geom is not None else None
            ),
            "original_valid": (
                geom.is_valid if geom is not None else False
            ),
            "validity_reason": (
                explain_validity(geom)
                if geom is not None else "Missing"
            ),
            "original_area_m2": original_area,
            "repaired_area_m2": repaired_area,
            "area_change_m2": repaired_area - original_area
        })

        geometries.append(clean)

    fixed.geometry = geometries

    usable = (
        fixed.geometry.notna()
        & ~fixed.geometry.is_empty
        & fixed.geometry.is_valid
    )

    record(
        f"{name} repaired geometry validity",
        "PASS" if usable.all() else "FAIL",
        f"{usable.sum()}/{len(fixed)} usable features"
    )

    if not usable.all():
        raise RuntimeError(
            f"Unusable geometries remain in {name}"
        )

    repaired[name] = fixed


raw_clean = repaired["raw_wards"]
wards_clean = repaired["processed_wards"]

raw_union = raw_clean.geometry.union_all()
ward_union = wards_clean.geometry.union_all()

municipal_union = (
    repaired["municipal"].geometry.union_all()
)

extended_union = (
    repaired["extended"].geometry.union_all()
)

print("\n04 | AREA CONSISTENCY")

reference_area = 176.06

raw_area = raw_union.area / 1e6
ward_area = ward_union.area / 1e6
municipal_area = municipal_union.area / 1e6
extended_area = extended_union.area / 1e6

area_difference = (
    abs(ward_area - reference_area)
    / reference_area * 100
)

record(
    "Original ward union area",
    "INFO",
    f"{raw_area:.6f} km2"
)

record(
    "Processed ward union area",
    "INFO",
    f"{ward_area:.6f} km2"
)

record(
    "Municipal boundary area",
    "INFO",
    f"{municipal_area:.6f} km2"
)

record(
    "Published area consistency",
    "PASS" if area_difference <= 1 else "WARNING",
    f"{area_difference:.6f}% difference"
)

source_difference = (
    raw_union.symmetric_difference(ward_union).area
    / 1e6
)

boundary_difference = (
    ward_union.symmetric_difference(municipal_union).area
    / 1e6
)

record(
    "Original versus processed spatial difference",
    "PASS" if source_difference <= 0.01 else "WARNING",
    f"{source_difference:.8f} km2"
)

record(
    "Ward union versus municipal boundary",
    "PASS" if boundary_difference <= 0.01 else "WARNING",
    f"{boundary_difference:.8f} km2"
)

print("\n05 | INDIVIDUAL WARD OVERLAP")

ward_areas = wards_clean.geometry.area

total_overlap = (
    ward_areas.sum() - ward_union.area
) / 1e6

pairs = list(combinations(range(len(wards_clean)), 2))

overlap_records = []

for i, j in tqdm(
    pairs,
    desc="Checking ward pairs",
    unit="pair"
):
    first = wards_clean.geometry.iloc[i]
    second = wards_clean.geometry.iloc[j]

    if not first.intersects(second):
        continue

    intersection_area = first.intersection(second).area

    if intersection_area > 0:
        overlap_records.append({
            "ward_index_1": i,
            "ward_index_2": j,
            "overlap_m2": intersection_area,
            "overlap_km2": intersection_area / 1e6
        })

record(
    "Total ward overlap",
    "PASS" if total_overlap <= 0.01 else "WARNING",
    f"{total_overlap:.8f} km2"
)

significant_overlaps = sum(
    row["overlap_m2"] > 100
    for row in overlap_records
)

record(
    "Ward pairs overlapping above 100 m2",
    "PASS" if significant_overlaps == 0 else "WARNING",
    significant_overlaps
)

print("\n06 | WARD IDENTIFIER CHECK")

possible_ids = [
    col for col in wards_clean.columns
    if "ward" in col.lower()
    or col.lower() in ["id", "name", "number"]
]

for col in possible_ids:

    unique = wards_clean[col].nunique(dropna=True)
    missing = int(wards_clean[col].isna().sum())

    print(
        f"{col}: {unique} unique values | "
        f"{missing} missing values"
    )

record(
    "Candidate ward identifier fields",
    "INFO",
    possible_ids
)

print("\n07 | EXTENDED ANALYSIS BUFFER")

expected_buffer = ward_union.buffer(AOI_BUFFER_M)

buffer_difference = (
    expected_buffer.symmetric_difference(
        extended_union
    ).area / 1e6
)

missing_municipal_area = (
    ward_union.difference(extended_union).area / 1e6
)

record(
    "Extended AOI area",
    "INFO",
    f"{extended_area:.6f} km2"
)

record(
    "Municipal area outside extended AOI",
    "PASS" if missing_municipal_area <= 0.0001 else "FAIL",
    f"{missing_municipal_area:.8f} km2"
)

record(
    "Existing versus reconstructed buffer",
    "PASS" if buffer_difference <= 0.01 else "WARNING",
    f"{buffer_difference:.8f} km2"
)

print("\n08 | GEOGRAPHICAL LOCATION")

centroid = gpd.GeoSeries(
    [ward_union.centroid],
    crs=CRS_PROJECTED
).to_crs(CRS_GEOGRAPHIC).iloc[0]

city_point = gpd.GeoSeries(
    [Point(LONGITUDE, LATITUDE)],
    crs=CRS_GEOGRAPHIC
).to_crs(CRS_PROJECTED).iloc[0]

record(
    "Municipal centroid",
    "INFO",
    f"{centroid.y:.6f}, {centroid.x:.6f}"
)

record(
    "Configured city point inside municipality",
    "PASS" if ward_union.covers(city_point) else "WARNING",
    ward_union.covers(city_point)
)

bounds = wards_clean.to_crs(
    CRS_GEOGRAPHIC
).total_bounds.tolist()

record("Geographic bounds", "INFO", bounds)

print("\n09 | SAVE AUDIT OUTPUTS")

REPORTS.mkdir(parents=True, exist_ok=True)
MAPS.mkdir(parents=True, exist_ok=True)

pd.DataFrame(diagnostics).to_csv(
    REPORTS / "02_01_geometry_diagnostics.csv",
    index=False
)

pd.DataFrame(
    overlap_records,
    columns=[
        "ward_index_1",
        "ward_index_2",
        "overlap_m2",
        "overlap_km2"
    ]
).to_csv(
    REPORTS / "02_01_ward_overlaps.csv",
    index=False
)

ward_table = wards_clean.drop(
    columns="geometry"
).copy()

ward_table["audit_area_km2"] = (
    wards_clean.geometry.area / 1e6
)

ward_table.to_csv(
    REPORTS / "02_01_ward_area_inventory.csv",
    index=False
)

audit_dir = PROCESSED / "boundary_audit"
audit_dir.mkdir(exist_ok=True)

wards_clean.to_crs(CRS_GEOGRAPHIC).to_file(
    audit_dir / "guwahati_wards_audit.geojson",
    driver="GeoJSON"
)

gpd.GeoDataFrame(
    {"name": ["Guwahati Municipal Corporation"]},
    geometry=[ward_union],
    crs=CRS_PROJECTED
).to_crs(CRS_GEOGRAPHIC).to_file(
    audit_dir / "guwahati_boundary_audit.geojson",
    driver="GeoJSON"
)

gpd.GeoDataFrame(
    {"name": ["Extended Analysis AOI"]},
    geometry=[expected_buffer],
    crs=CRS_PROJECTED
).to_crs(CRS_GEOGRAPHIC).to_file(
    audit_dir / "guwahati_extended_aoi_audit.geojson",
    driver="GeoJSON"
)

print("\n10 | BOUNDARY AUDIT MAP")

fig, ax = plt.subplots(figsize=(11, 10))

repaired["extended"].plot(
    ax=ax,
    color="#E6F1E7",
    edgecolor="#6AA773",
    linewidth=1.3,
    alpha=0.65
)

wards_clean.plot(
    ax=ax,
    color="#A8CEAD",
    edgecolor="#398042",
    linewidth=0.45
)

gpd.GeoSeries(
    [municipal_union],
    crs=CRS_PROJECTED
).boundary.plot(
    ax=ax,
    color="#164B25",
    linewidth=1.6
)

ax.scatter(
    city_point.x,
    city_point.y,
    color="#404040",
    s=25,
    zorder=5
)

ax.set_title(
    "Guwahati Municipal Boundary and Extended Analysis Area",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.ticklabel_format(style="plain")
ax.set_aspect("equal")

ax.text(
    0.02,
    0.02,
    f"Wards: {len(wards_clean)}\n"
    f"Municipal area: {ward_area:.2f} km²\n"
    f"Extended AOI: {extended_area:.2f} km²\n"
    "Source boundary: 2022 (provisional)",
    transform=ax.transAxes,
    fontsize=10,
    bbox={
        "facecolor": "white",
        "edgecolor": "#B8B8B8",
        "alpha": 0.95
    }
)

plt.tight_layout()

map_path = MAPS / "02_01_boundary_audit.png"

fig.savefig(
    map_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\n11 | FINAL AUDIT SUMMARY")

passed = sum(c["status"] == "PASS" for c in checks)
failed = sum(c["status"] == "FAIL" for c in checks)
warnings = sum(c["status"] == "WARNING" for c in checks)

report = {
    "project": PROJECT_NAME,
    "step": "02_01",
    "timestamp": datetime.now().astimezone().isoformat(),
    "ward_count": len(wards_clean),
    "source_boundary_year": 2022,
    "source": "BharatAtlas / OpenCity",
    "municipal_area_km2": ward_area,
    "extended_area_km2": extended_area,
    "ward_overlap_km2": total_overlap,
    "significant_overlap_pairs": significant_overlaps,
    "source_difference_km2": source_difference,
    "boundary_difference_km2": boundary_difference,
    "buffer_difference_km2": buffer_difference,
    "centroid_latitude": centroid.y,
    "centroid_longitude": centroid.x,
    "passed": passed,
    "failed": failed,
    "warnings": warnings,
    "checks": checks,
    "official_boundary_verified": False,
    "original_files_preserved": True,
    "status": (
        "FAIL" if failed else
        "PASS_WITH_WARNINGS" if warnings else "PASS"
    )
}

report_path = REPORTS / "02_01_boundary_revalidation.json"

report_path.write_text(
    json.dumps(report, indent=4, default=str),
    encoding="utf-8"
)

print("=" * 70)
print(f"Wards          : {len(wards_clean)}")
print(f"Municipal area : {ward_area:.6f} km2")
print(f"Extended AOI   : {extended_area:.6f} km2")
print(f"Ward overlap   : {total_overlap:.8f} km2")
print(f"Passed checks  : {passed}")
print(f"Failed checks  : {failed}")
print(f"Warnings       : {warnings}")
print(f"Status         : {report['status']}")
print(f"Report         : {report_path}")
print(f"Map            : {map_path}")
print("Original boundary files preserved.")
print("Official administrative verification remains pending.")
print("=" * 70)

sys.exit(1 if failed else 0)
