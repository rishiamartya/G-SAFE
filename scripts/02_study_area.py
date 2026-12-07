import sys
import json
from pathlib import Path
import requests
import geopandas as gpd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 60)
print("FLOODWATCH GUWAHATI")
print("STEP 02 | STUDY AREA EXTRACTION")
print("=" * 60)

url = (
    "https://bharatlas.com/api/dl/admin/"
    "wards-guwahati/wards_guwahati.geojson"
)

source = RAW / "guwahati_wards_2022.geojson"

# Download
if not source.exists():
    print("[DOWNLOAD] Retrieving 60 GMC wards...")

    r = requests.get(url, timeout=120)
    r.raise_for_status()

    data = r.json()

    if data.get("type") != "FeatureCollection":
        raise RuntimeError("Invalid GeoJSON response.")

    source.write_text(json.dumps(data))

    print(f"[SAVED] {source.name}")
else:
    print("[CACHE] Using previously downloaded dataset.")

# Read and validate
wards = gpd.read_file(source)

if wards.crs is None:
    raise RuntimeError("Missing coordinate reference system.")

wards = wards.to_crs(CRS_PROJECTED)
wards.geometry = wards.geometry.make_valid()

wards = wards[
    wards.geometry.notna()
    & ~wards.geometry.is_empty
    & wards.geometry.geom_type.isin(
        ["Polygon", "MultiPolygon"]
    )
].copy()

wards["area_km2"] = wards.geometry.area / 1e6

geometry = wards.geometry.union_all()
area = geometry.area / 1e6
reference = 176.06
difference = abs(area - reference) / reference * 100

print("\n[VALIDATION]")
print(f"Ward features: {len(wards)}")
print(f"Municipal area: {area:.2f} km2")
print(f"Reference area: {reference:.2f} km2")
print(f"Area discrepancy: {difference:.2f}%")
print(f"Bounds: {wards.to_crs(4326).total_bounds}")
print(f"Attributes: {wards.columns.tolist()}")

if len(wards) != 60:
    raise RuntimeError("Expected 60 ward polygons.")

if difference > 15:
    raise RuntimeError("Area discrepancy exceeds 15%.")

overlap = wards.geometry.area.sum() / 1e6 - area

print(f"Polygon overlap: {overlap:.4f} km2")

# Municipal boundary
aoi = gpd.GeoDataFrame(
    {
        "name": ["Guwahati Municipal Corporation"],
        "source": ["BharatAtlas / OpenCity"],
        "boundary_year": [2022],
        "area_km2": [area]
    },
    geometry=[geometry],
    crs=CRS_PROJECTED
)

# Extended processing boundary
extended = aoi.copy()
extended.geometry = extended.geometry.buffer(5000)
extended["name"] = "Guwahati Extended AOI"
extended["area_km2"] = extended.geometry.area / 1e6

# Export datasets
outputs = {
    "guwahati_wards.geojson": wards,
    "guwahati_boundary.geojson": aoi,
    "guwahati_extended_aoi.geojson": extended
}

for filename, gdf in outputs.items():
    path = PROCESSED / filename

    gdf.to_crs(4326).to_file(
        path,
        driver="GeoJSON"
    )

    print(f"[SAVED] {path.name}")

# Export source metadata
metadata = {
    "source": "BharatAtlas / OpenCity",
    "url": url,
    "license": "CC0-1.0",
    "boundary_year": 2022,
    "ward_features": len(wards),
    "area_km2": area,
    "reference_area_km2": reference,
    "area_discrepancy_percent": difference,
    "buffer_m": 5000,
    "administrative_verification": "pending"
}

(REPORTS / "02_boundary_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

# Boundary verification map
fig, ax = plt.subplots(figsize=(12, 10))

extended.boundary.plot(
    ax=ax, color="gray",
    linestyle="--", linewidth=1
)

wards.plot(
    ax=ax, color="#C2E2DB",
    edgecolor="#285F52", linewidth=0.6
)

aoi.boundary.plot(
    ax=ax, color="#123C35", linewidth=1.5
)

ax.set_title(
    "Guwahati Municipal Corporation\n"
    f"2022 Ward Boundaries | {area:.2f} km²"
)

ax.set_axis_off()

plt.tight_layout()
plt.savefig(
    MAPS / "02_study_area.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("[SAVED] 02_study_area.png")
print("[SAVED] 02_boundary_metadata.json")

print("\n" + "=" * 60)
print("STEP 02 | PRELIMINARY VALIDATION COMPLETE")
print(f"Wards: {len(wards)}")
print(f"Municipal area: {area:.2f} km2")
print(f"Extended area: {extended.geometry.area.iloc[0]/1e6:.2f} km2")
print("Final administrative boundary verification pending.")
print("=" * 60)
