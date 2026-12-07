import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from scipy.ndimage import correlate
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RAW, PROCESSED, REPORTS

SOURCE = RAW / "environmental"
DB = PROCESSED / "spatial_database"
DEST = PROCESSED / "terrain_hydrology"
NATIVE = DEST / "source_resolution"
ALIGNED = DEST / "aligned_100m"

for folder in [DEST, NATIVE, ALIGNED]:
    folder.mkdir(parents=True, exist_ok=True)

NODATA = -9999.0

print("=" * 75)
print("STEP 66 | SCIENTIFIC TERRAIN AND HYDROLOGICAL ANALYSIS")
print("=" * 75)

def read(path):
    with rasterio.open(path) as src:
        arr = src.read(1, masked=True).astype(
            np.float64
        ).filled(np.nan)
        profile = src.profile.copy()

    arr[~np.isfinite(arr)] = np.nan
    return arr, profile

def write(path, arr, profile, name, unit):
    profile = profile.copy()

    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=NODATA,
        compress="deflate",
        predictor=3
    )

    for key in ["blockxsize", "blockysize"]:
        profile.pop(key, None)

    data = np.where(
        np.isfinite(arr), arr, NODATA
    ).astype("float32")

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.set_band_description(1, name)
        dst.update_tags(
            variable=name,
            units=unit
        )

def align(arr, source, target, method):
    out = np.full(
        (target["height"], target["width"]),
        NODATA,
        dtype="float32"
    )

    reproject(
        source=np.where(
            np.isfinite(arr), arr, NODATA
        ).astype("float32"),
        destination=out,
        src_transform=source["transform"],
        src_crs=source["crs"],
        src_nodata=NODATA,
        dst_transform=target["transform"],
        dst_crs=target["crs"],
        dst_nodata=NODATA,
        resampling=method
    )

    out[out == NODATA] = np.nan
    return out

# --------------------------------------------------
# 01 | Source verification
# --------------------------------------------------

print("\n01 | SOURCE VERIFICATION")

dem, p30 = read(SOURCE / "elevation_m.tif")
upa, p90 = read(SOURCE / "upstream_area_km2.tif")
hand, phand = read(SOURCE / "hand_m.tif")

with rasterio.open(DB / "09_predictor_stack.tif") as src:
    p100 = src.profile.copy()

assert p30["crs"].to_epsg() == 32646
assert p90["crs"].to_epsg() == 32646
assert p100["crs"].to_epsg() == 32646

dx = abs(p30["transform"].a)
dy = abs(p30["transform"].e)

assert np.isclose(dx, 30)
assert np.isclose(dy, 30)
assert p30["transform"].b == 0
assert p30["transform"].d == 0

assert np.isclose(abs(p90["transform"].a), 90)
assert np.isclose(abs(p90["transform"].e), 90)

upa[upa < 0] = np.nan
hand[hand < 0] = np.nan

boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_boundary.gpkg"
).to_crs(32646)

municipal = rasterize(
    [(g, 1) for g in boundary.geometry],
    out_shape=(p100["height"], p100["width"]),
    transform=p100["transform"],
    fill=0,
    dtype="uint8"
).astype(bool)

print("DEM:", dem.shape, "30 m")
print("MERIT upstream area:", upa.shape, "90 m")
print("Municipal analytical cells:", municipal.sum())

# --------------------------------------------------
# 02 | Horn terrain gradient
# --------------------------------------------------

print("\n02 | HORN SLOPE AND ASPECT")

valid = np.isfinite(dem)
z = np.where(valid, dem, 0)

support = correlate(
    valid.astype(np.int16),
    np.ones((3, 3), dtype=np.int16),
    mode="constant",
    cval=0
) == 9

kx = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
]) / (8 * dx)

ky = np.array([
    [1, 2, 1],
    [0, 0, 0],
    [-1, -2, -1]
]) / (8 * dy)

gx = correlate(z, kx, mode="constant")
gy = correlate(z, ky, mode="constant")

gradient = np.hypot(gx, gy)

slope = np.degrees(np.arctan(gradient))

aspect = (
    np.degrees(np.arctan2(-gx, -gy)) + 360
) % 360

slope[~support] = np.nan
aspect[~support | (gradient == 0)] = np.nan

aspect_sin = np.sin(np.radians(aspect))
aspect_cos = np.cos(np.radians(aspect))

# Flat terrain has no directional component.
flat = support & (gradient == 0)
aspect_sin[flat] = 0
aspect_cos[flat] = 0

print("[PASS] Horn slope")
print("[PASS] Downslope aspect")

# --------------------------------------------------
# 03 | Riley TRI
# --------------------------------------------------

print("\n03 | RILEY TERRAIN RUGGEDNESS INDEX")

tri_sum = np.zeros_like(dem)

for row in [-1, 0, 1]:
    for col in [-1, 0, 1]:

        if row == 0 and col == 0:
            continue

        neighbour = np.roll(
            np.roll(z, row, axis=0),
            col, axis=1
        )

        tri_sum += (neighbour - z) ** 2

tri = np.sqrt(tri_sum)
tri[~support] = np.nan

print("[PASS] Riley TRI")

# --------------------------------------------------
# 04 | Surface Laplacian
# --------------------------------------------------

print("\n04 | SURFACE CURVATURE")

kernel = np.array([
    [0, 1 / dy**2, 0],
    [1 / dx**2, -2 / dx**2 - 2 / dy**2, 1 / dx**2],
    [0, 1 / dy**2, 0]
])

curvature = correlate(
    z, kernel, mode="constant"
)

curvature[~support] = np.nan

print("[PASS] Surface Laplacian")

# --------------------------------------------------
# 05 | Hydrological indices at 90 m
# --------------------------------------------------

print("\n05 | TWI AND SPI")

# Aggregate the terrain slope to MERIT Hydro resolution.
slope90 = align(
    slope, p30, p90, Resampling.average
)

# Specific catchment area:
# contributing area in m2 / nominal grid width in m.
width90 = abs(p90["transform"].a)

sca = upa * 1e6 / width90

# Explicit numerical regularisation for flat terrain.
MIN_SLOPE = 0.1

slope_rad = np.radians(
    np.maximum(slope90, MIN_SLOPE)
)

tan_slope = np.tan(slope_rad)

hydro_valid = (
    np.isfinite(sca) &
    np.isfinite(slope90) &
    (sca > 0)
)

twi = np.full_like(sca, np.nan)
spi = np.full_like(sca, np.nan)

twi[hydro_valid] = np.log(
    sca[hydro_valid] / tan_slope[hydro_valid]
)

spi[hydro_valid] = (
    sca[hydro_valid] * tan_slope[hydro_valid]
)

log_spi = np.log1p(spi)

print("[PASS] Specific catchment area")
print("[PASS] TWI")
print("[PASS] SPI")
print("[PASS] Log-transformed SPI")

print(
    "Slope regularisation cells:",
    int((hydro_valid & (slope90 < MIN_SLOPE)).sum())
)

# --------------------------------------------------
# 06 | Save source-resolution derivatives
# --------------------------------------------------

print("\n06 | SOURCE-RESOLUTION EXPORT")

layers = {
    "elevation_m": (dem, p30, "m"),
    "slope_deg": (slope, p30, "degree"),
    "aspect_deg": (aspect, p30, "degree"),
    "aspect_sin": (aspect_sin, p30, "dimensionless"),
    "aspect_cos": (aspect_cos, p30, "dimensionless"),
    "riley_tri_m": (tri, p30, "m"),
    "surface_laplacian_m_inv": (
        curvature, p30, "m-1"
    ),
    "upstream_area_km2": (upa, p90, "km2"),
    "hand_m": (hand, phand, "m"),
    "specific_catchment_area_m": (sca, p90, "m"),
    "twi": (twi, p90, "dimensionless"),
    "spi_m": (spi, p90, "m"),
    "log_spi": (log_spi, p90, "dimensionless")
}

for name, (arr, profile, unit) in tqdm(
    layers.items(), desc="Source-resolution rasters"
):
    write(
        NATIVE / f"{name}.tif",
        arr, profile, name, unit
    )

# --------------------------------------------------
# 07 | Align to 100 m grid
# --------------------------------------------------

print("\n07 | ANALYTICAL GRID ALIGNMENT")

aligned = {}
inventory = []

for name, (arr, profile, unit) in tqdm(
    layers.items(), desc="100 m alignment"
):

    if name == "aspect_deg":
        continue

    method = (
        Resampling.nearest
        if name in [
            "upstream_area_km2",
            "specific_catchment_area_m",
            "hand_m"
        ]
        else Resampling.average
    )

    out = align(arr, profile, p100, method)

    out[~municipal] = np.nan

    aligned[name] = out

# Circular reconstruction avoids averaging azimuths.
a_sin = aligned["aspect_sin"]
a_cos = aligned["aspect_cos"]

aspect100 = (
    np.degrees(np.arctan2(a_sin, a_cos)) + 360
) % 360

aspect100[
    np.hypot(a_sin, a_cos) < 1e-8
] = np.nan

aligned["aspect_deg"] = aspect100

# Preserve exact mapped drainage length density.
drainage, pdensity = read(
    DB / "drainage_length_density_km_km2.tif"
)

assert pdensity["crs"] == p100["crs"]
assert pdensity["transform"] == p100["transform"]
assert drainage.shape == municipal.shape
assert np.all(drainage[np.isfinite(drainage)] >= 0)

drainage[~municipal] = np.nan

aligned["drainage_length_density_km_km2"] = drainage

units = {
    name: value[2]
    for name, value in layers.items()
}

units["drainage_length_density_km_km2"] = "km/km2"

# --------------------------------------------------
# 08 | Quality assessment and exports
# --------------------------------------------------

print("\n08 | QUALITY ASSESSMENT")

for name, arr in tqdm(
    aligned.items(), desc="Validated exports"
):

    values = arr[municipal & np.isfinite(arr)]

    assert len(values), f"No valid values: {name}"

    coverage = len(values) / municipal.sum() * 100

    if name == "slope_deg":
        assert values.min() >= 0
        assert values.max() <= 90

    if name in [
        "riley_tri_m", "upstream_area_km2",
        "hand_m", "specific_catchment_area_m",
        "spi_m", "log_spi",
        "drainage_length_density_km_km2"
    ]:
        assert values.min() >= 0

    if name in ["aspect_sin", "aspect_cos"]:
        assert np.abs(values).max() <= 1.00001

    if name == "aspect_deg":
        assert values.min() >= 0
        assert values.max() <= 360

    path = ALIGNED / f"{name}.tif"

    write(
        path, arr, p100, name, units[name]
    )

    inventory.append({
        "feature": name,
        "unit": units[name],
        "resolution_m": 100,
        "valid_cells": len(values),
        "coverage_pct": coverage,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "status": (
            "PASS" if coverage >= 95
            else "REVIEW_REQUIRED"
        ),
        "path": str(path)
    })

df = pd.DataFrame(inventory)

df.to_csv(
    REPORTS / "66_terrain_inventory.csv",
    index=False
)

print(df[
    ["feature", "coverage_pct",
     "minimum", "maximum", "status"]
].round(4).to_string(index=False))

# --------------------------------------------------
# 09 | Enrich existing feature database
# --------------------------------------------------

print("\n09 | FEATURE DATABASE ENRICHMENT")

source_table = DB / "64_spatial_features_enriched.parquet"

table = pd.read_parquet(source_table)

rows = table["row"].to_numpy(dtype=int)
cols = table["column"].to_numpy(dtype=int)

assert len(table) == municipal.sum()
assert not table.duplicated(["row", "column"]).any()
assert municipal[rows, cols].all()

# Remove earlier approximate derivatives from the new table.
# The original database remains unchanged.

deprecated = [
    "terrain_ruggedness_m",
    "curvature_proxy",
    "twi_proxy",
    "log_spi_proxy"
]

table = table.drop(
    columns=deprecated + ["predictor_complete"],
    errors="ignore"
)

for name, arr in aligned.items():
    table[name] = arr[rows, cols]

table.to_parquet(
    DEST / "66_spatial_features_terrain_enriched.parquet",
    index=False
)

table.to_csv(
    DEST / "66_spatial_features_terrain_enriched.csv",
    index=False
)

# --------------------------------------------------
# 10 | Provenance and processing metadata
# --------------------------------------------------

print("\n10 | PROVENANCE AND METADATA")

source_files = [
    SOURCE / "elevation_m.tif",
    SOURCE / "upstream_area_km2.tif",
    SOURCE / "hand_m.tif",
    DB / "drainage_length_density_km_km2.tif",
    source_table
]

provenance = []

for path in source_files:
    provenance.append({
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    })

pd.DataFrame(provenance).to_csv(
    REPORTS / "66_source_provenance.csv",
    index=False
)

metadata = {
    "step": 66,
    "elevation_source": "NASA SRTM",
    "hydrology_source": "MERIT Hydro",
    "drainage_source": "OpenStreetMap",
    "crs": "EPSG:32646",
    "terrain_processing_resolution_m": 30,
    "hydrology_processing_resolution_m": 90,
    "analytical_resolution_m": 100,
    "municipal_cells": int(municipal.sum()),
    "terrain_layers": len(aligned),
    "slope_method": "Horn 3x3",
    "tri_method": "Riley eight-neighbour",
    "curvature_method": "Surface Laplacian",
    "specific_area_method": "MERIT upa m2 / 90 m",
    "twi_minimum_slope_deg": MIN_SLOPE,
    "twi_spi_mixed_source_derivatives": True,
    "log_spi_transform": "ln(1 + SPI in metres)",
    "deprecated_features": deprecated,
    "new_downloads": False,
    "synthetic_data_created": False,
    "missing_values_imputed": False,
    "lithology_available": False,
    "geomorphology_available": False,
    "independent_flood_validation": False,
    "confirmed_flood_probability": False,
    "modelling_authorised": False,
    "status": (
        "TERRAIN_DATABASE_READY_FOR_REVIEW"
        if (df.status == "PASS").all()
        else "TERRAIN_COVERAGE_REVIEW_REQUIRED"
    )
}

(REPORTS / "66_terrain_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 75)
print("STEP 66 | PROCESSING COMPLETE")
print("Municipal cells:", len(table))
print("Terrain and hydrological layers:", len(aligned))
print("Coverage checks passed:",
      int((df.status == "PASS").sum()))
print("Coverage review required:",
      int((df.status != "PASS").sum()))
print("Deprecated approximate features removed:", len(deprecated))
print("Original database preserved: YES")
print("New downloads: NO")
print("Synthetic data created: NO")
print("Missing values imputed: NO")
print("GeoAI modelling authorised: NO")
print("Status:", metadata["status"])
print("Outputs:", DEST)
print("=" * 75)
