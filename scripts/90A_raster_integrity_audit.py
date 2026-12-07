import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.plot import plotting_extent
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.autolayout": False,
    "figure.constrained_layout.use": True,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "font.size": 12
})

import matplotlib.pyplot as plt
from tqdm import tqdm

OUT = OUTPUTS / "90A_integrity_audit"
OUT.mkdir(parents=True, exist_ok=True)

wards = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_wards.gpkg"
)

roots = [
    PROCESSED / "final_predictor_database",
    PROCESSED / "terrain_hydrology/aligned_100m",
    PROCESSED / "geoai/spatial_outputs",
    PROCESSED / "geoai/refined_outputs",
    PROCESSED / "exposure_database",
    HISTORICAL / "06_flood_recurrence"
]

files = sorted({
    p for root in roots
    for p in root.glob("*.tif")
})

assert files, "No analytical rasters found."

records = []

print("\nSTEP 90A | ANALYTICAL RASTER AUDIT")
print("Raster files:", len(files))

for path in tqdm(files, desc="Checking actual raster values"):

    try:

        with rasterio.open(path) as src:

            assert src.crs is not None, "Missing CRS"

            local_wards = wards.to_crs(src.crs)

            inside = geometry_mask(
                local_wards.geometry,
                out_shape=(src.height, src.width),
                transform=src.transform,
                invert=True
            )

            municipal_cells = int(inside.sum())

            assert municipal_cells > 0, (
                "Raster does not overlap municipal boundary"
            )

            for band in range(1, src.count + 1):

                raw = src.read(band, masked=True)
                data = raw.astype("float64").filled(np.nan)

                valid = (
                    inside
                    & np.isfinite(data)
                    & (data != -9999)
                )

                values = data[valid]

                label = (
                    src.descriptions[band-1]
                    or f"band_{band}"
                )

                record = {
                    "file": str(path),
                    "raster": path.name,
                    "band": band,
                    "description": label,
                    "crs": str(src.crs),
                    "resolution": str(src.res),
                    "municipal_cells": municipal_cells,
                    "valid_cells": len(values),
                    "coverage_pct": (
                        100 * len(values) / municipal_cells
                    ),
                    "zero_cells": int((values == 0).sum()),
                    "nonzero_cells": int((values != 0).sum()),
                    "minimum": (
                        float(values.min())
                        if len(values) else None
                    ),
                    "maximum": (
                        float(values.max())
                        if len(values) else None
                    ),
                    "mean": (
                        float(values.mean())
                        if len(values) else None
                    ),
                    "std": (
                        float(values.std())
                        if len(values) else None
                    ),
                    "status": (
                        "EMPTY" if not len(values)
                        else "CONSTANT" if values.min() == values.max()
                        else "VALID_VARIABLE"
                    )
                }

                records.append(record)

    except Exception as error:

        records.append({
            "file": str(path),
            "raster": path.name,
            "status": "ERROR",
            "error": str(error)
        })

audit = pd.DataFrame(records)

audit.to_csv(
    REPORTS / "90A_raster_integrity_audit.csv",
    index=False
)

columns = [
    "raster", "band", "description",
    "coverage_pct", "minimum",
    "maximum", "status"
]

print("\n", audit[columns].round(3).to_string(index=False))

# Independent rendering without the previous plotting engine.

tests = [
    (
        "67_final_predictor_stack.tif",
        "elevation_m",
        "terrain",
        "Elevation (m)"
    ),
    (
        "67_final_predictor_stack.tif",
        "drainage_length_density_km_km2",
        "Blues",
        "Drainage density (km/km²)"
    ),
    (
        "67_final_predictor_stack.tif",
        "mean_monsoon_rainfall_mm",
        "YlGnBu",
        "Mean monsoon rainfall (mm)"
    ),
    (
        "06_detection_recurrence.tif",
        "detected_year_frequency_pct",
        "YlOrRd",
        "Detected-year frequency (%)"
    ),
    (
        "73_conditional_detection_frequency.tif",
        None,
        "magma",
        "Conditional detection frequency (%)"
    ),
    (
        "73_refined_susceptibility.tif",
        None,
        "RdYlGn_r",
        "Relative susceptibility class"
    ),
    (
        "72_spatial_cv_residual.tif",
        None,
        "RdBu_r",
        "Spatial validation residuals"
    )
]

for filename, feature, cmap, title in tests:

    matches = [p for p in files if p.name == filename]

    if not matches:
        print("MISSING:", filename)
        continue

    with rasterio.open(matches[0]) as src:

        if feature is not None:

            if feature not in src.descriptions:
                print("MISSING BAND:", feature)
                continue

            band = src.descriptions.index(feature) + 1

        else:
            band = 1

        local_wards = wards.to_crs(src.crs)

        inside = geometry_mask(
            local_wards.geometry,
            out_shape=(src.height, src.width),
            transform=src.transform,
            invert=True
        )

        data = (
            src.read(band, masked=True)
            .astype("float64")
            .filled(np.nan)
        )

        data[
            ~inside
            | ~np.isfinite(data)
            | (data == -9999)
        ] = np.nan

        valid = np.isfinite(data)

        if not valid.any():
            print("EMPTY:", title)
            continue

        fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")

        # Raster explicitly above the background.
        image = ax.imshow(
            data,
            extent=plotting_extent(src),
            origin="upper",
            cmap=cmap,
            interpolation="nearest",
            zorder=2
        )

        # Boundary lines only. No polygon fill.
        local_wards.boundary.plot(
            ax=ax,
            color="#333333",
            linewidth=0.35,
            zorder=3
        )

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.75,
            label=title
        )

        ax.set_title(title, fontweight="bold")
        ax.set_aspect("equal")

        if src.crs.is_projected:
            ax.set_xlabel("Easting (m)")
            ax.set_ylabel("Northing (m)")
        else:
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")

        # Layout handled by constrained layout

        name = feature or Path(filename).stem

        fig.savefig(
            OUT / f"{name}.jpg",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            "RENDERED:", title,
            "| Valid cells:", int(valid.sum()),
            "| Range:",
            round(float(np.nanmin(data)), 4),
            "to",
            round(float(np.nanmax(data)), 4)
        )

print("\n" + "=" * 70)
print("STEP 90A | AUDIT COMPLETE")
print("Raster files:", len(files))
print("Bands audited:", len(audit))
print(audit.status.value_counts().to_string())
print("Diagnostic maps:", OUT)
print("Analytical datasets modified: NO")
print("New downloads: NO")
print("Model retraining: NO")
print("Synthetic data: NO")
print("=" * 70)
