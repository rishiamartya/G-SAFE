
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt

from rasterio.features import rasterize
from matplotlib.colors import ListedColormap
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import *

print("=" * 65)
print("FLOODWATCH GUWAHATI")
print("STEP 05–06 | HISTORICAL FLOOD EVIDENCE")
print("=" * 65)

SOURCE = HISTORICAL / "05_01_pilot-v1"
DEST = HISTORICAL / "06_flood_recurrence"
DEST.mkdir(parents=True, exist_ok=True)

NODATA = -9999.0

manifest = pd.read_csv(
    PROCESSED / "04_02_flood_processing_manifest.csv"
)

assert len(manifest) == 279
assert manifest["acquisition_id"].is_unique

wards = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_wards.gpkg"
)

boundary = gpd.read_file(
    PROCESSED / "working_boundaries/guwahati_boundary.gpkg"
)

expected_bands = (
    "radar_observed",
    "mappable",
    "flood_loose",
    "flood_nominal",
    "flood_strict"
)

# =====================================================
# 1. IDENTIFY FINAL ACQUISITION RASTERS
# =====================================================

print("\n01 | ACQUISITION RASTER INVENTORY")

inventory = []

for row in manifest.itertuples(index=False):

    path = (
        SOURCE
        / str(row.year)
        / f"{row.acquisition_id}.tif"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    inventory.append({
        "year": int(row.year),
        "acquisition_id": row.acquisition_id,
        "path": path
    })

print(f"Final acquisition rasters: {len(inventory)}")
print("Intermediate processing tiles excluded.")

with rasterio.open(inventory[0]["path"]) as src:

    profile = src.profile.copy()
    shape = src.shape
    transform = src.transform
    crs = src.crs

    assert src.descriptions == expected_bands

    pixel_area = abs(
        transform.a * transform.e
        - transform.b * transform.d
    ) / 1e6

assert crs.to_epsg() == 32646

wards = wards.to_crs(crs)
boundary = boundary.to_crs(crs)

municipal_mask = rasterize(
    [(boundary.geometry.union_all(), 1)],
    out_shape=shape,
    transform=transform,
    fill=0,
    dtype="uint8"
).astype(bool)

ward_grid = rasterize(
    [
        (geom, int(number))
        for geom, number in zip(
            wards.geometry,
            wards["ward_number"]
        )
    ],
    out_shape=shape,
    transform=transform,
    fill=0,
    dtype="uint8"
)

print(f"Raster dimensions: {shape}")
print(f"Pixel area: {pixel_area * 1e6:.2f} m2")
print(
    "Rasterized municipal area: "
    f"{municipal_mask.sum() * pixel_area:.4f} km2"
)

# =====================================================
# 2. OUTPUT FUNCTIONS
# =====================================================

def save_raster(path, arrays, names, dtype, nodata):

    settings = profile.copy()

    settings.update(
        driver="GTiff",
        count=len(arrays),
        dtype=dtype,
        nodata=nodata,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_SAFER"
    )

    temporary = path.with_suffix(".tmp.tif")

    with rasterio.open(temporary, "w", **settings) as dst:

        for i, (arr, name) in enumerate(
            zip(arrays, names), start=1
        ):
            dst.write(arr.astype(dtype), i)
            dst.set_band_description(i, name)

    temporary.replace(path)

    return path


def frequency(numerator, denominator):

    result = np.full(
        shape, NODATA, dtype=np.float32
    )

    valid = (denominator > 0) & municipal_mask

    np.divide(
        numerator * 100.0,
        denominator,
        out=result,
        where=valid
    )

    return result


def area(mask):
    return float(
        np.count_nonzero(mask & municipal_mask)
        * pixel_area
    )


# =====================================================
# 3. PROCESS ALL TEN MONSOON SEASONS
# =====================================================

print("\n02 | HISTORICAL FLOOD AGGREGATION")

total = np.zeros(
    (5, *shape), dtype=np.uint16
)

observed_years = np.zeros(
    shape, dtype=np.uint8
)

detected_years = np.zeros(
    shape, dtype=np.uint8
)

annual_records = []
event_records = []
ward_records = []

for year in HISTORICAL_YEARS:

    selected = [
        item for item in inventory
        if item["year"] == year
    ]

    annual = np.zeros(
        (5, *shape), dtype=np.uint16
    )

    for item in tqdm(
        selected,
        desc=f"Monsoon {year}",
        unit="acquisition"
    ):

        with rasterio.open(item["path"]) as src:

            if (
                src.shape != shape
                or src.transform != transform
                or src.crs != crs
                or src.descriptions != expected_bands
            ):
                raise ValueError(
                    f"Inconsistent raster: {item['path']}"
                )

            data = src.read()

        if not np.isin(data, [0, 1]).all():
            raise ValueError(
                f"Nonbinary values: {item['acquisition_id']}"
            )

        observed, mappable, loose, nominal, strict = data

        if np.any(mappable > observed):
            raise ValueError(
                f"Invalid observation mask: "
                f"{item['acquisition_id']}"
            )

        if any(
            np.any(band > mappable)
            for band in (loose, nominal, strict)
        ):
            raise ValueError(
                f"Detection outside mappable area: "
                f"{item['acquisition_id']}"
            )

        annual += data

        event_records.append({
            "year": year,
            "acquisition_id": item["acquisition_id"],
            "radar_observed_km2": area(observed > 0),
            "mappable_km2": area(mappable > 0),
            "loose_candidate_km2": area(loose > 0),
            "nominal_candidate_km2": area(nominal > 0),
            "strict_candidate_km2": area(strict > 0)
        })

    total += annual

    observed_years += (
        annual[1] > 0
    ).astype(np.uint8)

    detected_years += (
        annual[3] > 0
    ).astype(np.uint8)

    annual_frequency = frequency(
        annual[3], annual[1]
    )

    annual_records.append({
        "year": year,
        "acquisitions": len(selected),
        "radar_observed_km2": area(annual[0] > 0),
        "mappable_km2": area(annual[1] > 0),
        "loose_union_km2": area(annual[2] > 0),
        "nominal_union_km2": area(annual[3] > 0),
        "strict_union_km2": area(annual[4] > 0)
    })

    annual_output = np.where(
        municipal_mask[None, :, :],
        annual,
        65535
    ).astype(np.uint16)

    save_raster(
        DEST / f"annual_counts_{year}.tif",
        annual_output,
        [
            "radar_observation_count",
            "mappable_observation_count",
            "loose_detection_count",
            "nominal_detection_count",
            "strict_detection_count"
        ],
        "uint16",
        65535
    )

    save_raster(
        DEST / f"annual_recurrence_{year}.tif",
        [annual_frequency],
        ["nominal_detection_frequency_pct"],
        "float32",
        NODATA
    )

    for number in range(1, 61):

        mask = ward_grid == number
        mapped = mask & (annual[1] > 0)

        denominator = annual[1][mask].sum(
            dtype=np.uint64
        )

        numerator = annual[3][mask].sum(
            dtype=np.uint64
        )

        ward_records.append({
            "year": year,
            "ward_number": number,
            "ward_raster_area_km2": (
                mask.sum() * pixel_area
            ),
            "mappable_area_km2": (
                mapped.sum() * pixel_area
            ),
            "candidate_union_km2": (
                (mask & (annual[3] > 0)).sum()
                * pixel_area
            ),
            "valid_pixel_observations": int(denominator),
            "candidate_pixel_observations": int(numerator),
            "detection_frequency_pct": (
                100 * numerator / denominator
                if denominator else np.nan
            )
        })

    print(
        f"[COMPLETE] {year} | "
        f"{len(selected)} acquisitions | "
        f"Nominal candidate union: "
        f"{area(annual[3] > 0):.4f} km2"
    )


# =====================================================
# 4. TEN-YEAR RECURRENCE
# =====================================================

print("\n03 | TEN-YEAR DETECTION RECURRENCE")

observed, mappable, loose, nominal, strict = total

assert np.all(mappable <= observed)
assert np.all(nominal <= mappable)
assert np.all(loose <= mappable)
assert np.all(strict <= mappable)
assert np.all(observed <= len(manifest))
assert np.all(detected_years <= observed_years)

loose_frequency = frequency(loose, mappable)
nominal_frequency = frequency(nominal, mappable)
strict_frequency = frequency(strict, mappable)

year_frequency = frequency(
    detected_years, observed_years
)

counts = np.where(
    municipal_mask[None, :, :],
    total,
    65535
).astype(np.uint16)

save_raster(
    DEST / "06_observation_detection_counts.tif",
    counts,
    [
        "radar_observation_count",
        "mappable_observation_count",
        "loose_detection_count",
        "nominal_detection_count",
        "strict_detection_count"
    ],
    "uint16",
    65535
)

save_raster(
    DEST / "06_detection_recurrence.tif",
    [
        loose_frequency,
        nominal_frequency,
        strict_frequency,
        year_frequency
    ],
    [
        "loose_detection_frequency_pct",
        "nominal_detection_frequency_pct",
        "strict_detection_frequency_pct",
        "detected_year_frequency_pct"
    ],
    "float32",
    NODATA
)

save_raster(
    DEST / "06_yearly_detection_counts.tif",
    [
        np.where(municipal_mask, observed_years, 255),
        np.where(municipal_mask, detected_years, 255)
    ],
    [
        "mappable_year_count",
        "nominal_detected_year_count"
    ],
    "uint8",
    255
)

# =====================================================
# 5. OBSERVATION SUPPORT
# =====================================================

print("\n04 | OBSERVATION SUPPORT")

support = np.full(
    shape, 255, dtype=np.uint8
)

support[municipal_mask] = 0

support[
    municipal_mask & (mappable >= 1)
] = 1

support[
    municipal_mask & (mappable >= 10)
] = 2

support[
    municipal_mask & (mappable >= 30)
] = 3

save_raster(
    DEST / "06_observation_support.tif",
    [support],
    ["observation_support_class"],
    "uint8",
    255
)

# =====================================================
# 6. WARD AND ANNUAL STATISTICS
# =====================================================

print("\n05 | STATISTICAL OUTPUTS")

annual_df = pd.DataFrame(annual_records)
events_df = pd.DataFrame(event_records)
ward_df = pd.DataFrame(ward_records)

annual_df.to_csv(
    REPORTS / "06_annual_flood_evidence.csv",
    index=False
)

events_df.to_csv(
    REPORTS / "06_acquisition_flood_evidence.csv",
    index=False
)

ward_df.to_csv(
    REPORTS / "06_annual_ward_flood_evidence.csv",
    index=False
)

ward_summary = []

for number in range(1, 61):

    mask = ward_grid == number
    mapped = mask & (mappable > 0)

    denominator = mappable[mask].sum(
        dtype=np.uint64
    )

    numerator = nominal[mask].sum(
        dtype=np.uint64
    )

    ward_summary.append({
        "ward_number": number,
        "ward_raster_area_km2": (
            mask.sum() * pixel_area
        ),
        "mappable_area_km2": (
            mapped.sum() * pixel_area
        ),
        "historical_candidate_union_km2": (
            (mask & (nominal > 0)).sum()
            * pixel_area
        ),
        "repeated_detection_area_km2": (
            (mask & (detected_years >= 2)).sum()
            * pixel_area
        ),
        "detection_frequency_pct": (
            100 * numerator / denominator
            if denominator else np.nan
        )
    })

ward_summary = pd.DataFrame(ward_summary)

ward_summary.to_csv(
    REPORTS / "06_ward_flood_evidence.csv",
    index=False
)

wards.merge(
    ward_summary,
    on="ward_number"
).to_file(
    DEST / "06_ward_flood_evidence.gpkg",
    driver="GPKG"
)

print(annual_df.to_string(index=False))

# =====================================================
# 7. MAPS AND CHARTS
# =====================================================

print("\n06 | MAP AND CHART GENERATION")

extent = rasterio.transform.array_bounds(
    shape[0], shape[1], transform
)

west, south, east, north = extent
plot_extent = [west, east, south, north]

xmin, ymin, xmax, ymax = boundary.total_bounds


def base_map(ax):

    wards.boundary.plot(
        ax=ax,
        color="#606060",
        linewidth=0.25
    )

    boundary.boundary.plot(
        ax=ax,
        color="#303030",
        linewidth=0.8
    )

    ax.set_xlim(xmin - 500, xmax + 500)
    ax.set_ylim(ymin - 500, ymax + 500)
    ax.set_aspect("equal")
    ax.set_axis_off()


fig, ax = plt.subplots(figsize=(12, 10))

image = ax.imshow(
    np.ma.masked_where(
        nominal_frequency == NODATA,
        nominal_frequency
    ),
    extent=plot_extent,
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    interpolation="nearest"
)

base_map(ax)

fig.colorbar(
    image,
    ax=ax,
    shrink=0.7,
    label="Detection frequency (%)"
)

ax.set_title(
    "Historical Satellite Flood Detection Recurrence\n"
    "Guwahati | Monsoon 2017–2026",
    fontsize=15,
    fontweight="bold"
)

fig.text(
    0.5, 0.04,
    "Experimental flood candidates; not validated flood probability.",
    ha="center",
    fontsize=10
)

fig.savefig(
    MAPS / "06_flood_detection_recurrence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 10))

image = ax.imshow(
    np.ma.masked_where(support == 255, support),
    extent=plot_extent,
    cmap=ListedColormap([
        "#D0D0D0",
        "#D9E8D9",
        "#6AA773",
        "#164B25"
    ]),
    vmin=-0.5,
    vmax=3.5,
    interpolation="nearest"
)

base_map(ax)

cbar = fig.colorbar(
    image,
    ax=ax,
    ticks=[0, 1, 2, 3],
    shrink=0.7
)

cbar.ax.set_yticklabels([
    "No usable observations",
    "1–9 observations",
    "10–29 observations",
    "30+ observations"
])

ax.set_title(
    "Historical Radar Observation Support",
    fontsize=15,
    fontweight="bold"
)

fig.savefig(
    MAPS / "06_observation_support.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    annual_df["year"],
    annual_df["loose_union_km2"],
    marker="o",
    color="#6AA773",
    label="Loose"
)

ax.plot(
    annual_df["year"],
    annual_df["nominal_union_km2"],
    marker="o",
    color="#164B25",
    linewidth=2.5,
    label="Nominal"
)

ax.plot(
    annual_df["year"],
    annual_df["strict_union_km2"],
    marker="o",
    color="#606060",
    label="Strict"
)

ax.set_title(
    "Annual Satellite Flood Candidate Extent",
    fontsize=15,
    fontweight="bold"
)

ax.set_ylabel("Candidate union area (km²)")
ax.set_xticks(HISTORICAL_YEARS)
ax.grid(alpha=0.2)
ax.legend(frameon=False)

fig.tight_layout()

fig.savefig(
    CHARTS / "06_annual_flood_evidence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# =====================================================
# 8. FINAL VALIDATION AND REPORT
# =====================================================

print("\n07 | FINAL VALIDATION")

assert len(events_df) == 279
assert len(annual_df) == 10
assert len(ward_df) == 600
assert len(ward_summary) == 60

for arr in [
    loose_frequency,
    nominal_frequency,
    strict_frequency,
    year_frequency
]:

    valid = arr != NODATA

    assert np.all(np.isfinite(arr[valid]))
    assert np.all(arr[valid] >= 0)
    assert np.all(arr[valid] <= 100)

summary = {
    "step": "05-06",
    "timestamp": datetime.now().astimezone().isoformat(),
    "status": "EXPERIMENTAL_EVIDENCE_COMPLETE",
    "acquisitions_processed": len(events_df),
    "years": len(annual_df),
    "wards": len(ward_summary),
    "municipal_raster_area_km2": area(municipal_mask),
    "radar_observed_area_km2": area(observed > 0),
    "mappable_area_km2": area(mappable > 0),
    "unmappable_area_km2": area(mappable == 0),
    "historical_nominal_union_km2": area(nominal > 0),
    "repeated_detection_area_km2": area(
        detected_years >= 2
    ),
    "area_with_30_plus_observations_km2": area(
        mappable >= 30
    ),
    "classification": "experimental SAR flood candidates",
    "recurrence_definition": (
        "candidate detections divided by "
        "mappable observations"
    ),
    "confirmed_flood_extent": False,
    "supervised_training_labels_approved": False,
    "previous_adoption_hold_preserved": True,
    "independent_validation_completed": False,
    "output_directory": str(DEST)
}

(REPORTS / "06_flood_evidence_metadata.json").write_text(
    json.dumps(summary, indent=2)
)

print("=" * 65)
print("STEP 05–06 | EXPERIMENTAL EVIDENCE COMPLETE")
print(f"Acquisitions       : {len(events_df)}")
print(f"Years              : {len(annual_df)}")
print(f"Wards              : {len(ward_summary)}")
print(f"Ward-year records  : {len(ward_df)}")
print(
    f"Mappable area      : "
    f"{area(mappable > 0):.4f} km2"
)
print(
    f"Historical union   : "
    f"{area(nominal > 0):.4f} km2"
)
print(
    f"Repeated detections: "
    f"{area(detected_years >= 2):.4f} km2"
)
print("All numerical integrity checks passed.")
print("Scientific classification hold preserved.")
print(f"Outputs: {DEST}")
print("=" * 65)
