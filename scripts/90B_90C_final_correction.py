from pathlib import Path
import sys
import json
import shutil
import runpy
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *
import numpy as np
import pandas as pd
from tqdm import tqdm

START = time.time()

print("=" * 76)
print("STEP 90B–90C | FINAL SCIENTIFIC AND VISUAL CORRECTION")
print("=" * 76)

# ============================================================
# 1. REPAIR HISTORICAL RAINFALL–ACQUISITION MATCHING
# ============================================================

print("\n[1/4] Repairing historical rainfall timestamps")

weather = pd.read_parquet(
    PROCESSED / "03_01_hourly_weather.parquet"
)

manifest = pd.read_csv(
    PROCESSED / "04_02_flood_processing_manifest.csv"
)

event_path = REPORTS / "84_historical_event_catalogue.csv"
events = pd.read_csv(event_path)

durations = [3, 6, 12, 24, 48, 72]

def to_ist(values):
    t = pd.to_datetime(values, errors="raise")
    if t.dt.tz is None:
        return t.dt.tz_localize("Asia/Kolkata")
    return t.dt.tz_convert("Asia/Kolkata")

weather["time"] = to_ist(weather["time"])

rain = (
    weather.set_index("time")["precipitation"]
    .sort_index()
    .astype(float)
)

assert not rain.index.has_duplicates, "Duplicate weather timestamps"

rain = rain.asfreq("h")
rain = rain.where(rain >= 0)

assert manifest["acquisition_id"].is_unique
assert events["acquisition_id"].is_unique

acquisition_times = (
    manifest.set_index("acquisition_id")
    ["first_scene_start_utc"]
)

events["acquisition_start_utc"] = pd.to_datetime(
    events["acquisition_id"].map(acquisition_times),
    utc=True,
    errors="raise"
)

assert events["acquisition_start_utc"].notna().all()

events["acquisition_start_ist"] = (
    events["acquisition_start_utc"]
    .dt.tz_convert("Asia/Kolkata")
)

# Open-Meteo hourly precipitation represents the preceding hour.
# Match only completed hourly accumulation intervals.

events["rainfall_cutoff_ist"] = (
    events["acquisition_start_ist"].dt.floor("h")
)

quality = []

for h in tqdm(durations, desc="Rainfall matching"):

    rolling = rain.rolling(h, min_periods=h).sum()

    monsoon = rolling[
        rolling.index.month.isin([6, 7, 8, 9])
    ]

    wet = np.sort(
        monsoon[monsoon > 0].dropna().to_numpy()
    )

    assert len(wet) > 0

    values = rolling.reindex(
        pd.DatetimeIndex(events["rainfall_cutoff_ist"])
    ).to_numpy()

    percentile = np.full(len(values), np.nan)

    valid = np.isfinite(values)

    percentile[valid] = (
        100 * np.searchsorted(
            wet, values[valid], side="right"
        ) / len(wet)
    )

    events[f"rainfall_{h}h_mm"] = values
    events[f"rainfall_{h}h_percentile"] = percentile

    quality.append({
        "duration_hours": h,
        "events": len(events),
        "matched_events": int(valid.sum()),
        "missing_events": int((~valid).sum()),
        "positive_rainfall_events": int(
            (values[valid] > 0).sum()
        ),
        "maximum_rainfall_mm": (
            float(np.nanmax(values))
            if valid.any() else None
        )
    })

quality = pd.DataFrame(quality)

print(quality.to_string(index=False))

assert (quality["missing_events"] == 0).all(), (
    "Incomplete rainfall matching. Existing files preserved."
)

assert quality["positive_rainfall_events"].sum() > 0, (
    "No positive rainfall matches. Review timestamps."
)

backup = event_path.with_suffix(".pre90B.csv")

if not backup.exists():
    shutil.copy2(event_path, backup)

events.to_csv(event_path, index=False)

scenario = PROCESSED / "scenario_intelligence"
scenario.mkdir(parents=True, exist_ok=True)

events.to_parquet(
    scenario / "84_historical_event_catalogue.parquet",
    index=False
)

quality.to_csv(
    REPORTS / "90B_rainfall_matching_quality.csv",
    index=False
)

print("PASS | Historical rainfall matching repaired")


# ============================================================
# 2. VERIFY CRITICAL RASTER BANDS
# ============================================================

print("\n[2/4] Verifying critical raster data")

import rasterio

recurrence = (
    HISTORICAL / "06_flood_recurrence"
    / "06_detection_recurrence.tif"
)

with rasterio.open(recurrence) as src:

    descriptions = list(src.descriptions)

    required = "detected_year_frequency_pct"

    assert required in descriptions, (
        f"Required recurrence band missing: {descriptions}"
    )

    recurrence_band = descriptions.index(required) + 1

    a = src.read(recurrence_band, masked=True)
    values = a.compressed()
    values = values[np.isfinite(values)]

    assert len(values) > 0
    assert values.min() >= 0
    assert values.max() <= 100

    print("Detected-year frequency band:", recurrence_band)
    print("Valid pixels:", len(values))
    print("Value range:", values.min(), values.max())

print("PASS | Recurrence raster verified")


# ============================================================
# 3. INSTALL SAFE MATPLOTLIB RENDERING CORRECTIONS
# ============================================================

print("\n[3/4] Installing rendering safeguards")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.collections import PatchCollection
from matplotlib.colors import (
    TwoSlopeNorm,
    ListedColormap,
    BoundaryNorm
)
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

FONT = "DejaVu Sans"
DPI = 900

plt.rcParams.update({
    "font.family": FONT,
    "font.weight": "normal",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "figure.autolayout": False,
    "figure.constrained_layout.use": False
})

OUT = OUTPUTS / "publication_figures"

(OUT / "JPG").mkdir(parents=True, exist_ok=True)
(OUT / "PDF").mkdir(parents=True, exist_ok=True)

original_savefig = Figure.savefig

susceptibility_colors = [
    "#1A9850",
    "#91CF60",
    "#FEE08B",
    "#FC8D59",
    "#D73027"
]

susceptibility_labels = [
    "Very low",
    "Low",
    "Moderate",
    "High",
    "Very high"
]

def correct_figure(fig):

    for text in fig.findobj(Text):
        text.set_fontfamily(FONT)

    for ax in list(fig.axes):

        title = ax.get_title().lower()

        ax.title.set_fontweight("bold")
        ax.xaxis.label.set_fontweight("bold")
        ax.yaxis.label.set_fontweight("bold")

        for tick in (
            ax.get_xticklabels() + ax.get_yticklabels()
        ):
            tick.set_fontweight("bold")

        if ax.images:

            # Raster above polygon backgrounds, but below
            # transparent ward boundaries.

            for image in ax.images:
                image.set_zorder(2)
                image.set_interpolation("nearest")

                arr = np.ma.masked_invalid(
                    np.ma.asarray(image.get_array())
                )

                arr = np.ma.masked_where(
                    np.asarray(arr.data) == -9999,
                    arr
                )

                if arr.ndim == 2:

                    assert arr.count() > 0, (
                        f"No valid rendered pixels: {title}"
                    )

                    image.set_array(arr)

                    cmap = image.get_cmap().copy()
                    cmap.set_bad("#D1D5DB")
                    image.set_cmap(cmap)

                if (
                    "residual" in title
                    and arr.ndim == 2
                ):

                    limit = float(
                        np.max(np.abs(arr.compressed()))
                    )

                    if limit > 0:
                        image.set_cmap("RdBu_r")
                        image.set_norm(
                            TwoSlopeNorm(
                                vmin=-limit,
                                vcenter=0,
                                vmax=limit
                            )
                        )

                if (
                    "conditional" in title
                    and "frequency" in title
                ):
                    image.set_cmap("YlOrRd")

                if (
                    "susceptibility" in title
                    and arr.ndim == 2
                    and np.all(
                        np.isin(
                            np.unique(arr.compressed()),
                            [1, 2, 3, 4, 5]
                        )
                    )
                ):

                    cmap = ListedColormap(
                        susceptibility_colors
                    )

                    cmap.set_bad("#D1D5DB")

                    image.set_cmap(cmap)

                    image.set_norm(
                        BoundaryNorm(
                            np.arange(0.5, 6.5),
                            cmap.N
                        )
                    )

                    colorbar = getattr(
                        image, "colorbar", None
                    )

                    if colorbar is not None:
                        colorbar.set_ticks([1, 2, 3, 4, 5])
                        colorbar.set_ticklabels(
                            susceptibility_labels
                        )

            # Prevent filled ward polygons from hiding rasters.

            for collection in ax.collections:

                if isinstance(collection, PatchCollection):

                    collection.set_facecolor("none")
                    collection.set_edgecolor("#374151")
                    collection.set_linewidth(0.35)
                    collection.set_zorder(4)

        # Correct misleading negative rainfall axis
        # when every displayed rainfall value is zero.

        if (
            "rainfall" in title
            and "snapshot" in title
        ):

            heights = [
                p.get_height()
                for p in ax.patches
                if hasattr(p, "get_height")
            ]

            if heights and np.allclose(heights, 0):

                ax.set_ylim(0, 1)
                ax.yaxis.set_major_locator(
                    MaxNLocator(5)
                )

                if not any(
                    t.get_gid() == "zero_rainfall_note"
                    for t in ax.texts
                ):

                    note = ax.text(
                        0.5, 0.55,
                        "0 mm across all displayed windows",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=15,
                        fontweight="bold",
                        color="#374151"
                    )

                    note.set_gid("zero_rainfall_note")

    fig.canvas.draw()

def corrected_savefig(self, fname, *args, **kwargs):

    correct_figure(self)

    kwargs["dpi"] = DPI

    if isinstance(fname, (str, Path)):

        path = Path(fname)

        if path.is_relative_to(OUT):

            relative = path.relative_to(OUT)

            parts = [
                p for p in relative.parts
                if p.upper() not in {
                    "PNG", "JPG", "JPEG", "PDF"
                }
            ]

            suffix = path.suffix.lower()

            if suffix in {".png", ".jpg", ".jpeg"}:

                path = (
                    OUT / "JPG" / Path(*parts)
                ).with_suffix(".jpg")

                kwargs["format"] = "jpeg"
                kwargs["pil_kwargs"] = {
                    "quality": 95,
                    "subsampling": 0
                }

            elif suffix == ".pdf":

                path = (
                    OUT / "PDF" / Path(*parts)
                ).with_suffix(".pdf")

                kwargs["format"] = "pdf"
                kwargs.pop("pil_kwargs", None)

            path.parent.mkdir(
                parents=True, exist_ok=True
            )

            fname = path

    return original_savefig(
        self, fname, *args, **kwargs
    )

Figure.savefig = corrected_savefig

print("PASS | Rendering safeguards installed")


# ============================================================
# 4. REGENERATE EXISTING PUBLICATION FIGURES
# ============================================================

print("\n[4/4] Regenerating publication figures")

engine = ROOT / "scripts" / "90_visualisation_engine.py"

assert engine.exists(), "Step 90 engine not found"

# Preserve original visualisation code.
# Correct recurrence band where the existing call explicitly
# identifies the detected-year frequency figure.

import ast

source = engine.read_text()
tree = ast.parse(source)

class RecurrenceCorrection(ast.NodeTransformer):

    def visit_Call(self, node):

        self.generic_visit(node)

        strings = [
            x.value for x in ast.walk(node)
            if isinstance(x, ast.Constant)
            and isinstance(x.value, str)
        ]

        combined = " ".join(strings).lower()

        if (
            "06_detection_recurrence.tif" in combined
            and (
                "detected-year" in combined
                or "detected_year" in combined
            )
        ):

            for keyword in node.keywords:
                if keyword.arg == "band":
                    keyword.value = ast.Constant(
                        recurrence_band
                    )

        return node

tree = RecurrenceCorrection().visit(tree)
ast.fix_missing_locations(tree)

namespace = {
    "__name__": "__main__",
    "__file__": str(engine)
}

exit_code = 0

try:
    exec(
        compile(tree, str(engine), "exec"),
        namespace
    )
except SystemExit as exc:
    exit_code = int(exc.code or 0)

jpgs = sorted((OUT / "JPG").rglob("*.jpg"))
pdfs = sorted((OUT / "PDF").rglob("*.pdf"))

jpg_keys = {
    str(p.relative_to(OUT / "JPG").with_suffix(""))
    for p in jpgs
}

pdf_keys = {
    str(p.relative_to(OUT / "PDF").with_suffix(""))
    for p in pdfs
}

paired = jpg_keys & pdf_keys

inventory = pd.DataFrame([
    {
        "figure": key,
        "jpg": str(OUT / "JPG" / (key + ".jpg")),
        "pdf": str(OUT / "PDF" / (key + ".pdf")),
        "dpi": DPI
    }
    for key in sorted(paired)
])

inventory.to_csv(
    REPORTS / "90C_final_figure_inventory.csv",
    index=False
)

metadata = {
    "historical_events": len(events),
    "rainfall_matching_complete": True,
    "recurrence_band": recurrence_band,
    "jpg_files": len(jpgs),
    "pdf_files": len(pdfs),
    "paired_figures": len(paired),
    "engine_exit_code": exit_code,
    "dpi": DPI,
    "font": FONT,
    "new_downloads": False,
    "models_retrained": False,
    "synthetic_data_created": False,
    "scientific_adoption_hold_preserved": True,
    "visual_review_required": True,
    "elapsed_minutes": round(
        (time.time() - START) / 60, 2
    )
}

(REPORTS / "90C_final_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 76)
print("STEP 90B–90C | EXECUTION SUMMARY")
print("=" * 76)

for key, value in metadata.items():
    print(f"{key}: {value}")

print("JPG directory:", OUT / "JPG")
print("PDF directory:", OUT / "PDF")
print("=" * 76)

if exit_code or jpg_keys != pdf_keys or not paired:
    sys.exit(1)
