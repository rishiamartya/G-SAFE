
import sys
import os
import json
import shutil
import platform
import importlib
from pathlib import Path
from datetime import datetime
from importlib.metadata import version

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *

print("=" * 70)
print("FLOODWATCH GUWAHATI")
print("STEP 01_01 | COMPREHENSIVE PROJECT REVERIFICATION")
print("=" * 70)

checks = []


def record(category, name, status, detail=""):
    checks.append({
        "category": category,
        "name": name,
        "status": status,
        "detail": str(detail)
    })
    print(f"[{status}] {name}: {detail}", flush=True)


print("\n01 | SYSTEM INFORMATION")

record("System", "Operating system", "PASS", platform.platform())
record("System", "Python version", "PASS", sys.version.split()[0])
record("System", "Python executable", "PASS", sys.executable)
record("System", "Project directory", "PASS", ROOT)

venv_active = sys.prefix != sys.base_prefix

record(
    "System",
    "Virtual environment",
    "PASS" if venv_active else "FAIL",
    sys.prefix
)

disk = shutil.disk_usage(ROOT)
free_gb = disk.free / (1024 ** 3)

record(
    "System",
    "Available disk space",
    "PASS" if free_gb >= 20 else "WARNING",
    f"{free_gb:.2f} GB"
)

print("\n02 | PACKAGE VERIFICATION")

packages = {
    "ee": "earthengine-api",
    "geemap": "geemap",
    "geopandas": "geopandas",
    "pandas": "pandas",
    "numpy": "numpy",
    "rasterio": "rasterio",
    "shapely": "shapely",
    "pyproj": "pyproj",
    "scipy": "scipy",
    "osmnx": "osmnx",
    "requests": "requests",
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "shap": "shap",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "folium": "folium",
    "streamlit": "streamlit",
    "streamlit_folium": "streamlit-folium",
    "pydeck": "pydeck",
    "pyarrow": "pyarrow",
    "PIL": "Pillow",
    "cv2": "opencv-python",
    "tqdm": "tqdm"
}

for module, distribution in packages.items():
    try:
        importlib.import_module(module)

        try:
            installed_version = version(distribution)
        except Exception:
            installed_version = "Import successful"

        record("Packages", module, "PASS", installed_version)

    except Exception as e:
        record("Packages", module, "FAIL", e)


print("\n03 | GOOGLE EARTH ENGINE")

try:
    import ee

    ee.Initialize(project=GEE_PROJECT)

    response = ee.Number(1).getInfo()

    record(
        "Earth Engine",
        "Authentication and server connection",
        "PASS" if response == 1 else "FAIL",
        GEE_PROJECT
    )

    point = ee.Geometry.Point([LONGITUDE, LATITUDE])

    count = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(point)
        .filterDate("2026-06-01", "2026-10-01")
        .size()
        .getInfo()
    )

    record(
        "Earth Engine",
        "Sentinel-1 catalogue access",
        "PASS" if count > 0 else "FAIL",
        f"{count} intersecting scenes"
    )

except Exception as e:
    record("Earth Engine", "Connection", "FAIL", e)


print("\n04 | PROJECT CONFIGURATION")

record(
    "Configuration",
    "Historical years",
    "PASS" if HISTORICAL_YEARS == list(range(2017, 2027))
    else "FAIL",
    HISTORICAL_YEARS
)

record(
    "Configuration",
    "Monsoon months",
    "PASS" if MONSOON_MONTHS == [6, 7, 8, 9]
    else "FAIL",
    MONSOON_MONTHS
)

record(
    "Configuration",
    "Projected CRS",
    "PASS" if CRS_PROJECTED == "EPSG:32646"
    else "FAIL",
    CRS_PROJECTED
)

record(
    "Configuration",
    "Geographic CRS",
    "PASS" if CRS_GEOGRAPHIC == "EPSG:4326"
    else "FAIL",
    CRS_GEOGRAPHIC
)

record(
    "Configuration",
    "Flood mapping resolution",
    "PASS" if FLOOD_RESOLUTION == 10 else "WARNING",
    f"{FLOOD_RESOLUTION} m"
)


print("\n05 | DIRECTORY INTEGRITY")

directories = [
    ROOT / "scripts",
    RAW,
    PROCESSED,
    HISTORICAL,
    LIVE,
    MAPS,
    CHARTS,
    REPORTS,
    MODELS,
    OUTPUTS / "logs"
]

for directory in directories:
    exists = directory.is_dir()

    record(
        "Directories",
        str(directory.relative_to(ROOT)),
        "PASS" if exists else "WARNING",
        "Present" if exists else "Missing"
    )


print("\n06 | EXISTING SCRIPT INTEGRITY")

scripts = sorted((ROOT / "scripts").glob("*.py"))

for script in scripts:
    try:
        compile(
            script.read_text(encoding="utf-8"),
            str(script),
            "exec"
        )

        record("Scripts", script.name, "PASS", "Valid syntax")

    except Exception as e:
        record("Scripts", script.name, "FAIL", e)


print("\n07 | EXISTING DATA INVENTORY")

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(items, **kwargs):
        return items

inventory = []

for directory in tqdm(
    [RAW, PROCESSED, HISTORICAL, LIVE, OUTPUTS],
    desc="Scanning project datasets",
    unit="directory"
):
    files = [p for p in directory.rglob("*") if p.is_file()]
    size_bytes = sum(p.stat().st_size for p in files)

    inventory.append({
        "directory": str(directory.relative_to(ROOT)),
        "files": len(files),
        "size_gb": round(size_bytes / (1024 ** 3), 4)
    })

    record(
        "Inventory",
        str(directory.relative_to(ROOT)),
        "PASS" if files else "WARNING",
        f"{len(files):,} files | "
        f"{size_bytes / (1024 ** 3):.3f} GB"
    )


print("\n08 | ESSENTIAL EXISTING OUTPUTS")

expected_files = [
    PROCESSED / "guwahati_wards.geojson",
    PROCESSED / "guwahati_boundary.geojson",
    PROCESSED / "guwahati_extended_aoi.geojson",
    PROCESSED / "03_01_hourly_weather.parquet",
    PROCESSED / "03_01_daily_weather.csv",
    PROCESSED / "03_01_annual_weather.csv",
    PROCESSED / "04_01_sentinel1_inventory.csv",
    PROCESSED / "04_01_orbit_date_inventory.csv",
    PROCESSED / "04_02_flood_processing_manifest.csv",
    REPORTS / "05_adoption_gate.json"
]

for file in expected_files:
    exists = file.is_file()

    record(
        "Existing outputs",
        file.name,
        "PASS" if exists and file.stat().st_size > 0 else "FAIL",
        f"{file.stat().st_size:,} bytes" if exists else "Missing"
    )


print("\n09 | HISTORICAL FLOOD ADOPTION STATUS")

gate_file = REPORTS / "05_adoption_gate.json"
gate = {}

if gate_file.exists():
    try:
        gate = json.loads(gate_file.read_text())

        record(
            "Scientific status",
            "Step 05 adoption",
            "INFO",
            gate.get("status", "Unknown")
        )

        record(
            "Scientific status",
            "Downstream approval",
            "INFO",
            gate.get("downstream_approved", "Unknown")
        )

    except Exception as e:
        record("Scientific status", "Adoption gate", "WARNING", e)


print("\n10 | REVERIFICATION SUMMARY")

passed = sum(c["status"] == "PASS" for c in checks)
failed = sum(c["status"] == "FAIL" for c in checks)
warnings = sum(c["status"] == "WARNING" for c in checks)

report = {
    "project": PROJECT_NAME,
    "step": "01_01",
    "timestamp": datetime.now().astimezone().isoformat(),
    "python": sys.version,
    "project_root": str(ROOT),
    "passed": passed,
    "failed": failed,
    "warnings": warnings,
    "checks": checks,
    "inventory": inventory,
    "historical_flood_adoption": gate,
    "scientific_validation_completed": False,
    "status": (
        "FAIL" if failed else
        "PASS_WITH_WARNINGS" if warnings else "PASS"
    )
}

REPORTS.mkdir(parents=True, exist_ok=True)

report_path = REPORTS / "01_01_project_reverification.json"

report_path.write_text(
    json.dumps(report, indent=4, default=str),
    encoding="utf-8"
)

print("=" * 70)
print(f"Passed checks : {passed}")
print(f"Failed checks : {failed}")
print(f"Warnings      : {warnings}")
print(f"Status        : {report['status']}")
print(f"Report        : {report_path}")

if failed:
    print("\nSTEP 01_01 REQUIRES CORRECTIONS")
else:
    print("\nSTEP 01_01 | TECHNICAL REVERIFICATION COMPLETE")
    print("Scientific dataset validation remains pending.")

print("=" * 70)

sys.exit(1 if failed else 0)
