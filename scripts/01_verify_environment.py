import sys
import importlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *
import ee

packages = [
    "ee", "geemap", "geopandas", "pandas",
    "numpy", "rasterio", "shapely", "pyproj",
    "scipy", "osmnx", "requests", "sklearn",
    "xgboost", "shap", "matplotlib", "seaborn",
    "plotly", "folium", "streamlit",
    "streamlit_folium", "pydeck", "pyarrow",
    "PIL", "cv2", "tqdm"
]

print("=" * 60)
print("FLOODWATCH GUWAHATI | ENVIRONMENT VERIFICATION")
print("=" * 60)
print(f"Python: {sys.version.split()[0]}")
print(f"Project: {ROOT}\n")

failed = []

for package in packages:
    try:
        importlib.import_module(package)
        print(f"[PASS] {package}")
    except Exception as e:
        failed.append(package)
        print(f"[FAIL] {package}: {e}")

print("\nGOOGLE EARTH ENGINE")

try:
    ee.Initialize(project=GEE_PROJECT)
    print(f"[PASS] Project: {GEE_PROJECT}")
    print(f"[PASS] Server response: {ee.Number(1).getInfo()}")
except Exception as e:
    failed.append("Earth Engine")
    print(f"[FAIL] {e}")

print("\nPROJECT DIRECTORIES")

for directory in [
    RAW, PROCESSED, HISTORICAL, LIVE,
    MAPS, CHARTS, REPORTS, MODELS
]:
    if directory.exists():
        print(f"[PASS] {directory.relative_to(ROOT)}")
    else:
        failed.append(str(directory))

print("\n" + "=" * 60)

if failed:
    print("STATUS: SETUP INCOMPLETE")
    print("Failed:", ", ".join(failed))
else:
    print("STATUS: ALL SYSTEMS READY")
    print("STEP 01 COMPLETED SUCCESSFULLY")

print("=" * 60)
sys.exit(1 if failed else 0)
