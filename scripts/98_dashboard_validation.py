from pathlib import Path
import sys
import json
import importlib

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from config import *
import pandas as pd
import geopandas as gpd
import rasterio

checks = []

def check(name, test):

    try:

        result = bool(test())

        checks.append({
            "check": name,
            "status": "PASS" if result else "FAIL"
        })

    except Exception as exc:

        checks.append({
            "check": name,
            "status": "FAIL",
            "error": str(exc)
        })


def csv_count(path, count):

    return len(pd.read_csv(path)) == count


def raster_check(path, bands):

    with rasterio.open(path) as src:

        return (
            src.count >= bands
            and src.crs is not None
            and src.width > 0
            and src.height > 0
        )


print("="*72)
print("STEP 98 | FLOODWATCH DASHBOARD PREFLIGHT")
print("="*72)

check(
    "Municipal wards",
    lambda: len(gpd.read_file(
        PROCESSED / "working_boundaries/guwahati_wards.gpkg"
    )) == 60
)

check(
    "Historical acquisitions",
    lambda: csv_count(
        REPORTS / "84_historical_event_catalogue.csv",
        279
    )
)

check(
    "Historical annual scenarios",
    lambda: csv_count(
        REPORTS / "84_annual_scenario_summary.csv",
        10
    )
)

check(
    "Annual ward scenarios",
    lambda: csv_count(
        REPORTS / "84_annual_ward_scenarios.csv",
        600
    )
)

for year in range(2017, 2027):

    check(
        f"Annual SAR raster {year}",
        lambda y=year: raster_check(
            HISTORICAL / "05_02_candidate_archive"
            / f"05_02_annual_union_{y}.tif",
            3
        )
    )

check(
    "Detection recurrence raster",
    lambda: raster_check(
        HISTORICAL / "06_flood_recurrence"
        / "06_detection_recurrence.tif", 4
    )
)

check(
    "Observation support raster",
    lambda: raster_check(
        HISTORICAL / "06_flood_recurrence"
        / "06_observation_support.tif", 1
    )
)

check(
    "All acquisition raster paths",
    lambda: all(
        (Path(p) if Path(p).is_absolute()
         else ROOT / p).exists()
        for p in pd.read_csv(
            REPORTS / "84_historical_event_catalogue.csv"
        ).raster_path
    )
)

check(
    "GeoAI spatial predictions",
    lambda: len(pd.read_parquet(
        PROCESSED / "geoai/refined_outputs"
        / "73_refined_spatial_predictions.parquet"
    )) == 17363
)

check(
    "Refined susceptibility raster",
    lambda: raster_check(
        PROCESSED / "geoai/refined_outputs"
        / "73_refined_susceptibility.tif", 1
    )
)

check(
    "SHAP importance",
    lambda: len(pd.read_csv(
        REPORTS / "71_shap_importance.csv"
    )) == 18
)

check(
    "Ward exposure",
    lambda: csv_count(
        REPORTS / "82_integrated_ward_exposure.csv",
        60
    )
)

check(
    "Ground intelligence candidates",
    lambda: len(pd.read_parquet(
        PROCESSED / "news_intelligence"
        / "89_ground_incidents.parquet"
    )) == 74
)

check(
    "Satellite-news comparisons",
    lambda: csv_count(
        PROCESSED / "news_intelligence"
        / "89_satellite_news_comparison.csv",
        33
    )
)

check(
    "Live weather provenance",
    lambda: {
        "time", "precipitation", "period"
    }.issubset(
        pd.read_parquet(
            LIVE / "63_hourly_weather.parquet"
        ).columns
    )
)

check(
    "Scientific adoption hold",
    lambda: json.loads(
        (REPORTS / "73_geoai_refinement_metadata.json")
        .read_text()
    ).get("operational_flood_model_approved") is False
)

for module in [
    "dashboard.maps",
    "dashboard.modules.overview",
    "dashboard.modules.live",
    "dashboard.modules.historical",
    "dashboard.modules.spatial",
    "dashboard.modules.ground"
]:

    check(
        f"Import {module}",
        lambda m=module: importlib.import_module(m)
    )

result = pd.DataFrame(checks)

result.to_csv(
    REPORTS / "98_dashboard_validation.csv",
    index=False
)

print(result.to_string(index=False))

failed = int(result.status.eq("FAIL").sum())

summary = {
    "checks": len(result),
    "passed": int(result.status.eq("PASS").sum()),
    "failed": failed,
    "status": (
        "PREFLIGHT_PASS"
        if failed == 0 else "PREFLIGHT_FAILED"
    ),
    "browser_testing_completed": False,
    "operational_flood_model_approved": False
}

(REPORTS / "98_dashboard_validation.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nVALIDATION SUMMARY")
print(json.dumps(summary, indent=2))

sys.exit(1 if failed else 0)
