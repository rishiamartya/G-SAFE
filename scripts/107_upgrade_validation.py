from pathlib import Path
import sys
import json
import ast
import importlib

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import pandas as pd

from config import ROOT, REPORTS, HISTORICAL

from dashboard.assistant.advanced import (
    answer,
    normalise,
    contextual_question
)

from dashboard.quality import (
    weather_context,
    source_inventory
)

from dashboard.maps import read_layer

checks = []

def check(name, function):

    try:

        passed = bool(function())

        status = "PASS" if passed else "FAIL"
        detail = ""

    except Exception as exc:

        status = "FAIL"
        detail = str(exc)

    checks.append({
        "check": name,
        "status": status,
        "detail": detail
    })

    print(
        f"{status:5s} | {name} | {detail}",
        flush=True
    )


print("="*72)
print("STEP 104–107 | FINAL PRODUCT UPGRADE")
print("="*72)


def navigation_test():

    tree = ast.parse(
        (ROOT / "app.py").read_text()
    )

    pages = next(
        n.value for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name)
            and t.id == "PAGES"
            for t in n.targets
        )
    )

    names = [
        k.value for k in pages.keys
    ]

    return (
        len(names) == 6
        and len(set(names)) == 6
        and "FloodWatch AI" in names
    )


check(
    "Six unique dashboard modules",
    navigation_test
)

for module in [
    "dashboard.maps",
    "dashboard.quality",
    "dashboard.premium",
    "dashboard.theme",
    "dashboard.assistant.advanced",
    "dashboard.modules.assistant",
    "dashboard.modules.command"
]:

    check(
        f"Import {module}",
        lambda m=module: importlib.import_module(m)
    )


def raster_test():

    path = (
        HISTORICAL
        / "05_02_candidate_archive"
        / "05_02_annual_union_2026.tif"
    )

    arr, bounds = read_layer(path, 3)

    return (
        arr.ndim == 2
        and arr.size > 0
        and arr.shape[0] <= 1600
        and arr.shape[1] <= 1600
        and 26 < bounds[0][0] < 27
        and 91 < bounds[0][1] < 92
    )


check(
    "Web Mercator raster display",
    raster_test
)


def weather_test():

    df, _ = weather_context()

    if len(df) != 14:
        return False

    incomplete = df[
        ~df.complete_window
    ]

    return incomplete.rainfall_mm.isna().all()


check(
    "Exact rainfall windows and missing-data protection",
    weather_test
)

check(
    "Source retrieval inventory",
    lambda: len(source_inventory()) == 4
)


def ward_test():

    r = answer(
        "Compare wards 10 and 20 by exposure",
        use_llm=False
    )

    return {
        x["ward_number"]
        for x in r["result"].get("data", [])
    } == {10, 20}


check(
    "Multi-ward exposure comparison",
    ward_test
)


def historical_test():

    r = answer(
        "Compare historical flood evidence in 2017 and 2026",
        use_llm=False
    )

    return {
        x["year"]
        for x in r["result"].get("data", [])
    } == {2017, 2026}


check(
    "Historical year comparison",
    historical_test
)


def forecast_test():

    r = answer(
        "Latest 24-hour rainfall forecast",
        use_llm=False
    )

    rows = r["result"].get("data", [])

    return (
        len(rows) == 1
        and rows[0]["period"] == "forecast"
        and rows[0]["duration_hours"] == 24
    )


check(
    "Targeted rainfall forecast query",
    forecast_test
)

check(
    "Follow-up year interpretation",
    lambda: (
        "2026" in contextual_question(
            "What about 2026?",
            ["Historical flood evidence in 2017"]
        )
        and "2017" not in contextual_question(
            "What about 2026?",
            ["Historical flood evidence in 2017"]
        )
    )
)

check(
    "Scientific safety restriction",
    lambda: answer(
        "Is Ward 10 safe from flooding?",
        use_llm=False
    )["engine"] == "Scientific safety gate"
)

failed = sum(
    c["status"] == "FAIL"
    for c in checks
)

summary = {
    "status": (
        "PRODUCT_UPGRADE_PREFLIGHT_PASS"
        if failed == 0
        else "PRODUCT_UPGRADE_PREFLIGHT_FAILED"
    ),
    "checks": len(checks),
    "passed": len(checks)-failed,
    "failed": failed,
    "dashboard_modules": 6,
    "browser_testing_completed": False,
    "new_model_training": False,
    "synthetic_analytical_data_created": False,
    "operational_flood_model_approved": False,
    "scientific_adoption_hold_preserved": True
}

pd.DataFrame(checks).to_csv(
    REPORTS / "107_upgrade_validation.csv",
    index=False
)

(REPORTS / "107_upgrade_validation.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n" + "="*72)
print("STEP 107 | EXECUTION SUMMARY")
print("="*72)
print(json.dumps(summary, indent=2))

sys.exit(1 if failed else 0)
