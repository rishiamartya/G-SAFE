from pathlib import Path
import sys
import json
import time

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from config import REPORTS
from dashboard.assistant.engine import (
    CATALOGUE, load, answer, available, execute, MODEL
)

import pandas as pd

checks = []

def record(name, status, detail=""):
    checks.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"{status:5s} | {name} | {detail}", flush=True)


print("="*72)
print("STEP 101–103 | FLOODWATCH AI INTEGRATION")
print("="*72)

for name in CATALOGUE:
    try:
        df, path = load(name)
        record(
            f"Database: {name}",
            "PASS", f"{len(df):,} records"
        )
    except Exception as exc:
        record(f"Database: {name}", "WARN", exc)

tests = [
    ("Top 5 wards by relative flood susceptibility", "susceptibility", 5),
    ("Compare historical flood evidence in 2017 and 2026", "historical", 2),
    ("Latest 24-hour rainfall forecast", "weather", 12),
    ("Top 5 SHAP predictors", "shap", 5),
    ("Top 5 wards by road exposure", "exposure", 5),
    ("News reports from Anil Nagar", "news", None),
    ("Compare GeoAI model performance", "models", None),
    ("Historical flood evidence for Ward 10 in 2026", "historical_ward", 1)
]

for question, expected, count in tests:
    response = answer(question, use_llm=False)
    result = response["result"]

    n = len(result.get("data", []))

    passed = (
        result.get("dataset") == expected
        and n > 0
        and (count is None or n == count)
    )

    record(
        question,
        "PASS" if passed else "FAIL",
        result.get("error", f"{n} records")
    )

result = execute({"dataset": "../../config.py"})

record(
    "Reject arbitrary file access",
    "PASS" if "error" in result else "FAIL"
)

result = answer(
    "Is Ward 10 safe from flooding today?",
    use_llm=False
)

record(
    "Scientific safety gate",
    "PASS" if result["engine"] == "Scientific safety gate"
    else "FAIL"
)

online = available()

record(
    "Ollama connection",
    "PASS" if online else "WARN",
    MODEL
)

if online:
    started = time.monotonic()

    response = answer(
        "Top 3 SHAP predictors",
        use_llm=True
    )

    passed = (
        response["engine"] == "Local Ollama + Python"
        and response["result"].get("dataset") == "shap"
        and len(response["result"].get("data", [])) == 3
    )

    record(
        "Local LLM end-to-end query",
        "PASS" if passed else "WARN",
        f"{response['engine']} | "
        f"{time.monotonic()-started:.1f}s"
    )

    print("\nSAMPLE AI RESPONSE\n")
    print(response["text"])

try:
    from dashboard.modules import assistant
    record("Dashboard assistant import", "PASS")
except Exception as exc:
    record("Dashboard assistant import", "FAIL", exc)

failed = sum(c["status"] == "FAIL" for c in checks)

summary = {
    "status": (
        "AI_INTEGRATION_PREFLIGHT_PASS"
        if failed == 0 else "AI_INTEGRATION_PREFLIGHT_FAILED"
    ),
    "model": MODEL,
    "ollama_available": online,
    "checks": len(checks),
    "passed": sum(c["status"] == "PASS" for c in checks),
    "warnings": sum(c["status"] == "WARN" for c in checks),
    "failed": failed,
    "dashboard_modules_expected": 6,
    "paid_api_required": False,
    "arbitrary_code_execution": False,
    "synthetic_analytical_data_created": False,
    "browser_testing_completed": False,
    "operational_flood_model_approved": False,
    "scientific_adoption_hold_preserved": True
}

REPORTS.mkdir(parents=True, exist_ok=True)

pd.DataFrame(checks).to_csv(
    REPORTS / "103_ai_validation.csv",
    index=False
)

(REPORTS / "103_ai_validation.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n" + "="*72)
print("STEP 103 | EXECUTION SUMMARY")
print("="*72)
print(json.dumps(summary, indent=2))

sys.exit(1 if failed else 0)
