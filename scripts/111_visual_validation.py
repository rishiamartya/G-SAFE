import sys
import json
import ast
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from dashboard.vision.engine import (
    available, validate_result, integrate,
    CATALOGUE, EVIDENCE, read_csv, REPORTS
)

from dashboard.vision.chat import visual_answer

from dashboard.modules import visual

checks = {}

checks["vision_model_available"] = available()

checks["catalogue_created"] = CATALOGUE.exists()

checks["dashboard_import"] = callable(
    visual.render
)

checks["invalid_severity_rejected"] = (
    validate_result({
        "floodwater": "visible",
        "severity_class": 99
    })["severity_class"] is None
)

checks["uncertain_scene_unassessable"] = (
    validate_result({
        "floodwater": "uncertain",
        "severity_class": 4
    })["severity_class"] is None
)

checks["chatbot_query_available"] = (
    visual_answer(
        "Show reviewed photographic evidence"
    ) is not None
)

tree = ast.parse(
    Path("app.py").read_text()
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

names = [k.value for k in pages.keys]

checks["visual_navigation"] = (
    names.count("Visual Flood Intelligence") == 1
)

summary = {
    "status": (
        "VISUAL_INTELLIGENCE_PREFLIGHT_PASS"
        if all(checks.values())
        else "VISUAL_INTELLIGENCE_PREFLIGHT_FAILED"
    ),
    "checks": checks,
    "passed": sum(checks.values()),
    "failed": sum(not v for v in checks.values()),
    "photographic_source_candidates":
        len(read_csv(CATALOGUE)),
    "dashboard_modules": len(names),
    **integrate(),
    "real_image_inference_test_completed": False,
    "browser_testing_completed": False,
    "synthetic_flood_data_created": False,
    "getty_images_downloaded": False,
    "scientific_adoption_hold_preserved": True
}

(REPORTS / "111_visual_metadata.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n" + "="*72)
print("STEP 108–111 | EXECUTION SUMMARY")
print("="*72)

print(json.dumps(summary, indent=2))

sys.exit(
    0 if all(checks.values()) else 1
)
