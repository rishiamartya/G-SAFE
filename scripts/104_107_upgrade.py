from pathlib import Path
from datetime import datetime
import ast
import shutil
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BACKUP = ROOT / "backups" / datetime.now().strftime(
    "104_107_%Y%m%d_%H%M%S"
)

FILES = [
    "app.py",
    "dashboard/maps.py",
    "dashboard/theme.py",
    "dashboard/premium.py",
    "dashboard/modules/live.py",
    "dashboard/modules/assistant.py",
    "dashboard/assistant/engine.py",
    "dashboard/modules/overview.py"
]

for name in FILES:
    source = ROOT / name

    if source.exists():
        destination = BACKUP / name
        destination.parent.mkdir(
            parents=True, exist_ok=True
        )
        shutil.copy2(source, destination)

print("PASS | Dashboard backup:", BACKUP)
