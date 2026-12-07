import ast
import shutil
from pathlib import Path

p = Path("app.py")
source = p.read_text()
tree = ast.parse(source)

target = next(
    (
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "PAGES"
            for t in node.targets
        )
        and isinstance(node.value, ast.Dict)
    ),
    None
)

if target is None:
    raise SystemExit("PAGES dictionary not found. Original preserved.")

names = [
    k.value for k in target.keys
    if isinstance(k, ast.Constant)
]

if "FloodWatch AI" not in names:

    target.keys.append(
        ast.Constant(value="FloodWatch AI")
    )

    target.values.append(
        ast.parse(
            '("✦", assistant)', mode="eval"
        ).body
    )

    lines = source.splitlines(keepends=True)

    replacement = ast.unparse(target)

    lines[target.lineno-1:target.end_lineno] = [
        "PAGES = " + replacement + "\n"
    ]

    source = "".join(lines)

if "from dashboard.modules import assistant" not in source:

    tree = ast.parse(source)

    page_node = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "PAGES"
            for t in node.targets
        )
    )

    lines = source.splitlines(keepends=True)

    lines.insert(
        page_node.lineno-1,
        "from dashboard.modules import assistant\n\n"
    )

    source = "".join(lines)

compile(source, str(p), "exec")

tree = ast.parse(source)

pages = next(
    node.value for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(t, ast.Name) and t.id == "PAGES"
        for t in node.targets
    )
)

names = [
    k.value for k in pages.keys
    if isinstance(k, ast.Constant)
]

assert names.count("FloodWatch AI") == 1
assert len(names) == 6, f"Unexpected page count: {len(names)}"

backup = Path("app.pre103A.py")

if not backup.exists():
    shutil.copy2(p, backup)

p.write_text(source)

from dashboard.modules import assistant

assert callable(assistant.render)

print("=" * 72)
print("STEP 103A | NAVIGATION CORRECTION")
print("=" * 72)

for i, name in enumerate(names, 1):
    print(f"PASS | {i}. {name}")

print("-" * 72)
print("Python syntax: PASS")
print("Assistant import: PASS")
print("Navigation entries:", len(names))
print("Original app backed up:", backup)
print("STATUS: AI_NAVIGATION_INTEGRATED")
print("=" * 72)
