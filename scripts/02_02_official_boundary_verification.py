
import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin
from html.parser import HTMLParser

import requests
import geopandas as gpd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *

print("=" * 70)
print("FLOODWATCH GUWAHATI")
print("STEP 02_02 | OFFICIAL BOUNDARY VERIFICATION")
print("=" * 70)

official_dir = RAW / "official_boundaries"
official_dir.mkdir(parents=True, exist_ok=True)

audit_dir = PROCESSED / "boundary_audit"

sources = {
    "official_ward_map": {
        "page": (
            "https://gmc.assam.gov.in/latest/"
            "final-delimitation-of-60-wards-map-of-"
            "guwahati-municipal-corporation"
        ),
        "filename": "ward_map_23012022.pdf"
    },
    "official_delimitation": {
        "page": (
            "https://gmc.assam.gov.in/latest/"
            "final-delimitation-of-proposed-60-wards-"
            "of-guwahati-municipal-corporation"
        ),
        "filename": "final-draft-ward-gmc-updated1.pdf"
    }
}

session = requests.Session()

session.headers.update({
    "User-Agent": "Mozilla/5.0"
})

checks = []
downloads = []


def record(name, status, detail):
    checks.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {name}: {detail}", flush=True)


class LinkParser(HTMLParser):

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for key, value in attrs:
                if key == "href" and value:
                    self.links.append(value)


def valid_pdf(path):

    if not path.exists():
        return False

    if path.stat().st_size < 100:
        return False

    with path.open("rb") as file:
        return file.read(5) == b"%PDF-"


print("\n01 | OFFICIAL REFERENCE DOWNLOADS")

for name, source in tqdm(
    sources.items(),
    desc="Official documents",
    unit="document"
):

    destination = official_dir / source["filename"]

    metadata = {
        "name": name,
        "source_page": source["page"],
        "local_file": str(destination),
        "download_url": None,
        "status": "pending"
    }

    try:

        if valid_pdf(destination):

            metadata["status"] = "cached"

        else:

            response = session.get(
                source["page"],
                timeout=60
            )

            response.raise_for_status()

            parser = LinkParser()
            parser.feed(response.text)

            candidates = [
                urljoin(response.url, link)
                for link in parser.links
                if source["filename"].lower()
                in link.lower()
            ]

            if not candidates:
                raise RuntimeError(
                    "Expected official PDF link not found"
                )

            url = candidates[0]

            metadata["download_url"] = url

            temporary = destination.with_suffix(".part")

            with session.get(
                url,
                stream=True,
                timeout=(30, 120)
            ) as result:

                result.raise_for_status()

                total = int(
                    result.headers.get("Content-Length", 0)
                )

                with temporary.open("wb") as file:

                    with tqdm(
                        total=total or None,
                        unit="B",
                        unit_scale=True,
                        desc=source["filename"],
                        leave=False
                    ) as progress:

                        for chunk in result.iter_content(
                            chunk_size=65536
                        ):
                            if chunk:
                                file.write(chunk)
                                progress.update(len(chunk))

            if not valid_pdf(temporary):
                temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    "Downloaded content is not a valid PDF"
                )

            temporary.replace(destination)

            metadata["status"] = "downloaded"

        metadata["bytes"] = destination.stat().st_size

        metadata["sha256"] = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()

        record(
            name,
            "PASS",
            f"{metadata['status']} | "
            f"{metadata['bytes']:,} bytes"
        )

    except Exception as error:

        metadata["status"] = "unavailable"
        metadata["error"] = str(error)

        record(name, "WARNING", error)

    downloads.append(metadata)


print("\n02 | LOAD AUDITED BOUNDARIES")

wards = gpd.read_file(
    audit_dir / "guwahati_wards_audit.geojson"
).to_crs(CRS_PROJECTED)

municipal = gpd.read_file(
    audit_dir / "guwahati_boundary_audit.geojson"
).to_crs(CRS_PROJECTED)

extended = gpd.read_file(
    audit_dir / "guwahati_extended_aoi_audit.geojson"
).to_crs(CRS_PROJECTED)

for name, frame in {
    "Wards": wards,
    "Municipal boundary": municipal,
    "Extended AOI": extended
}.items():

    valid = (
        frame.geometry.notna()
        & ~frame.geometry.is_empty
        & frame.geometry.is_valid
        & frame.geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]
        )
    )

    record(
        name,
        "PASS" if valid.all() else "FAIL",
        f"{valid.sum()}/{len(frame)} valid geometries"
    )


print("\n03 | WARD NUMBER VERIFICATION")

ward_numbers = wards["sourcewardcode"].astype(float)

integer_numbers = bool(
    (ward_numbers % 1 == 0).all()
)

actual_numbers = set(
    ward_numbers.astype(int)
)

expected_numbers = set(range(1, 61))

missing = sorted(
    expected_numbers - actual_numbers
)

unexpected = sorted(
    actual_numbers - expected_numbers
)

record(
    "Ward numbering 1–60",
    "PASS" if (
        integer_numbers
        and actual_numbers == expected_numbers
        and len(wards) == 60
    ) else "FAIL",
    f"Missing: {missing} | Unexpected: {unexpected}"
)

record(
    "Unique LGD identifiers",
    "PASS" if (
        wards["ward_lgd_code"].nunique() == 60
        and wards["ward_lgd_code"].notna().all()
    ) else "FAIL",
    wards["ward_lgd_code"].nunique()
)

wards["ward_number"] = ward_numbers.astype(int)

wards = wards.sort_values(
    "ward_number"
).reset_index(drop=True)

wards["area_km2"] = wards.geometry.area / 1e6


print("\n04 | SPATIAL CONSISTENCY")

ward_union = wards.geometry.union_all()

municipal_union = municipal.geometry.union_all()

extended_union = extended.geometry.union_all()

municipal_difference = (
    ward_union.symmetric_difference(
        municipal_union
    ).area / 1e6
)

buffer_difference = (
    ward_union.buffer(AOI_BUFFER_M)
    .symmetric_difference(extended_union)
    .area / 1e6
)

record(
    "Municipal boundary consistency",
    "PASS" if municipal_difference <= 0.0001 else "FAIL",
    f"{municipal_difference:.10f} km2"
)

record(
    "Extended buffer consistency",
    "PASS" if buffer_difference <= 0.0001 else "FAIL",
    f"{buffer_difference:.10f} km2"
)

record(
    "Municipal area",
    "INFO",
    f"{ward_union.area / 1e6:.6f} km2"
)

record(
    "Extended area",
    "INFO",
    f"{extended_union.area / 1e6:.6f} km2"
)


print("\n05 | BOUNDARY ADOPTION")

failed = sum(
    c["status"] == "FAIL" for c in checks
)

warnings = sum(
    c["status"] == "WARNING" for c in checks
)

passed = sum(
    c["status"] == "PASS" for c in checks
)

working_dir = PROCESSED / "working_boundaries"

working_files = {}

if failed == 0:

    working_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    datasets = {
        "guwahati_wards.geojson": wards,
        "guwahati_boundary.geojson": municipal,
        "guwahati_extended_aoi.geojson": extended
    }

    for filename, frame in datasets.items():

        destination = working_dir / filename

        frame.to_crs(
            CRS_GEOGRAPHIC
        ).to_file(
            destination,
            driver="GeoJSON"
        )

        working_files[filename] = str(destination)

        print(f"[SAVED] {destination}")

    wards.drop(
        columns="geometry"
    ).to_csv(
        REPORTS / "02_02_verified_ward_inventory.csv",
        index=False
    )

    adoption = "PROVISIONALLY_ADOPTED"

else:

    adoption = "HOLD"


print("\n06 | SAVE VERIFICATION REPORT")

report = {
    "project": PROJECT_NAME,
    "step": "02_02",
    "timestamp": datetime.now().astimezone().isoformat(),
    "boundary_source": "BharatAtlas / OpenCity",
    "boundary_year": 2022,
    "official_reference_documents": downloads,
    "official_reference_documents_available": sum(
        item["status"] in ["cached", "downloaded"]
        for item in downloads
    ),
    "ward_count": len(wards),
    "municipal_area_km2": ward_union.area / 1e6,
    "extended_area_km2": extended_union.area / 1e6,
    "buffer_m": AOI_BUFFER_M,
    "geometry_checks_passed": failed == 0,
    "official_coordinate_match_verified": False,
    "newer_boundary_availability_verified": False,
    "boundary_adoption": adoption,
    "original_files_preserved": True,
    "working_files": working_files,
    "passed": passed,
    "failed": failed,
    "warnings": warnings,
    "checks": checks
}

report_path = (
    REPORTS / "02_02_official_boundary_verification.json"
)

report_path.write_text(
    json.dumps(report, indent=4, default=str),
    encoding="utf-8"
)

print("=" * 70)
print(f"Wards          : {len(wards)}")
print(f"Passed checks  : {passed}")
print(f"Failed checks  : {failed}")
print(f"Warnings       : {warnings}")
print(f"Adoption       : {adoption}")
print(f"Report         : {report_path}")
print("Official coordinate verification remains pending.")
print("Original boundary files preserved.")
print("=" * 70)

sys.exit(1 if failed else 0)
