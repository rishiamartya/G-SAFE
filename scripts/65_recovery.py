import sys
import json
import traceback
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
import planetary_computer

from rasterio.merge import merge
from rasterio.io import MemoryFile
from tqdm import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from config import *

DEST = RAW / "authentic_sources"
LULC = DEST / "esri_lulc"
FLOOD = DEST / "nrsc_flood"

boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_extended_aoi.gpkg"
).to_crs("EPSG:4326")

bbox = boundary.total_bounds.tolist()

session = requests.Session()

print("=" * 70)
print("STEP 65 | TARGETED ACQUISITION RECOVERY")
print("=" * 70)

results = []

# ==========================================
# 1. ESRI LAND COVER RECOVERY
# ==========================================

print("\n01 | ESRI LAND COVER RECOVERY")

for year in tqdm(
    range(2017, 2027),
    desc="ESRI annual maps"
):

    catalog = LULC / f"items_{year}.json"

    if not catalog.exists():

        print(f"[UNAVAILABLE] {year}: No cached items")

        continue

    output = LULC / f"esri_lulc_{year}.tif"

    sources = []

    try:

        if output.exists():

            with rasterio.open(output) as src:
                assert src.crs is not None
                assert src.count == 1

            print(f"[CACHE] {year}")

            continue

        items = json.loads(
            catalog.read_text()
        )

        for item in items:

            href = item["assets"]["data"]["href"]

            signed = planetary_computer.sign(
                href
            )

            sources.append(
                rasterio.open(signed)
            )

        assert sources, "No raster sources"

        target_crs = sources[0].crs

        assert all(
            src.crs == target_crs
            for src in sources
        ), "Mixed source CRS"

        local = boundary.to_crs(target_crs)

        bounds = tuple(
            float(v)
            for v in local.total_bounds
        )

        resolution = tuple(
            float(v)
            for v in sources[0].res
        )

        mosaic, affine = merge(
            sources,
            bounds=bounds,
            res=resolution,
            nodata=sources[0].nodata,
            target_aligned_pixels=True
        )

        profile = sources[0].profile.copy()

        profile.update(
            driver="GTiff",
            height=mosaic.shape[1],
            width=mosaic.shape[2],
            transform=affine,
            count=mosaic.shape[0],
            compress="deflate",
            tiled=False
        )

        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)

        temporary = output.with_suffix(
            ".tmp.tif"
        )

        with rasterio.open(
            temporary, "w", **profile
        ) as dst:

            dst.write(mosaic)

        with rasterio.open(temporary) as src:

            values = src.read(1, masked=True)
            classes = np.unique(
                values.compressed()
            ).tolist()

            assert classes, "Empty raster"

            coverage = float(
                100 * values.count() / values.size
            )

            assert coverage > 0

            print(
                f"[ACQUIRED] {year}: "
                f"{src.width} x {src.height}; "
                f"coverage={coverage:.2f}%; "
                f"classes={classes}"
            )

        temporary.replace(output)

        results.append({
            "dataset": f"ESRI {year}",
            "status": "ACQUIRED_REVIEW_REQUIRED",
            "coverage_pct": coverage,
            "classes": str(classes),
            "path": str(output)
        })

    except Exception as error:

        print(f"[FAILED] {year}: {error}")

        traceback.print_exc(limit=4)

        results.append({
            "dataset": f"ESRI {year}",
            "status": "FAILED",
            "detail": str(error)
        })

    finally:

        for src in sources:
            src.close()


# ==========================================
# 2. NRSC COVERAGE FORMAT DIAGNOSTICS
# ==========================================

print("\n02 | NRSC SERVICE DIAGNOSTICS")

service = (
    "https://bhuvan-gp1.nrsc.gov.in/bhuvan/wcs"
)

diagnostics = FLOOD / "diagnostics"
diagnostics.mkdir(exist_ok=True)

capabilities = FLOOD / "wcs_capabilities.xml"

if capabilities.exists():

    root = ET.fromstring(
        capabilities.read_bytes()
    )

    formats = sorted({
        (element.text or "").strip()
        for element in root.iter()
        if element.tag.split("}")[-1].lower()
        in ["formats", "format", "supportedformat"]
        and (element.text or "").strip()
    })

    print("Advertised formats:", formats)

    print("\nAvailable coverage metadata:")

    catalog = pd.read_csv(
        FLOOD / "available_coverages.csv"
    )

    print(
        catalog.head(10).to_string(index=False)
    )

    tests = [
        "flood:AS_2025_07_04_10",
        "flood:as_2017_03_06"
    ]

    available = set(
        catalog.coverage.astype(str)
    )

    tests = [
        name for name in tests
        if name in available
    ]

    for coverage in tests:

        print(f"\nTesting {coverage}")

        try:

            response = session.get(
                service,
                params={
                    "service": "WCS",
                    "version": "1.0.0",
                    "request": "DescribeCoverage",
                    "coverage": coverage
                },
                timeout=(15, 30)
            )

            response.raise_for_status()

            name = coverage.replace(":", "_")

            (diagnostics /
             f"{name}_description.xml"
            ).write_bytes(response.content)

            root_desc = ET.fromstring(
                response.content
            )

            if "exception" in root_desc.tag.lower():

                print("[REVIEW] Service exception")

                continue

            supported = sorted({
                (element.text or "").strip()
                for element in root_desc.iter()
                if element.tag.split("}")[-1].lower()
                in ["formats", "format",
                    "supportedformat"]
                and (element.text or "").strip()
            })

            print("Coverage formats:", supported)

            for element in root_desc.iter():

                tag = element.tag.split("}")[-1]

                if tag in [
                    "lonLatEnvelope",
                    "Envelope",
                    "supportedFormats",
                    "supportedCRSs",
                    "rangeSet"
                ]:

                    print(
                        ET.tostring(
                            element,
                            encoding="unicode"
                        )[:1800]
                    )

            candidates = [
                fmt for fmt in supported
                if "tiff" in fmt.lower()
                or "geotiff" in fmt.lower()
            ]

            if not candidates:

                print(
                    "[REVIEW] No advertised "
                    "TIFF format identified"
                )

                continue

            for i, fmt in enumerate(
                candidates[:2]
            ):

                try:

                    response = session.get(
                        service,
                        params={
                            "service": "WCS",
                            "version": "1.0.0",
                            "request": "GetCoverage",
                            "coverage": coverage,
                            "crs": "EPSG:4326",
                            "response_crs":
                                "EPSG:4326",
                            "bbox": ",".join(
                                map(str, bbox)
                            ),
                            "width": 500,
                            "height": 500,
                            "format": fmt
                        },
                        timeout=(15, 45)
                    )

                    response.raise_for_status()

                    payload = response.content

                    raw = diagnostics / (
                        f"{name}_test_{i}.bin"
                    )

                    raw.write_bytes(payload)

                    print(
                        f"Format={fmt}; "
                        f"bytes={len(payload)}; "
                        f"type={response.headers.get('Content-Type')}"
                    )

                    print(
                        "File signature:",
                        payload[:16].hex()
                    )

                    with MemoryFile(payload) as mem:

                        with mem.open() as src:

                            arr = src.read(
                                1, masked=True
                            )

                            print(
                                "[READABLE]",
                                src.crs,
                                src.shape,
                                src.bounds,
                                "valid pixels:",
                                arr.count()
                            )

                            print(
                                "Values:",
                                np.unique(
                                    arr.compressed()
                                )[:30].tolist()
                            )

                            print(
                                "Band metadata:",
                                src.tags(1)
                            )

                    results.append({
                        "dataset": coverage,
                        "format": fmt,
                        "status":
                            "READABLE_REVIEW_REQUIRED"
                    })

                except Exception as error:

                    print(
                        f"[FORMAT FAILED] "
                        f"{fmt}: {error}"
                    )

        except Exception as error:

            print(f"[FAILED] {coverage}: {error}")


# ==========================================
# 3. PRESERVE AND AUDIT RAINFALL ARCHIVE
# ==========================================

print("\n03 | PERSIANN CACHE VERIFICATION")

for path in sorted(
    (DEST / "persiann_cdr").glob(
        "persiann_daily_*.csv"
    )
):

    df = pd.read_csv(path)

    dates = pd.to_datetime(
        df.date_utc, utc=True
    )

    year = int(path.stem.split("_")[-1])

    expected = pd.date_range(
        f"{year}-01-01",
        f"{year+1}-01-01",
        inclusive="left",
        freq="D",
        tz="UTC"
    )

    missing = expected.difference(
        dates.dt.normalize()
    )

    print(
        f"{year}: {len(df)} records; "
        f"{len(missing)} missing days"
    )

    if len(missing) <= 5 and len(missing):

        print(
            "Missing dates:",
            missing.strftime(
                "%Y-%m-%d"
            ).tolist()
        )

    results.append({
        "dataset": f"PERSIANN {year}",
        "status": "CACHE_PRESERVED",
        "records": len(df),
        "missing_days": len(missing)
    })

pd.DataFrame(results).to_csv(
    REPORTS / "65_recovery_inventory.csv",
    index=False
)

print("\n" + "=" * 70)
print("STEP 65 RECOVERY COMPLETE")
print("Existing rainfall preserved: YES")
print("Synthetic data created: NO")
print("Bulk NRSC download attempted: NO")
print("GeoAI modelling authorised: NO")
print("=" * 70)
