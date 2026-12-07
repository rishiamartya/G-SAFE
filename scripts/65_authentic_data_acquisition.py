import sys
import json
import time
import re
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

import ee
import requests
import rasterio
import geopandas as gpd
import pandas as pd
import numpy as np

from tqdm import tqdm
from rasterio.merge import merge
from rasterio.mask import mask

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from config import *

DEST = RAW / "authentic_sources"
DEST.mkdir(parents=True, exist_ok=True)

session = requests.Session()

session.headers.update({
    "User-Agent": "FloodWatch-Guwahati-Research/1.0"
})

inventory = []

print("=" * 70)
print("FLOODWATCH GUWAHATI")
print("STEP 65 | AUTHENTIC SOURCE DATA ACQUISITION")
print("=" * 70)

ee.Initialize(project=GEE_PROJECT)

boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_extended_aoi.gpkg"
).to_crs("EPSG:4326")

bbox = boundary.total_bounds.tolist()

region = ee.Geometry.Rectangle(
    bbox, geodesic=False
)

YEARS = list(range(2017, 2027))


def record(dataset, status, detail, **kwargs):

    inventory.append({
        "dataset": dataset,
        "status": status,
        "detail": str(detail),
        **kwargs
    })

    print(f"[{status}] {dataset}: {detail}")

    pd.DataFrame(inventory).to_csv(
        REPORTS / "65_acquisition_inventory.csv",
        index=False
    )


def save_json(path, payload):

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    path.write_text(
        json.dumps(
            payload, indent=2, default=str
        )
    )


def request(url, params=None, timeout=90):

    response = session.get(
        url,
        params=params,
        timeout=(20, timeout)
    )

    response.raise_for_status()

    return response


def download(url, path, params=None,
             raster=False):

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    if path.exists() and path.stat().st_size:

        try:

            if raster:

                with rasterio.open(path) as src:
                    assert src.crs is not None
                    assert src.count > 0

            print(f"[CACHE] {path.name}")

            return path

        except Exception:
            path.unlink()

    temporary = path.with_suffix(
        path.suffix + ".part"
    )

    try:

        with session.get(
            url,
            params=params,
            stream=True,
            timeout=(30, 240)
        ) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if "text/html" in content_type:

                raise ValueError(
                    "HTML page received instead "
                    "of dataset"
                )

            total = int(
                response.headers.get(
                    "content-length", 0
                )
            )

            with temporary.open("wb") as f:

                with tqdm(
                    total=total or None,
                    unit="B",
                    unit_scale=True,
                    desc=path.name,
                    leave=False
                ) as progress:

                    for chunk in response.iter_content(
                        chunk_size=1024 * 256
                    ):

                        if chunk:

                            f.write(chunk)

                            progress.update(
                                len(chunk)
                            )

        if raster:

            with rasterio.open(
                temporary
            ) as src:

                assert src.crs is not None
                assert src.count > 0

                assert src.width > 0
                assert src.height > 0

        temporary.replace(path)

        return path

    except Exception:

        temporary.unlink(missing_ok=True)

        raise


def raster_metadata(path):

    with rasterio.open(path) as src:

        return {
            "path": str(path),
            "crs": str(src.crs),
            "resolution": list(src.res),
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "nodata": src.nodata,
            "band_descriptions":
                list(src.descriptions),
            "bounds": list(src.bounds),
            "size_bytes":
                path.stat().st_size
        }


# =====================================================
# 1. PERSIANN-CDR RAINFALL
# =====================================================

print("\n01 | PERSIANN-CDR RAINFALL")

rain_dir = DEST / "persiann_cdr"
rain_dir.mkdir(exist_ok=True)

try:

    collection = ee.ImageCollection(
        "NOAA/PERSIANN-CDR"
    ).select("precipitation")

    projection = (
        ee.Image(collection.first())
        .projection()
        .getInfo()
    )

    save_json(
        rain_dir / "source_metadata.json",
        {
            "asset": "NOAA/PERSIANN-CDR",
            "product": "PERSIANN-CDR",
            "units": "mm/day",
            "native_projection": projection,
            "direct_station_observations": False,
            "exact_equivalence_to_paper_product":
                "Requires product-version verification",
            "source_url":
                "https://developers.google.com/"
                "earth-engine/datasets/catalog/"
                "NOAA_PERSIANN-CDR"
        }
    )

    for year in tqdm(
        YEARS, desc="PERSIANN years"
    ):

        try:

            start = f"{year}-01-01"
            end = f"{year+1}-01-01"

            annual = collection.filterDate(
                start, end
            )

            count = annual.size().getInfo()

            expected = len(pd.date_range(
                start,
                end,
                inclusive="left",
                freq="D"
            ))

            if count == 0:

                record(
                    f"PERSIANN {year}",
                    "UNAVAILABLE",
                    "No published images"
                )

                continue

            monsoon = annual.filterDate(
                f"{year}-06-01",
                f"{year}-10-01"
            )

            monsoon_count = (
                monsoon.size().getInfo()
            )

            mean_series = annual.map(
                lambda image: image.set(
                    "region_mean",
                    image.reduceRegion(
                        reducer=ee.Reducer.mean(),
                        geometry=region,
                        crs=projection["crs"],
                        crsTransform=projection[
                            "transform"
                        ],
                        maxPixels=int(1e6)
                    ).get("precipitation")
                )
            )

            dates = mean_series.aggregate_array(
                "system:time_start"
            ).getInfo()

            values = mean_series.aggregate_array(
                "region_mean"
            ).getInfo()

            if len(dates) != len(values):

                raise ValueError(
                    "Missing daily rainfall values"
                )

            df = pd.DataFrame({
                "date_utc": pd.to_datetime(
                    dates, unit="ms", utc=True
                ),
                "regional_mean_rainfall_mm":
                    values
            })

            df = df.sort_values("date_utc")

            assert not df.date_utc.duplicated().any()

            assert df[
                "regional_mean_rainfall_mm"
            ].notna().all()

            assert (
                df.regional_mean_rainfall_mm >= 0
            ).all()

            df.to_csv(
                rain_dir /
                f"persiann_daily_{year}.csv",
                index=False
            )

            images = [
                annual.sum().rename(
                    "available_period_rainfall_mm"
                ),
                annual.max().rename(
                    "maximum_daily_rainfall_mm"
                ),
                annual.count().rename(
                    "available_daily_count"
                )
            ]

            if monsoon_count > 0:

                images.extend([
                    monsoon.sum().rename(
                        "monsoon_rainfall_mm"
                    ),
                    monsoon.count().rename(
                        "monsoon_daily_count"
                    )
                ])

            image = ee.Image.cat(
                images
            ).toFloat()

            path = rain_dir / (
                f"persiann_{year}.tif"
            )

            if not path.exists():

                url = image.getDownloadURL({
                    "region": region,
                    "crs": projection["crs"],
                    "crs_transform":
                        projection["transform"],
                    "format": "GEO_TIFF"
                })

                download(
                    url, path, raster=True
                )

            status = (
                "ACQUIRED"
                if count == expected
                else "PARTIAL_PERIOD"
            )

            record(
                f"PERSIANN {year}",
                status,
                f"{count}/{expected} days; "
                f"monsoon {monsoon_count}/122",
                source="NOAA PERSIANN-CDR",
                path=str(path),
                observed_days=count,
                expected_days=expected,
                monsoon_days=monsoon_count
            )

        except Exception as error:

            record(
                f"PERSIANN {year}",
                "FAILED",
                error
            )

except Exception as error:

    record(
        "PERSIANN collection",
        "FAILED",
        error
    )


# =====================================================
# 2. ESRI SENTINEL-2 ANNUAL LAND COVER
# =====================================================

print("\n02 | ESRI SENTINEL-2 LAND COVER")

lulc_dir = DEST / "esri_lulc"
lulc_dir.mkdir(exist_ok=True)

stac = (
    "https://planetarycomputer.microsoft.com"
    "/api/stac/v1"
)

collection_id = "io-lulc-9-class"

try:

    catalog = request(
        f"{stac}/collections/{collection_id}"
    ).json()

    save_json(
        lulc_dir / "collection_metadata.json",
        catalog
    )

    for year in tqdm(
        YEARS, desc="ESRI land cover years"
    ):

        try:

            response = session.post(
                f"{stac}/search",
                json={
                    "collections": [
                        collection_id
                    ],
                    "bbox": bbox,
                    "datetime":
                        f"{year}-01-01T00:00:00Z/"
                        f"{year}-12-31T23:59:59Z",
                    "limit": 100
                },
                timeout=90
            )

            response.raise_for_status()

            items = response.json().get(
                "features", []
            )

            if not items:

                record(
                    f"ESRI LULC {year}",
                    "UNAVAILABLE",
                    "No published STAC items"
                )

                continue

            save_json(
                lulc_dir /
                f"items_{year}.json",
                items
            )

            output = lulc_dir / (
                f"esri_lulc_{year}.tif"
            )

            if output.exists():

                raster_metadata(output)

                record(
                    f"ESRI LULC {year}",
                    "ACQUIRED",
                    "Cached native-resolution raster",
                    path=str(output)
                )

                continue

            import planetary_computer

            sources = []

            try:

                for item in items:

                    assets = item["assets"]

                    asset = assets.get("data")

                    if not asset:

                        raise ValueError(
                            "Data asset not found"
                        )

                    signed = (
                        planetary_computer.sign(
                            asset["href"]
                        )
                    )

                    sources.append(
                        rasterio.open(signed)
                    )

                target_crs = sources[0].crs

                assert all(
                    s.crs == target_crs
                    for s in sources
                )

                local = boundary.to_crs(
                    target_crs
                )

                mosaic, affine = merge(
                    sources,
                    bounds=local.total_bounds,
                    res=sources[0].res,
                    nodata=sources[0].nodata,
                    target_aligned_pixels=True
                )

                profile = (
                    sources[0].profile.copy()
                )

                profile.update(
                    driver="GTiff",
                    height=mosaic.shape[1],
                    width=mosaic.shape[2],
                    transform=affine,
                    count=mosaic.shape[0],
                    compress="deflate",
                    tiled=False
                )

                with rasterio.open(
                    output, "w", **profile
                ) as dst:

                    dst.write(mosaic)

            finally:

                for src in sources:
                    src.close()

            record(
                f"ESRI LULC {year}",
                "ACQUIRED",
                f"{len(items)} published tiles",
                source="ESRI / Impact Observatory",
                path=str(output)
            )

        except Exception as error:

            record(
                f"ESRI LULC {year}",
                "FAILED",
                error
            )

except Exception as error:

    record(
        "ESRI STAC collection",
        "FAILED",
        error
    )


# =====================================================
# 3. NRSC / ISRO HISTORICAL FLOOD COVERAGES
# =====================================================

print("\n03 | NRSC HISTORICAL FLOOD INVENTORY")

flood_dir = DEST / "nrsc_flood"
flood_dir.mkdir(exist_ok=True)

service = (
    "https://bhuvan-gp1.nrsc.gov.in/bhuvan"
)

try:

    response = request(
        f"{service}/wcs",
        {
            "service": "WCS",
            "request": "GetCapabilities",
            "version": "1.0.0"
        },
        timeout=120
    )

    (flood_dir / "wcs_capabilities.xml").write_bytes(
        response.content
    )

    root = ET.fromstring(response.content)

    coverage_names = []

    for element in root.iter():

        tag = element.tag.split("}")[-1]

        if tag not in [
            "name", "CoverageId", "Identifier"
        ]:

            continue

        value = (element.text or "").strip()

        match = re.search(
            r"(?:^|:)as_(20\d{2})_",
            value.lower()
        )

        if match and int(
            match.group(1)
        ) in YEARS:

            coverage_names.append(value)

    coverage_names = sorted(
        set(coverage_names)
    )

    pd.DataFrame({
        "coverage": coverage_names
    }).to_csv(
        flood_dir / "available_coverages.csv",
        index=False
    )

    record(
        "NRSC flood catalog",
        "CATALOG_DISCOVERED"
        if coverage_names else "UNAVAILABLE",
        f"{len(coverage_names)} Assam coverages",
        source=service
    )

    for coverage in tqdm(
        coverage_names,
        desc="Official flood raster subsets"
    ):

        filename = coverage.replace(
            ":", "_"
        )

        try:

            description = request(
                f"{service}/wcs",
                {
                    "service": "WCS",
                    "version": "1.0.0",
                    "request": "DescribeCoverage",
                    "coverage": coverage
                }
            )

            desc_path = flood_dir / (
                f"{filename}_description.xml"
            )

            desc_path.write_bytes(
                description.content
            )

            root_desc = ET.fromstring(
                description.content
            )

            if "exception" in (
                root_desc.tag.lower()
            ):

                raise ValueError(
                    "Coverage description rejected"
                )

            output = flood_dir / (
                f"{filename}.tif"
            )

            download(
                f"{service}/wcs",
                output,
                params={
                    "service": "WCS",
                    "version": "1.0.0",
                    "request": "GetCoverage",
                    "coverage": coverage,
                    "crs": "EPSG:4326",
                    "response_crs": "EPSG:4326",
                    "bbox": ",".join(
                        map(str, bbox)
                    ),
                    "resx": 0.0003,
                    "resy": 0.0003,
                    "format": "GeoTIFF"
                },
                raster=True
            )

            record(
                coverage,
                "ACQUIRED_REVIEW_REQUIRED",
                "Official raster subset; "
                "class semantics and coverage "
                "require verification",
                source="NRSC / ISRO",
                path=str(output)
            )

        except Exception as error:

            record(
                coverage,
                "FAILED",
                error
            )

        time.sleep(2)

except Exception as error:

    record(
        "NRSC WCS",
        "ACCESS_UNRESOLVED",
        error
    )


# =====================================================
# 4. OFFICIAL SOURCE ACCESS DISCOVERY
# =====================================================

print("\n04 | OFFICIAL SOURCE ACCESS AUDIT")

portals = [
    (
        "GSI Lithology",
        "https://bhukosh.gsi.gov.in/",
        "GSI 1:50,000 lithology"
    ),
    (
        "GSI Geomorphology",
        "https://bhukosh.gsi.gov.in/",
        "GSI 1:250,000 geomorphology"
    ),
    (
        "ISRO CartoDEM V3",
        "https://bhuvan.nrsc.gov.in/",
        "Original CartoDEM V3 30m"
    ),
    (
        "ASSAC Waterbodies",
        "https://assac.assam.gov.in/",
        "Official waterbody polygons"
    ),
    (
        "FAO UNESCO Soil",
        "https://www.fao.org/",
        "Digital Soil Map of the World"
    ),
    (
        "IMD Observed Rainfall",
        "https://mausam.imd.gov.in/",
        "Station rainfall observations"
    ),
    (
        "CWC Gauge Water Levels",
        "https://indiawris.gov.in/",
        "Observed river water level"
    ),
    (
        "CWC Observed Discharge",
        "https://indiawris.gov.in/",
        "Observed river discharge"
    ),
    (
        "National Water Data Portal",
        "https://nwdp.nwic.gov.in/",
        "Published hydrometeorological data"
    ),
    (
        "ASDMA Historical Flood Reports",
        "https://asdma.assam.gov.in/",
        "Historical flood observations"
    )
]

portal_dir = DEST / "official_portals"
portal_dir.mkdir(exist_ok=True)

visited = {}

for name, url, required in tqdm(
    portals, desc="Official sources"
):

    try:

        if url in visited:

            result = visited[url]

        else:

            response = request(
                url, timeout=25
            )

            result = {
                "http_status":
                    response.status_code,
                "resolved_url": response.url,
                "content_type":
                    response.headers.get(
                        "Content-Type"
                    )
            }

            visited[url] = result

        record(
            name,
            "PORTAL_ONLY",
            "Portal reached; actual dataset "
            "not acquired",
            source=url,
            required_product=required,
            **result
        )

    except Exception as error:

        record(
            name,
            "ACCESS_UNRESOLVED",
            error,
            source=url,
            required_product=required
        )


# =====================================================
# 5. FILE PROVENANCE AND INTEGRITY
# =====================================================

print("\n05 | DOWNLOADED FILE INTEGRITY")

files = []

for path in tqdm(
    sorted(DEST.rglob("*")),
    desc="Source file verification"
):

    if not path.is_file():
        continue

    if path.suffix == ".part":
        continue

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    row = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest()
    }

    if path.suffix.lower() in [
        ".tif", ".tiff"
    ]:

        try:

            row.update(
                raster_metadata(path)
            )

            row["file_integrity"] = "PASS"

        except Exception as error:

            row["file_integrity"] = "FAIL"
            row["error"] = str(error)

    else:

        row["file_integrity"] = (
            "EXISTS_NOT_CONTENT_VALIDATED"
        )

    files.append(row)

pd.DataFrame(files).to_csv(
    REPORTS / "65_source_file_manifest.csv",
    index=False
)


# =====================================================
# 6. FINAL ACQUISITION GATE
# =====================================================

report = pd.DataFrame(inventory)

report.to_csv(
    REPORTS / "65_acquisition_inventory.csv",
    index=False
)

counts = report.status.value_counts().to_dict()

unresolved = report[
    report.status.isin([
        "FAILED",
        "UNAVAILABLE",
        "PORTAL_ONLY",
        "ACCESS_UNRESOLVED",
        "PARTIAL_PERIOD"
    ])
]

unresolved.to_csv(
    REPORTS / "65_unresolved_sources.csv",
    index=False
)

metadata = {
    "step": 65,
    "timestamp": datetime.now(
        timezone.utc
    ).isoformat(),
    "status_counts": counts,
    "files_in_manifest": len(files),
    "synthetic_data_created": False,
    "missing_data_imputed": False,
    "existing_datasets_overwritten": False,
    "independent_flood_validation_completed":
        False,
    "geoai_modelling_authorised": False,
    "original_sources_fully_acquired": False,
    "status": "SOURCE_REVIEW_REQUIRED"
}

save_json(
    REPORTS / "65_acquisition_metadata.json",
    metadata
)

print("\n" + "=" * 70)
print("STEP 65 | AUTHENTIC DATA ACQUISITION")

for status, count in counts.items():

    print(f"{status:32s}: {count}")

print(f"Files in manifest: {len(files)}")
print("Synthetic data created: NO")
print("GeoAI modelling authorised: NO")
print("Status: SOURCE_REVIEW_REQUIRED")
print("Outputs:", DEST)
print("=" * 70)

print("\nUNRESOLVED SOURCES")

print(
    unresolved[
        ["dataset", "status", "detail"]
    ].to_string(index=False)
)

