import sys
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
import pandas as pd
import geopandas as gpd

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RAW, PROCESSED, REPORTS

DEST = RAW / "authentic_sources/geology"
DEST.mkdir(parents=True, exist_ok=True)

boundary = gpd.read_file(
    PROCESSED /
    "working_boundaries/guwahati_extended_aoi.gpkg"
).to_crs(4326)

boundary.geometry = boundary.geometry.make_valid()

bbox = boundary.total_bounds.tolist()

BASE = "https://bhuvan-vec2.nrsc.gov.in/bhuvan"

LAYERS = {
    "geomorphology": "geomorphology:AS_GM50K_0506",
    "lithology": "organization:LITHOLOG",
    "soil_texture": "soil:SOIL_TEX_250K",
    "waterbodies": "forest:GIM_waterbodies",
    "lineaments": "lineament:AS_LN50K_0506"
}

session = requests.Session()

results = []

print("=" * 70)
print("STEP 65 | AUTHENTIC GEOLOGICAL VECTOR ACQUISITION")
print("=" * 70)

# Discover WFS service

service = None
available = set()

for endpoint in [f"{BASE}/wfs", f"{BASE}/ows"]:

    try:

        r = session.get(
            endpoint,
            params={
                "service": "WFS",
                "request": "GetCapabilities",
                "version": "1.0.0"
            },
            timeout=(15, 45)
        )

        r.raise_for_status()

        root = ET.fromstring(r.content)

        if "capabilities" not in root.tag.lower():
            raise ValueError("Not WFS capabilities")

        for element in root.iter():

            if element.tag.split("}")[-1] == "FeatureType":

                for child in element:

                    if child.tag.split("}")[-1] == "Name":
                        available.add(child.text)

        service = endpoint

        (DEST / "wfs_capabilities.xml").write_bytes(
            r.content
        )

        print("[PASS] WFS endpoint:", service)
        print("Published feature types:", len(available))

        break

    except Exception as e:

        print("[UNAVAILABLE]", endpoint, e)

# Acquire published vector features

for name, layer in tqdm(
    LAYERS.items(), desc="Geological datasets"
):

    print("\nDATASET:", name)
    print("LAYER:", layer)

    try:

        if service is None:
            raise ValueError("Public WFS unavailable")

        if layer not in available:
            raise ValueError("Layer not advertised through WFS")

        raw = DEST / f"{name}_original.geojson"
        output = DEST / f"{name}_guwahati.gpkg"

        if not raw.exists():

            schema = session.get(
                service,
                params={
                    "service": "WFS",
                    "version": "1.0.0",
                    "request": "DescribeFeatureType",
                    "typeName": layer
                },
                timeout=(15, 45)
            )

            schema.raise_for_status()

            (DEST / f"{name}_schema.xml").write_bytes(
                schema.content
            )

            r = session.get(
                service,
                params={
                    "service": "WFS",
                    "version": "1.0.0",
                    "request": "GetFeature",
                    "typeName": layer,
                    "srsName": "EPSG:4326",
                    "bbox": ",".join(map(str, bbox)),
                    "outputFormat": "application/json",
                    "maxFeatures": 50001
                },
                timeout=(20, 180)
            )

            r.raise_for_status()

            payload = r.json()

            assert payload.get("type") == "FeatureCollection"

            features = payload.get("features", [])

            assert features, "No returned features"

            raw.write_bytes(r.content)

        payload = json.loads(raw.read_text())

        returned = len(payload["features"])

        assert returned < 50001, "Feature limit reached"

        total = payload.get("totalFeatures")

        if str(total).isdigit():
            assert int(total) <= returned, "Incomplete response"

        gdf = gpd.read_file(raw)

        assert gdf.crs is not None, "Missing CRS"

        gdf = gdf.to_crs(32646)

        gdf = gdf[
            gdf.geometry.notna() &
            ~gdf.geometry.is_empty
        ].copy()

        gdf.geometry = gdf.geometry.make_valid()

        aoi = boundary.to_crs(32646)

        clipped = gpd.clip(gdf, aoi)

        clipped = clipped[
            ~clipped.geometry.is_empty
        ].copy()

        assert len(clipped), "No local features"

        assert clipped.geometry.is_valid.all()

        clipped.to_file(
            output,
            driver="GPKG",
            layer=name
        )

        fields = [
            c for c in clipped.columns
            if c != clipped.geometry.name
        ]

        print("[ACQUIRED]", name)
        print("Returned features:", returned)
        print("Clipped features:", len(clipped))
        print("Original attributes:", fields)
        print("Geometry types:",
              clipped.geom_type.value_counts().to_dict())

        print(
            clipped[fields].head(3).to_string(index=False)
        )

        coverage = None

        if name in [
            "geomorphology", "lithology", "soil_texture"
        ]:

            polygons = clipped[
                clipped.geom_type.isin(
                    ["Polygon", "MultiPolygon"]
                )
            ]

            if len(polygons):

                coverage = (
                    polygons.geometry.union_all().area /
                    aoi.geometry.union_all().area * 100
                )

                print(
                    f"Extended AOI coverage: {coverage:.2f}%"
                )

        results.append({
            "dataset": name,
            "layer": layer,
            "source": service,
            "status": "ACQUIRED_REVIEW_REQUIRED",
            "returned_features": returned,
            "clipped_features": len(clipped),
            "coverage_pct": coverage,
            "attributes": json.dumps(fields),
            "path": str(output),
            "approved_for_modelling": False
        })

    except Exception as e:

        print("[UNRESOLVED]", name, str(e))

        results.append({
            "dataset": name,
            "layer": layer,
            "status": "ACCESS_UNRESOLVED",
            "error": str(e),
            "approved_for_modelling": False
        })

    pd.DataFrame(results).to_csv(
        REPORTS / "65_geological_inventory.csv",
        index=False
    )

df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("GEOLOGICAL ACQUISITION SUMMARY")
print(df[["dataset", "status"]].to_string(index=False))
print("\n", df.status.value_counts().to_string())
print("Synthetic data created: NO")
print("Classification verification: REQUIRED")
print("Outputs:", DEST)
print("=" * 70)
