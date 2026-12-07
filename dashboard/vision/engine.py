import base64
import hashlib
import io
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import cv2

from PIL import Image, ImageOps
from shapely.geometry import Point
from config import RAW, PROCESSED, REPORTS

MODEL = "qwen2.5vl:3b"
OLLAMA = "http://127.0.0.1:11434"

RAW_DIR = RAW / "visual_intelligence"
IMAGE_DIR = RAW_DIR / "images"
OUT = PROCESSED / "visual_intelligence"

for p in [RAW_DIR, IMAGE_DIR, OUT, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)

CATALOGUE = OUT / "108_photo_catalogue.csv"
EVIDENCE = OUT / "110_visual_evidence.csv"

CLASSES = {
    0: "No visible flood evidence",
    1: "Minor",
    2: "Moderate",
    3: "Severe",
    4: "Extreme"
}

COLOURS = {
    0: "#64748B",
    1: "#1A9850",
    2: "#E5B700",
    3: "#FC8D59",
    4: "#D73027"
}

FIELDS = [
    "photo_id", "sha256", "image_path",
    "source_url", "photographer", "licence",
    "event_date", "locality",
    "longitude", "latitude", "ward_number",
    "location_verified", "date_verified",
    "inference_authorised", "display_authorised",
    "width", "height", "blur_indicator",
    "brightness", "floodwater",
    "road_inundation", "vehicle_inundation",
    "building_inundation", "visible_damage",
    "severity_class", "severity_label",
    "visual_description", "uncertainty",
    "model", "processed_utc",
    "review_status", "reviewed_severity",
    "review_notes"
]


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def read_csv(path, fields=None):

    if not path.exists():
        return pd.DataFrame(columns=fields or [])

    return pd.read_csv(path)


def atomic_csv(df, path):

    tmp = path.with_name(
        path.name + "." + uuid.uuid4().hex + ".tmp"
    )

    df.to_csv(tmp, index=False)
    tmp.replace(path)


def available():

    try:

        r = requests.get(
            OLLAMA + "/api/tags", timeout=5
        )

        r.raise_for_status()

        return any(
            m.get("name") == MODEL
            for m in r.json().get("models", [])
        )

    except Exception:
        return False


def image_quality(raw):

    if len(raw) > 25 * 1024 * 1024:
        raise ValueError("Image exceeds 25 MB.")

    with Image.open(io.BytesIO(raw)) as original:

        if original.width * original.height > 50_000_000:
            raise ValueError("Image dimensions exceed limit.")

        img = ImageOps.exif_transpose(
            original
        ).convert("RGB")

    width, height = img.size

    if min(width, height) < 200:
        raise ValueError("Image resolution is too low.")

    img.thumbnail((768, 768))

    arr = np.asarray(img)

    grey = cv2.cvtColor(
        arr, cv2.COLOR_RGB2GRAY
    )

    quality = {
        "width": width,
        "height": height,
        "blur_indicator": round(
            float(cv2.Laplacian(
                grey, cv2.CV_64F
            ).var()), 3
        ),
        "brightness": round(
            float(grey.mean()), 3
        )
    }

    buffer = io.BytesIO()

    img.save(
        buffer,
        format="JPEG",
        quality=92
    )

    return buffer.getvalue(), quality


PROMPT = """
Analyse only the supplied photograph.

Do not use captions, geographic assumptions,
weather assumptions or external knowledge
to invent observations.

Classify each attribute as:
visible, not_visible, or uncertain.

Severity rubric:
0: no visible flood evidence.
1: limited visible water accumulation.
2: substantial road or pedestrian-area inundation.
3: significant vehicle or building-access inundation.
4: extensive visible submergence of vehicles or structures.
null: image is ambiguous or unassessable.

Do not estimate water depth in metres or centimetres.
Do not estimate geographic flood extent.
Do not invent affected population, damage costs,
casualties or precise coordinates.
Rescue personnel alone do not establish extreme severity.
Distinguish ordinary water bodies from inundation.

Return a JSON object with these keys:
floodwater
road_inundation
vehicle_inundation
building_inundation
visible_damage
severity_class
visual_description
uncertainty

The description must identify visible evidence
and explain the selected severity class.
"""


def validate_result(result):

    allowed = {
        "visible", "not_visible", "uncertain"
    }

    for field in [
        "floodwater",
        "road_inundation",
        "vehicle_inundation",
        "building_inundation",
        "visible_damage"
    ]:

        value = str(
            result.get(field, "uncertain")
        ).lower().strip()

        result[field] = (
            value if value in allowed
            else "uncertain"
        )

    severity = result.get("severity_class")

    if type(severity) is not int or severity not in CLASSES:
        severity = None

    if result["floodwater"] == "uncertain":
        severity = None

    elif result["floodwater"] == "not_visible":
        severity = 0

    elif severity == 0:
        severity = None

    result["severity_class"] = severity

    result["severity_label"] = (
        CLASSES[severity]
        if severity is not None
        else "Unassessable"
    )

    for field in [
        "visual_description", "uncertainty"
    ]:

        result[field] = str(
            result.get(field, "Not supplied")
        )[:2000]

    return result


def infer(raw):

    image, quality = image_quality(raw)

    if not available():
        raise RuntimeError(
            "Local vision model is unavailable."
        )

    r = requests.post(
        OLLAMA + "/api/chat",
        json={
            "model": MODEL,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT,
                    "images": [
                        base64.b64encode(
                            image
                        ).decode("ascii")
                    ]
                }
            ],
            "options": {
                "temperature": 0,
                "num_ctx": 2048,
                "num_predict": 512
            },
            "keep_alive": "0"
        },
        timeout=600
    )

    if not r.ok:
        raise RuntimeError(
            f"Ollama HTTP {r.status_code}: {r.text}"
        )

    result = json.loads(
        r.json()["message"]["content"]
    )

    if not isinstance(result, dict):
        raise ValueError("Invalid model response.")

    result = validate_result(result)

    return result, quality, image


def locate_ward(longitude, latitude):

    if longitude is None or latitude is None:
        return None

    if not (
        -180 <= longitude <= 180
        and -90 <= latitude <= 90
    ):
        raise ValueError("Invalid coordinates.")

    path = (
        PROCESSED / "working_boundaries"
        / "guwahati_wards.gpkg"
    )

    g = gpd.read_file(path).to_crs(4326)

    point = Point(longitude, latitude)

    matches = g[g.geometry.covers(point)]

    if len(matches) != 1:
        return None

    return int(matches.iloc[0].ward_number)


def analyse_photo(raw, metadata):

    if not metadata.get("inference_authorised"):
        raise PermissionError(
            "Image inference permission is required."
        )

    digest = hashlib.sha256(raw).hexdigest()

    existing = read_csv(EVIDENCE, FIELDS)

    if (
        not existing.empty
        and existing.sha256.astype(str).eq(digest).any()
    ):
        raise ValueError(
            "This exact photograph is already registered."
        )

    result, quality, image = infer(raw)

    photo_id = "FWV_" + digest[:16]

    longitude = metadata.get("longitude")
    latitude = metadata.get("latitude")

    verified = bool(
        metadata.get("location_verified")
    )

    ward = (
        locate_ward(longitude, latitude)
        if verified else None
    )

    path = IMAGE_DIR / f"{photo_id}.jpg"

    path.write_bytes(image)

    row = {
        **metadata,
        **quality,
        **result,
        "photo_id": photo_id,
        "sha256": digest,
        "image_path": str(path),
        "ward_number": ward,
        "model": MODEL,
        "processed_utc": utcnow(),
        "review_status": "PENDING",
        "reviewed_severity": None,
        "review_notes": ""
    }

    df = pd.concat(
        [
            existing,
            pd.DataFrame([row])
        ],
        ignore_index=True
    )

    atomic_csv(
        df.reindex(columns=FIELDS),
        EVIDENCE
    )

    return row


def reviewed_evidence():

    df = read_csv(EVIDENCE, FIELDS)

    if df.empty:
        return df

    return df[
        df.review_status.eq("ACCEPTED")
    ].copy()


def integrate():

    df = read_csv(EVIDENCE, FIELDS)

    accepted = reviewed_evidence()

    spatial = accepted[
        accepted.location_verified.astype(str)
        .str.lower().eq("true")
        & accepted.ward_number.notna()
        & accepted.longitude.notna()
        & accepted.latitude.notna()
    ].copy()

    spatial_path = OUT / "110_reviewed_photo_locations.gpkg"

    if not spatial.empty:

        g = gpd.GeoDataFrame(
            spatial,
            geometry=gpd.points_from_xy(
                spatial.longitude,
                spatial.latitude
            ),
            crs="EPSG:4326"
        )

        if spatial_path.exists():
            spatial_path.unlink()

        g.to_file(
            spatial_path,
            driver="GPKG"
        )

    elif spatial_path.exists():
        spatial_path.unlink()

    if not spatial.empty:

        summary = spatial.groupby(
            "ward_number"
        ).agg(
            reviewed_photographs=("photo_id", "nunique"),
            maximum_observed_photo_class=(
                "reviewed_severity", "max"
            )
        ).reset_index()

    else:

        summary = pd.DataFrame(columns=[
            "ward_number",
            "reviewed_photographs",
            "maximum_observed_photo_class"
        ])

    atomic_csv(
        summary,
        REPORTS / "110_ward_photo_evidence.csv"
    )

    events = read_csv(
        REPORTS / "84_historical_event_catalogue.csv"
    )

    matches = []

    if not spatial.empty and not events.empty:

        events["event_day"] = pd.to_datetime(
            events.date_ist,
            errors="coerce"
        ).dt.date

        for _, photo in spatial.iterrows():

            if str(photo.date_verified).lower() != "true":
                continue

            date = pd.to_datetime(
                photo.event_date,
                errors="coerce"
            )

            if pd.isna(date):
                continue

            subset = events[
                events.event_day.eq(date.date())
            ]

            for _, event in subset.iterrows():

                matches.append({
                    "photo_id": photo.photo_id,
                    "event_date": str(date.date()),
                    "ward_number": photo.ward_number,
                    "reviewed_photo_class":
                        photo.reviewed_severity,
                    "acquisition_id":
                        event.acquisition_id,
                    "acquisition_date_ist":
                        event.date_ist,
                    "match_type":
                        "Same-day temporal candidate",
                    "spatial_corroboration_completed": False
                })

    match_fields = [
        "photo_id", "event_date", "ward_number",
        "reviewed_photo_class", "acquisition_id",
        "acquisition_date_ist", "match_type",
        "spatial_corroboration_completed"
    ]

    atomic_csv(
        pd.DataFrame(matches, columns=match_fields),
        OUT / "110_photo_satellite_matches.csv"
    )

    return {
        "processed_photographs": len(df),
        "reviewed_accepted_photographs": len(accepted),
        "verified_mapped_photographs": len(spatial),
        "same_day_temporal_matches": len(matches),
        "independent_validation_completed": False,
        "calibrated_water_depth_available": False,
        "operational_severity_model_approved": False
    }
