from pathlib import Path
import sys
import re
import json
import hashlib
import unicodedata
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry import mapping
from tqdm import tqdm

START = time.time()

OUT = PROCESSED / "news_intelligence"
OUT.mkdir(parents=True, exist_ok=True)

RADII = [100, 250, 500]

print("=" * 72)
print("STEP 88B–89 | GROUND INTELLIGENCE DATABASE")
print("=" * 72)

# ============================================================
# 1. LOAD EXISTING AUTHENTIC DATA
# ============================================================

print("\n[1/6] Loading evidence and geographic references")

evidence = pd.read_csv(
    OUT / "88_ground_evidence_candidates.csv"
).fillna("")

gaz = gpd.read_file(
    OUT / "87_locality_gazetteer.geojson"
).to_crs(CRS_GEOGRAPHIC)

wards = gpd.read_file(
    PROCESSED / "working_boundaries"
    / "guwahati_wards.gpkg"
).to_crs(CRS_PROJECTED)

events = pd.read_csv(
    REPORTS / "84_historical_event_catalogue.csv"
)

manifest = pd.read_csv(
    PROCESSED / "04_02_flood_processing_manifest.csv"
)

manifest["acquisition_date_ist"] = (
    pd.to_datetime(
        manifest.first_scene_start_utc,
        utc=True,
        errors="coerce"
    )
    .dt.tz_convert("Asia/Kolkata")
    .dt.strftime("%Y-%m-%d")
)

assert len(wards) == 60
assert len(gaz) > 0
assert events.acquisition_id.is_unique

def uid(value):
    return hashlib.sha256(
        value.encode()
    ).hexdigest()[:24]

def normalise(value):

    value = unicodedata.normalize(
        "NFKD", str(value)
    ).lower()

    return re.sub(r"[^a-z0-9]", "", value)

# Spelling variants only.
# No substitutions between different localities.

ALIASES = {
    "fancybazar": "fancybazaar",
    "rukmininagar": "rukmininagar"
}

def key(value):

    value = normalise(value)

    return ALIASES.get(value, value)

gaz["match_key"] = gaz.locality.map(key)

gaz = gaz[
    gaz.geometry.notna()
    & ~gaz.geometry.is_empty
    & gaz.geometry.geom_type.eq("Point")
].copy()

# ============================================================
# 2. SCREEN FALSE POSITIVE EVIDENCE
# ============================================================

print("\n[2/6] Screening contextual flood evidence")

NEGATIVE = re.compile(
    r"free from.*waterlog|"
    r"free of.*flood|"
    r"not flooded|"
    r"no waterlogging|"
    r"unaffected|"
    r"remained dry",
    re.I
)

evidence["screening_status"] = (
    "POSITIVE_REPORT_CANDIDATE"
)

negative = evidence.evidence_excerpt.str.contains(
    NEGATIVE, na=False
)

evidence.loc[
    negative, "screening_status"
] = "NEGATIVE_OR_MIXED_CONTEXT_REVIEW"

# Explicitly exclude identified GS Road false positive.

gs = (
    evidence.locality_candidate.map(normalise)
    .eq("gsroad")
    & evidence.proposed_event_date.eq("2026-07-11")
)

evidence.loc[
    gs, "screening_status"
] = "EXCLUDED_NON_POSITIVE_REPORT"

evidence["date_status"] = np.where(
    evidence.proposed_event_date.ne(""),
    "PROPOSED_DATE_REQUIRES_REVIEW",
    "EVENT_DATE_UNRESOLVED"
)

# Source-confirmed date for the inspected NE Now article.
# Date confirmation does not establish precise flood coordinates.

ne = (
    evidence.article_url.str.contains(
        "523064", regex=False
    )
    & evidence.proposed_event_date.eq("2026-07-20")
)

evidence.loc[
    ne, "date_status"
] = "SOURCE_CONFIRMED_EVENT_DATE"

# ============================================================
# 3. EXACT GEOGRAPHIC MATCHING
# ============================================================

print("\n[3/6] Matching locality coordinates")

records = []

for _, row in tqdm(
    evidence.iterrows(),
    total=len(evidence),
    desc="Locality matching"
):

    item = row.to_dict()

    matches = gaz[
        gaz.match_key.eq(
            key(row.locality_candidate)
        )
    ].drop_duplicates(
        ["osm_type", "osm_id"]
    )

    item.update({
        "geocoding_status": "UNMATCHED",
        "matched_locality": "",
        "osm_id": "",
        "osm_type": "",
        "longitude": np.nan,
        "latitude": np.nan,
        "ward_number": np.nan,
        "location_precision": "UNRESOLVED",
        "location_uncertainty_m": np.nan,
        "geometry": None
    })

    if len(matches) > 1:

        item["geocoding_status"] = (
            "AMBIGUOUS_NAME_MATCH"
        )

    elif len(matches) == 1:

        match = matches.iloc[0]

        point = match.geometry

        item.update({
            "geocoding_status": "EXACT_OSM_NAME_MATCH",
            "matched_locality": match.locality,
            "osm_id": str(match.osm_id),
            "osm_type": match.osm_type,
            "longitude": point.x,
            "latitude": point.y,
            "location_precision": (
                "LOCALITY_REFERENCE_POINT"
            ),
            "geometry": point
        })

        projected = gpd.GeoSeries(
            [point], crs=CRS_GEOGRAPHIC
        ).to_crs(CRS_PROJECTED).iloc[0]

        w = wards[
            wards.geometry.covers(projected)
        ]

        if len(w) == 1:
            item["ward_number"] = int(
                w.iloc[0].ward_number
            )

        elif len(w) > 1:
            item["geocoding_status"] = (
                "WARD_BOUNDARY_AMBIGUITY"
            )

        else:
            item["geocoding_status"] = (
                "OUTSIDE_MUNICIPAL_BOUNDARY"
            )

    records.append(item)

geo = gpd.GeoDataFrame(
    records,
    geometry="geometry",
    crs=CRS_GEOGRAPHIC
)

geo["verified_flood_location"] = False
geo["independent_validation_approved"] = False

# ============================================================
# 4. CONSOLIDATE REPORTED INCIDENT CANDIDATES
# ============================================================

print("\n[4/6] Consolidating repeated reports")

positive = geo[
    geo.screening_status.eq(
        "POSITIVE_REPORT_CANDIDATE"
    )
].copy()

positive["locality_key"] = (
    positive.locality_candidate.map(key)
)

positive["incident_key"] = np.where(
    positive.proposed_event_date.ne(""),

    positive.locality_key
    + "|" + positive.proposed_event_date,

    positive.locality_key
    + "|UNDATED|" + positive.article_id
)

incident_records = []

for group_key, group in positive.groupby(
    "incident_key"
):

    best = group.sort_values(
        ["date_status", "geocoding_status"],
        ascending=False
    ).iloc[0].to_dict()

    best["incident_id"] = uid(group_key)

    best["supporting_evidence_records"] = len(group)

    best["supporting_articles"] = (
        group.article_id.nunique()
    )

    best["source_urls"] = "|".join(
        sorted(set(group.article_url))
    )

    best["incident_status"] = (
        "PROVISIONAL_REPORTED_INCIDENT"
    )

    incident_records.append(best)

incidents = gpd.GeoDataFrame(
    incident_records,
    geometry="geometry",
    crs=CRS_GEOGRAPHIC
)

# ============================================================
# 5. SATELLITE NEIGHBOURHOOD COMPARISON
# ============================================================

print("\n[5/6] Comparing candidate incidents with SAR")

eligible = incidents[
    incidents.proposed_event_date.ne("")
    & incidents.geocoding_status.eq(
        "EXACT_OSM_NAME_MATCH"
    )
    & incidents.ward_number.notna()
].copy()

event_lookup = events.set_index(
    "acquisition_id"
)

monsoon = manifest[
    manifest.season.str.lower().eq("monsoon")
].copy()

comparison = []
failures = []

for _, incident in tqdm(
    eligible.iterrows(),
    total=len(eligible),
    desc="SAR comparison"
):

    event_date = pd.Timestamp(
        incident.proposed_event_date
    )

    offsets = (
        pd.to_datetime(
            monsoon.acquisition_date_ist,
            errors="coerce"
        ) - event_date
    ).dt.days

    nearby = monsoon[
        offsets.abs().le(1)
    ]

    for idx, acquisition in nearby.iterrows():

        aid = acquisition.acquisition_id

        if aid not in event_lookup.index:
            continue

        event = event_lookup.loc[aid]

        path = Path(event.raster_path)

        if not path.is_absolute():
            path = ROOT / path

        if not path.exists():

            failures.append({
                "incident_id": incident.incident_id,
                "acquisition_id": aid,
                "error": "RASTER_NOT_FOUND"
            })

            continue

        try:

            with rasterio.open(path) as src:

                bands = list(src.descriptions)

                required = [
                    "radar_observed",
                    "mappable",
                    "flood_nominal"
                ]

                if not all(
                    name in bands
                    for name in required
                ):
                    raise ValueError(
                        f"Unexpected bands: {bands}"
                    )

                point = gpd.GeoSeries(
                    [incident.geometry],
                    crs=CRS_GEOGRAPHIC
                ).to_crs(src.crs).iloc[0]

                for radius in RADII:

                    area = point.buffer(radius)

                    window = from_bounds(
                        *area.bounds,
                        transform=src.transform
                    ).round_offsets().round_lengths()

                    window = window.intersection(
                        rasterio.windows.Window(
                            0, 0, src.width, src.height
                        )
                    )

                    data = src.read(
                        [
                            bands.index(name) + 1
                            for name in required
                        ],
                        window=window
                    )

                    mask = geometry_mask(
                        [mapping(area)],
                        out_shape=data.shape[1:],
                        transform=src.window_transform(
                            window
                        ),
                        invert=True
                    )

                    observed = mask & (data[0] == 1)
                    mappable = mask & (data[1] == 1)

                    detected = (
                        mappable & (data[2] == 1)
                    )

                    total = int(mask.sum())
                    usable = int(mappable.sum())
                    hits = int(detected.sum())

                    if usable == 0:

                        status = "NO_USABLE_SAR_SUPPORT"

                    elif hits > 0:

                        status = (
                            "CANDIDATE_DETECTION_PRESENT"
                        )

                    else:

                        status = (
                            "NO_CANDIDATE_DETECTION"
                        )

                    row = {
                        "incident_id": incident.incident_id,
                        "locality": incident.locality_candidate,
                        "ward_number": incident.ward_number,
                        "proposed_event_date": (
                            incident.proposed_event_date
                        ),
                        "date_status": incident.date_status,
                        "acquisition_id": aid,
                        "acquisition_date_ist": (
                            acquisition.acquisition_date_ist
                        ),
                        "day_offset": int(
                            offsets.loc[idx]
                        ),
                        "radius_m": radius,
                        "neighbourhood_pixels": total,
                        "observed_pixels": int(
                            observed.sum()
                        ),
                        "mappable_pixels": usable,
                        "candidate_detection_pixels": hits,
                        "mappable_coverage_pct": (
                            100 * usable / total
                            if total else np.nan
                        ),
                        "candidate_detection_pct": (
                            100 * hits / usable
                            if usable else np.nan
                        ),
                        "comparison_status": status,
                        "independent_validation_approved": False
                    }

                    for h in [3, 6, 12, 24, 48, 72]:

                        col = f"rainfall_{h}h_mm"

                        row[col] = event.get(
                            col, np.nan
                        )

                    comparison.append(row)

        except Exception as exc:

            failures.append({
                "incident_id": incident.incident_id,
                "acquisition_id": aid,
                "error": str(exc)
            })

results = pd.DataFrame(
    comparison,
    columns=[
        "incident_id", "locality", "ward_number",
        "proposed_event_date", "date_status",
        "acquisition_id", "acquisition_date_ist",
        "day_offset", "radius_m",
        "neighbourhood_pixels", "observed_pixels",
        "mappable_pixels", "candidate_detection_pixels",
        "mappable_coverage_pct",
        "candidate_detection_pct", "comparison_status",
        "independent_validation_approved",
        *[f"rainfall_{h}h_mm"
          for h in [3, 6, 12, 24, 48, 72]]
    ]
)

# ============================================================
# 6. DASHBOARD-READY OUTPUTS
# ============================================================

print("\n[6/6] Saving Ground Intelligence database")

geo.drop(columns="geometry").to_csv(
    OUT / "89_all_ground_evidence.csv",
    index=False
)

incidents.drop(columns="geometry").to_csv(
    OUT / "89_ground_incidents.csv",
    index=False
)

incidents.drop(columns="geometry").to_parquet(
    OUT / "89_ground_incidents.parquet",
    index=False
)

mapped = incidents[
    incidents.geometry.notna()
    & incidents.ward_number.notna()
].copy()

if not mapped.empty:

    mapped.to_file(
        OUT / "89_ground_incidents.gpkg",
        driver="GPKG"
    )

results.to_csv(
    OUT / "89_satellite_news_comparison.csv",
    index=False
)

results.to_parquet(
    OUT / "89_satellite_news_comparison.parquet",
    index=False
)

pd.DataFrame(
    failures,
    columns=[
        "incident_id", "acquisition_id", "error"
    ]
).to_csv(
    REPORTS / "89_comparison_failures.csv",
    index=False
)

ward_summary = (
    mapped.groupby("ward_number")
    .agg(
        candidate_incidents=("incident_id", "nunique"),
        reported_localities=("locality_candidate", "nunique")
    )
    .reset_index()
)

ward_summary = (
    wards[["ward_number"]]
    .merge(
        ward_summary,
        on="ward_number",
        how="left"
    )
    .fillna(0)
)

ward_summary["coverage_interpretation"] = (
    "REPORT_COUNTS_NOT_FLOOD_FREQUENCY"
)

ward_summary.to_csv(
    REPORTS / "89_ward_news_summary.csv",
    index=False
)

summary = (
    results.groupby(
        ["radius_m", "comparison_status"]
    ).size()
    .rename("comparison_records")
    .reset_index()
)

summary.to_csv(
    REPORTS / "89_spatial_comparison_summary.csv",
    index=False
)

same_day = results[
    results.day_offset.eq(0)
]

metadata = {
    "status": "EXPERIMENTAL_GROUND_INTELLIGENCE_READY",
    "input_evidence_records": len(evidence),
    "excluded_or_mixed_context_records": int(
        evidence.screening_status.ne(
            "POSITIVE_REPORT_CANDIDATE"
        ).sum()
    ),
    "deduplicated_candidate_incidents": len(incidents),
    "mapped_candidate_incidents": len(mapped),
    "distinct_mapped_localities": int(
        mapped.locality_candidate.nunique()
    ),
    "dated_geocoded_candidates": len(eligible),
    "satellite_comparison_records": len(results),
    "same_day_comparison_records": len(same_day),
    "same_day_detection_present_records": int(
        same_day.comparison_status.eq(
            "CANDIDATE_DETECTION_PRESENT"
        ).sum()
    ),
    "comparison_failures": len(failures),
    "search_radii_m": RADII,
    "temporal_screening_days": 1,
    "precise_flood_locations_verified": False,
    "independent_flood_validation": False,
    "news_archive_complete": False,
    "automated_news_refresh_configured": False,
    "scientific_adoption_hold_preserved": True,
    "synthetic_data_created": False,
    "new_downloads": False,
    "elapsed_seconds": round(
        time.time() - START, 2
    )
}

(REPORTS / "89_ground_intelligence_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nSPATIAL COMPARISON SUMMARY")
print(summary.to_string(index=False))

print("\n" + "=" * 72)
print("STEP 88B–89 | EXECUTION SUMMARY")
print("=" * 72)

for k, v in metadata.items():
    print(f"{k}: {v}")

print("=" * 72)
