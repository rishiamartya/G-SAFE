from pathlib import Path
import sys
import re
import json
import hashlib
import calendar
from datetime import timedelta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *
import pandas as pd
import numpy as np
import geopandas as gpd
import trafilatura
import dateparser
from bs4 import BeautifulSoup
from tqdm import tqdm

OUT = PROCESSED / "news_intelligence"
CACHE = RAW / "news_intelligence" / "recovery_cache"

articles = pd.read_parquet(
    OUT / "87ABC_recovered_articles.parquet"
)

queue = pd.read_csv(
    OUT / "87ABC_incident_verification_queue.csv"
).fillna("")

FLOOD = re.compile(
    r"flood|waterlog|water.log|submerg|inundat",
    re.I
)

NON_EVENT = re.compile(
    r"\bforecast\b|\bwarning\b|\bmay flood\b|"
    r"\bcould flood\b|\bflood.prone\b|"
    r"\bif\b|\bprevent\b|\bproposal\b",
    re.I
)

MONTHS = (
    r"January|February|March|April|May|June|"
    r"July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
)

WEEKDAYS = list(calendar.day_name)

def uid(value):
    return hashlib.sha256(
        value.encode()
    ).hexdigest()[:24]

def publication_date(soup, existing):

    candidates = []

    for tag in soup.find_all(
        "script", type="application/ld+json"
    ):
        try:
            data = json.loads(tag.get_text())

            def walk(obj):
                if isinstance(obj, dict):
                    if obj.get("datePublished"):
                        candidates.append(
                            obj["datePublished"]
                        )
                    for value in obj.values():
                        walk(value)
                elif isinstance(obj, list):
                    for value in obj:
                        walk(value)

            walk(data)

        except Exception:
            pass

    for key in [
        "article:published_time",
        "datePublished",
        "pubdate"
    ]:
        tag = (
            soup.find("meta", property=key)
            or soup.find("meta", attrs={"name": key})
        )
        if tag and tag.get("content"):
            candidates.append(tag["content"])

    if pd.notna(existing) and str(existing).strip():
        candidates.append(existing)

    dates = set()

    for value in candidates:
        try:
            t = pd.Timestamp(value)

            if t.tzinfo is not None:
                t = t.tz_convert("Asia/Kolkata")

            if 2017 <= t.year <= 2026:
                dates.add(t.date())

        except Exception:
            pass

    if len(dates) == 1:
        return dates.pop(), "PUBLISHER_METADATA"

    if len(dates) > 1:
        return None, "CONFLICTING_PUBLICATION_DATES"

    return None, "PUBLICATION_DATE_UNAVAILABLE"

def temporal_candidates(text, published):

    results = []

    def add(date, method, expression):

        if date is None:
            return

        if not 2017 <= date.year <= 2026:
            return

        if published and date > published:
            return

        results.append({
            "date": date.isoformat(),
            "method": method,
            "expression": expression
        })

    explicit = (
        rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+20\d{{2}}\b"
        rf"|\b(?:{MONTHS})\s+\d{{1,2}},?\s+20\d{{2}}\b"
        r"|\b20\d{2}-\d{2}-\d{2}\b"
    )

    for match in re.finditer(explicit, text, re.I):

        parsed = dateparser.parse(
            match.group(),
            settings={
                "STRICT_PARSING": True,
                "DATE_ORDER": "DMY"
            }
        )

        if parsed:
            add(
                parsed.date(),
                "EXPLICIT_CALENDAR_DATE",
                match.group()
            )

    if published is None:
        return results

    for match in re.finditer(
        r"\byesterday\b|\btoday\b",
        text, re.I
    ):

        delta = (
            1 if match.group().lower() == "yesterday"
            else 0
        )

        add(
            published - timedelta(days=delta),
            "RELATIVE_PUBLICATION_DATE",
            match.group()
        )

    for i, weekday in enumerate(WEEKDAYS):

        pattern = (
            rf"\b(?:on|since|last)\s+{weekday}\b"
            rf"|\b{weekday}\s+(?:morning|evening|night)\b"
        )

        for match in re.finditer(pattern, text, re.I):

            delta = (published.weekday() - i) % 7

            if (
                match.group().lower().startswith("last")
                and delta == 0
            ):
                delta = 7

            add(
                published - timedelta(days=delta),
                "WEEKDAY_INFERRED",
                match.group()
            )

    partial = (
        rf"\b(?:{MONTHS})\s+\d{{1,2}}\b"
        rf"|\b\d{{1,2}}\s+(?:{MONTHS})\b"
    )

    for match in re.finditer(partial, text, re.I):

        parsed = dateparser.parse(
            f"{match.group()} {published.year}",
            settings={"DATE_ORDER": "DMY"}
        )

        if parsed:
            add(
                parsed.date(),
                "YEAR_INFERRED_FROM_PUBLICATION",
                match.group()
            )

    return results

print("=" * 72)
print("STEP 87D–88 | GROUND EVIDENCE REVIEW")
print("=" * 72)

print("\n[1/4] Reading cached publisher articles")

records = []
article_quality = []

relevant = articles[
    articles.status.eq("RELEVANT_ARTICLE")
]

for _, article in tqdm(
    relevant.iterrows(),
    total=len(relevant),
    desc="Cached articles"
):

    url = article["url"]
    path = CACHE / f"{uid(url)}.bin"

    if not path.exists():

        article_quality.append({
            "article_id": article.article_id,
            "url": url,
            "status": "CACHE_MISSING"
        })

        continue

    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "html.parser")

    published, pub_status = publication_date(
        soup,
        article.get("publication_date_raw", "")
    )

    body = trafilatura.extract(
        raw.decode("utf-8", errors="replace"),
        include_comments=False,
        include_tables=False,
        favor_precision=True
    ) or ""

    sentences = [
        s.strip()
        for s in re.split(
            r"(?<=[.!?])\s+|\n+", body
        )
        if s.strip()
    ]

    locations = queue.loc[
        queue.article_id.eq(article.article_id),
        "locality_candidate"
    ].unique()

    count = 0

    for locality in locations:

        pattern = re.compile(
            r"(?<!\w)" + re.escape(locality) + r"(?!\w)",
            re.I
        )

        for i, sentence in enumerate(sentences):

            if not pattern.search(sentence):
                continue

            if not FLOOD.search(sentence):
                continue

            if NON_EVENT.search(sentence):
                continue

            # Nearby text is review context, not proof
            # that all mentioned dates refer to this locality.

            context = " ".join(
                sentences[max(0, i-1):i+2]
            )

            dates = temporal_candidates(
                sentence, published
            )

            scope = "SAME_SENTENCE"

            if not dates:

                dates = temporal_candidates(
                    context, published
                )

                scope = "NEARBY_CONTEXT"

            unique_dates = sorted({
                d["date"] for d in dates
            })

            proposed_date = (
                unique_dates[0]
                if len(unique_dates) == 1
                else ""
            )

            records.append({
                "evidence_id": uid(
                    url + locality + str(i)
                ),
                "article_id": article.article_id,
                "article_url": url,
                "headline": article.get("headline", ""),
                "publisher": article.get("publisher", ""),
                "locality_candidate": locality,
                "publication_date": (
                    published.isoformat()
                    if published else ""
                ),
                "publication_date_status": pub_status,
                "proposed_event_date": proposed_date,
                "date_candidates": "|".join(unique_dates),
                "date_extraction_details": json.dumps(dates),
                "date_context_scope": scope,
                "evidence_excerpt": " ".join(
                    sentence.split()[:25]
                ),
                "image_url": article.get("image_url", ""),
                "image_reuse_authorised": False,
                "verified_event_date": "",
                "verified_locality": "",
                "longitude": np.nan,
                "latitude": np.nan,
                "location_uncertainty_m": np.nan,
                "ward_number": np.nan,
                "verification_status": "PENDING",
                "review_notes": ""
            })

            count += 1

    article_quality.append({
        "article_id": article.article_id,
        "url": url,
        "publication_date": (
            published.isoformat() if published else ""
        ),
        "publication_date_status": pub_status,
        "evidence_candidates": count,
        "status": "PROCESSED"
    })

columns = [
    "evidence_id", "article_id", "article_url",
    "headline", "publisher", "locality_candidate",
    "publication_date", "publication_date_status",
    "proposed_event_date", "date_candidates",
    "date_extraction_details", "date_context_scope",
    "evidence_excerpt", "image_url",
    "image_reuse_authorised", "verified_event_date",
    "verified_locality", "longitude", "latitude",
    "location_uncertainty_m", "ward_number",
    "verification_status", "review_notes"
]

evidence = pd.DataFrame(records, columns=columns)

evidence = evidence.drop_duplicates(
    ["article_id", "locality_candidate",
     "proposed_event_date", "evidence_excerpt"]
)

print("\n[2/4] Inspecting existing geographic gazetteer")

gazetteer_files = sorted({
    p for folder in [OUT, REPORTS]
    for p in folder.rglob("*")
    if "gazetteer" in p.name.lower()
    and p.suffix.lower() in [
        ".csv", ".parquet", ".gpkg", ".geojson"
    ]
})

gazetteer_inventory = []

for path in gazetteer_files:

    try:

        if path.suffix == ".csv":
            g = pd.read_csv(path)

        elif path.suffix == ".parquet":
            g = pd.read_parquet(path)

        else:
            g = gpd.read_file(path)

        gazetteer_inventory.append({
            "path": str(path),
            "records": len(g),
            "columns": "|".join(g.columns),
            "status": "AVAILABLE_FOR_REVIEW"
        })

    except Exception as exc:

        gazetteer_inventory.append({
            "path": str(path),
            "status": str(exc)
        })

pd.DataFrame(gazetteer_inventory).to_csv(
    REPORTS / "88_gazetteer_inventory.csv",
    index=False
)

print("\n[3/4] Preparing temporal satellite matching")

manifest = pd.read_csv(
    PROCESSED / "04_02_flood_processing_manifest.csv"
)

manifest["acquisition_date_ist"] = (
    pd.to_datetime(
        manifest["first_scene_start_utc"],
        utc=True,
        errors="coerce"
    )
    .dt.tz_convert("Asia/Kolkata")
    .dt.strftime("%Y-%m-%d")
)

matches = []

for _, row in evidence.iterrows():

    date = row["proposed_event_date"]

    if not date:
        continue

    event = pd.Timestamp(date)

    dates = pd.to_datetime(
        manifest["acquisition_date_ist"],
        errors="coerce"
    )

    offsets = (dates - event).dt.days

    nearby = manifest.loc[
        offsets.abs().le(1)
    ].copy()

    for idx, acquisition in nearby.iterrows():

        matches.append({
            "evidence_id": row["evidence_id"],
            "article_url": row["article_url"],
            "locality_candidate": row["locality_candidate"],
            "proposed_event_date": date,
            "acquisition_id": acquisition["acquisition_id"],
            "acquisition_date_ist": (
                acquisition["acquisition_date_ist"]
            ),
            "day_offset": int(offsets.loc[idx]),
            "temporal_match_status": "CANDIDATE_ONLY",
            "spatial_match_completed": False,
            "independent_validation_approved": False
        })

matches = pd.DataFrame(
    matches,
    columns=[
        "evidence_id", "article_url",
        "locality_candidate", "proposed_event_date",
        "acquisition_id", "acquisition_date_ist",
        "day_offset", "temporal_match_status",
        "spatial_match_completed",
        "independent_validation_approved"
    ]
)

print("\n[4/4] Saving verification database")

evidence.to_csv(
    OUT / "88_ground_evidence_candidates.csv",
    index=False
)

evidence.to_parquet(
    OUT / "88_ground_evidence_candidates.parquet",
    index=False
)

review = OUT / "88_manual_verification.csv"

if not review.exists():
    evidence.to_csv(review, index=False)

matches.to_csv(
    OUT / "88_temporal_match_candidates.csv",
    index=False
)

pd.DataFrame(article_quality).to_csv(
    REPORTS / "87D_article_quality.csv",
    index=False
)

dated = evidence[
    evidence.proposed_event_date.ne("")
]

metadata = {
    "status": "GROUND_EVIDENCE_REVIEW_READY",
    "relevant_articles": len(relevant),
    "articles_processed": sum(
        r["status"] == "PROCESSED"
        for r in article_quality
    ),
    "articles_with_publication_dates": sum(
        bool(r.get("publication_date"))
        for r in article_quality
    ),
    "contextual_evidence_candidates": len(evidence),
    "candidates_with_proposed_dates": len(dated),
    "unique_candidate_localities": int(
        evidence.locality_candidate.nunique()
    ),
    "unique_proposed_dates": int(
        dated.proposed_event_date.nunique()
    ),
    "gazetteer_files_available": len(gazetteer_files),
    "temporal_match_pairs": len(matches),
    "same_day_match_pairs": int(
        matches.day_offset.eq(0).sum()
    ),
    "verified_flood_incidents": 0,
    "spatial_validation_completed": False,
    "independent_flood_validation": False,
    "scientific_adoption_hold_preserved": True,
    "new_downloads": False,
    "synthetic_data_created": False
}

(REPORTS / "88_ground_evidence_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 72)
print("STEP 87D–88 | EXECUTION SUMMARY")
print("=" * 72)

for key, value in metadata.items():
    print(f"{key}: {value}")

print("=" * 72)
