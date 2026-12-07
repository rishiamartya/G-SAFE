from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse
from datetime import datetime, timezone
import hashlib
import json
import re
import time

import pandas as pd
import geopandas as gpd
import httpx
import trafilatura
import dateparser

from bs4 import BeautifulSoup
from shapely.geometry import Point
from tqdm import tqdm


ROOT = Path.cwd()

BASE = ROOT / "data/processed/news_intelligence"
INPUT = BASE / "86_news_inventory.parquet"
WARDS = ROOT / "data/processed/working_boundaries/guwahati_wards.gpkg"

CACHE = BASE / "87_article_cache"
CACHE.mkdir(parents=True, exist_ok=True)

WORKERS = 4
TIMEOUT = 25

HEADERS = {
    "User-Agent": "GuwahatiFloodWatch/1.0 (Academic research)"
}

FLOOD_PATTERN = re.compile(
    r"\b(flood(?:s|ed|ing)?|waterlog(?:ged|ging)?|"
    r"inundat(?:ed|ion)|submerged|flash flood)\b",
    re.I
)

CITY_PATTERN = re.compile(
    r"\b(guwahati|gauhati|kamrup metropolitan|kamrup metro)\b",
    re.I
)

MONTHS = (
    r"January|February|March|April|May|June|July|August|"
    r"September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
)

DATE_PATTERN = re.compile(
    rf"\b(?:\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}|"
    rf"(?:{MONTHS})\s+\d{{1,2}},?\s+\d{{4}})\b",
    re.I
)


def clean(value):
    return "" if pd.isna(value) else str(value).strip()


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )
    temp.replace(path)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def is_publisher_url(url):
    host = urlparse(url).hostname or ""

    return (
        url.startswith(("https://", "http://"))
        and host
        and not host.endswith("google.com")
        and not host.endswith("googleusercontent.com")
    )


def fetch_article(row):

    article_id = clean(row["article_id"])
    cache_file = CACHE / f"{digest(article_id)}.json"

    if cache_file.exists():
        cached = json.loads(cache_file.read_text())

        if cached["retrieval_status"] in {
            "ARTICLE_RETRIEVED",
            "IRRELEVANT_DISCOVERY"
        }:
            return cached

    headline = clean(row["headline"])
    description = clean(row["description"])
    title = clean(row["article_title"])

    metadata = " ".join([headline, description, title])

    result = {
        "article_id": article_id,
        "resolved_url": "",
        "retrieval_status": "NOT_RETRIEVED",
        "article_text": "",
        "text_length": 0,
        "http_status": None,
        "error": "",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat()
    }

    if not FLOOD_PATTERN.search(metadata):
        result["retrieval_status"] = "IRRELEVANT_DISCOVERY"
        save_json(cache_file, result)
        return result

    url = clean(row["article_url"]) or clean(row["discovery_url"])

    if not url.startswith(("http://", "https://")):
        result["error"] = "Missing usable article URL"
        save_json(cache_file, result)
        return result

    try:
        time.sleep(0.5)

        with httpx.Client(
            headers=HEADERS,
            follow_redirects=True,
            timeout=TIMEOUT
        ) as client:

            response = client.get(url)

        result["http_status"] = response.status_code
        final_url = str(response.url)

        if response.status_code != 200:
            result["retrieval_status"] = "HTTP_FAILURE"

        elif not is_publisher_url(final_url):
            result["retrieval_status"] = "UNRESOLVED_RSS_URL"

        else:
            result["resolved_url"] = final_url

            soup = BeautifulSoup(response.text, "html.parser")

            canonical = soup.find(
                "link", attrs={"rel": "canonical"}
            )

            if canonical:
                candidate = canonical.get("href", "")

                if is_publisher_url(candidate):
                    result["resolved_url"] = candidate

            text = trafilatura.extract(
                response.text,
                include_comments=False,
                include_tables=False,
                favor_precision=True
            ) or ""

            result["article_text"] = text
            result["text_length"] = len(text)

            result["retrieval_status"] = (
                "ARTICLE_RETRIEVED"
                if len(text) >= 250
                else "INSUFFICIENT_ARTICLE_TEXT"
            )

    except Exception as exc:
        result["retrieval_status"] = "RETRIEVAL_FAILURE"
        result["error"] = str(exc)

    save_json(cache_file, result)

    return result


def build_gazetteer(wards):

    cache = BASE / "87_locality_gazetteer.geojson"

    if cache.exists():
        return gpd.read_file(cache)

    wards_wgs = wards.to_crs(4326)
    west, south, east, north = wards_wgs.total_bounds

    bbox = f"{south},{west},{north},{east}"

    query = f"""
    [out:json][timeout:120];
    (
      node["place"~"^(suburb|neighbourhood|quarter|locality|village|hamlet)$"]({bbox});
      way["place"~"^(suburb|neighbourhood|quarter|locality|village|hamlet)$"]({bbox});
      relation["place"~"^(suburb|neighbourhood|quarter|locality|village|hamlet)$"]({bbox});
    );
    out center;
    """

    records = []

    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter"
    ]

    for endpoint in endpoints:

        try:
            response = httpx.post(
                endpoint,
                data={"data": query},
                headers=HEADERS,
                timeout=150
            )

            response.raise_for_status()

            for item in response.json().get("elements", []):

                tags = item.get("tags", {})
                name = tags.get("name:en") or tags.get("name")

                if not name:
                    continue

                coordinates = item.get("center", item)

                lat = coordinates.get("lat")
                lon = coordinates.get("lon")

                if lat is None or lon is None:
                    continue

                records.append({
                    "locality": name,
                    "place_type": tags.get("place"),
                    "osm_id": str(item["id"]),
                    "osm_type": item["type"],
                    "source": "OpenStreetMap",
                    "geometry": Point(lon, lat)
                })

            if records:
                break

        except Exception as exc:
            print(f"Gazetteer endpoint failed: {exc}")

    if not records:
        return gpd.GeoDataFrame(
            columns=["locality", "geometry"],
            geometry="geometry",
            crs=4326
        )

    gazetteer = gpd.GeoDataFrame(records, crs=4326)

    gazetteer = gpd.sjoin(
        gazetteer,
        wards_wgs[["ward_number", "geometry"]],
        how="inner",
        predicate="within"
    ).drop(columns="index_right")

    gazetteer = gazetteer.drop_duplicates(
        subset=["osm_type", "osm_id", "ward_number"]
    )

    if not gazetteer.empty:
        gazetteer.to_file(cache, driver="GeoJSON")

    return gazetteer


def extract_dates(sentence):

    dates = set()

    for match in DATE_PATTERN.finditer(sentence):

        parsed = dateparser.parse(
            match.group(),
            settings={
                "STRICT_PARSING": True,
                "DATE_ORDER": "DMY"
            }
        )

        if parsed:
            dates.add(parsed.date().isoformat())

    return sorted(dates)


def extract_candidates(row, gazetteer):

    text = clean(row["article_text"])

    result = {
        "article_id": row["article_id"],
        "relevance_status": "UNVERIFIED",
        "candidate_event_dates": "",
        "candidate_localities": "",
        "event_date_verified": False,
        "location_verified": False,
        "independent_validation_approved": False
    }

    candidates = []

    if row["retrieval_status"] != "ARTICLE_RETRIEVED":
        return result, candidates

    combined = clean(row["headline"]) + "\n" + text

    if not (
        FLOOD_PATTERN.search(combined)
        and CITY_PATTERN.search(combined)
    ):
        result["relevance_status"] = "NOT_CITY_FLOOD_RELATED"
        return result, candidates

    result["relevance_status"] = "POTENTIALLY_RELEVANT"

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)

    all_dates = set()
    all_localities = set()

    for sentence in sentences:

        if not FLOOD_PATTERN.search(sentence):
            continue

        dates = extract_dates(sentence)
        all_dates.update(dates)

        for _, place in gazetteer.iterrows():

            name = clean(place["locality"])

            if len(name) < 4:
                continue

            pattern = (
                r"(?<!\w)" + re.escape(name) + r"(?!\w)"
            )

            if not re.search(pattern, sentence, re.I):
                continue

            all_localities.add(name)

            for event_date in dates or [None]:

                candidate_id = digest(
                    f"{row['article_id']}|"
                    f"{event_date}|"
                    f"{place['osm_id']}|"
                    f"{sentence}"
                )

                candidates.append({
                    "candidate_id": candidate_id,
                    "article_id": row["article_id"],
                    "headline": clean(row["headline"]),
                    "publisher": clean(row["publisher"]),
                    "source_url": clean(row["resolved_url"]),
                    "publication_date": clean(row["published_ist"]),
                    "candidate_event_date": event_date,
                    "candidate_locality": name,
                    "candidate_ward_number": place["ward_number"],
                    "longitude": place.geometry.x,
                    "latitude": place.geometry.y,
                    "coordinate_source": "OpenStreetMap locality",
                    "spatial_precision": "LOCALITY_REPRESENTATIVE_POINT",
                    "evidence_sentence": sentence[:500],
                    "review_status": "PENDING_MANUAL_REVIEW",
                    "event_date_verified": False,
                    "location_verified": False,
                    "independent_validation_approved": False
                })

    result["candidate_event_dates"] = "; ".join(sorted(all_dates))
    result["candidate_localities"] = "; ".join(sorted(all_localities))

    if candidates:
        result["relevance_status"] = "INCIDENT_CANDIDATES_EXTRACTED"

    return result, candidates


def main():

    started = time.perf_counter()

    print("=" * 75)
    print("STEP 87 | HISTORICAL NEWS INCIDENT INTELLIGENCE")
    print("=" * 75)

    inventory = pd.read_parquet(INPUT)
    wards = gpd.read_file(WARDS)

    print(f"News records: {len(inventory)}")
    print(f"Municipal wards: {len(wards)}")

    print("\n[1/4] Retrieving publisher articles")

    fetched = []

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:

        futures = [
            pool.submit(fetch_article, row)
            for row in inventory.to_dict("records")
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Article retrieval"
        ):
            fetched.append(future.result())

    articles = inventory.merge(
        pd.DataFrame(fetched),
        on="article_id",
        how="left",
        validate="one_to_one"
    )

    print("\n[2/4] Building locality gazetteer")

    gazetteer = build_gazetteer(wards)

    print(f"Geocoded locality records: {len(gazetteer)}")

    print("\n[3/4] Extracting incident candidates")

    assessments = []
    candidates = []

    for row in tqdm(
        articles.to_dict("records"),
        desc="Incident extraction"
    ):

        assessment, extracted = extract_candidates(
            row, gazetteer
        )

        assessments.append(assessment)
        candidates.extend(extracted)

    review_columns = [
        "event_date_verified",
        "location_verified",
        "independent_validation_approved"
    ]

    articles = articles.drop(
        columns=review_columns,
        errors="ignore"
    ).merge(
        pd.DataFrame(assessments),
        on="article_id",
        how="left",
        validate="one_to_one"
    )

    candidate_columns = [
        "candidate_id", "article_id", "headline", "publisher",
        "source_url", "publication_date", "candidate_event_date",
        "candidate_locality", "candidate_ward_number",
        "longitude", "latitude", "coordinate_source",
        "spatial_precision", "evidence_sentence", "review_status",
        "event_date_verified", "location_verified",
        "independent_validation_approved"
    ]

    incidents = pd.DataFrame(
        candidates,
        columns=candidate_columns
    ).drop_duplicates(subset="candidate_id")

    print("\n[4/4] Saving evidence database")

    articles.drop(columns="article_text").to_parquet(
        BASE / "87_article_assessments.parquet",
        index=False
    )

    articles.drop(columns="article_text").to_csv(
        BASE / "87_article_assessments.csv",
        index=False
    )

    incidents.to_csv(
        BASE / "87_incident_candidates.csv",
        index=False
    )

    incidents.to_parquet(
        BASE / "87_incident_candidates.parquet",
        index=False
    )

    spatial_output = BASE / "87_incident_candidates.geojson"

    if not incidents.empty:

        geo = gpd.GeoDataFrame(
            incidents.copy(),
            geometry=gpd.points_from_xy(
                incidents.longitude,
                incidents.latitude
            ),
            crs=4326
        )

        geo.to_file(
            spatial_output,
            driver="GeoJSON"
        )

    else:
        save_json(spatial_output, {
            "type": "FeatureCollection",
            "features": []
        })

    unresolved = articles[
        articles["relevance_status"]
        != "INCIDENT_CANDIDATES_EXTRACTED"
    ]

    unresolved.drop(columns="article_text").to_csv(
        BASE / "87_unresolved_records.csv",
        index=False
    )

    summary = {
        "status": "CANDIDATE_EXTRACTION_COMPLETE",
        "input_news_records": len(inventory),
        "articles_retrieved": int(
            articles.retrieval_status.eq(
                "ARTICLE_RETRIEVED"
            ).sum()
        ),
        "retrieval_status_counts":
            articles.retrieval_status.value_counts().to_dict(),
        "relevance_status_counts":
            articles.relevance_status.value_counts().to_dict(),
        "gazetteer_records": len(gazetteer),
        "incident_candidates": len(incidents),
        "candidates_with_explicit_dates": int(
            incidents.candidate_event_date.notna().sum()
        ),
        "unresolved_articles": len(unresolved),
        "verified_flood_incidents": 0,
        "incident_deduplication_completed": False,
        "location_manually_verified": False,
        "independent_flood_validation": False,
        "synthetic_data_created": False,
        "elapsed_minutes": round(
            (time.perf_counter() - started) / 60, 2
        )
    }

    save_json(
        BASE / "87_verification_metadata.json",
        summary
    )

    print("\nRETRIEVAL STATUS")
    print(articles.retrieval_status.value_counts().to_string())

    print("\nRELEVANCE STATUS")
    print(articles.relevance_status.value_counts().to_string())

    print("\n" + "=" * 75)
    print("STEP 87 | EXECUTION SUMMARY")
    print("=" * 75)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("=" * 75)


if __name__ == "__main__":
    main()