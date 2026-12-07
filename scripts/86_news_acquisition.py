from pathlib import Path
import sys
import json
import hashlib
import time
import re
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *
import requests
import pandas as pd
import feedparser
from bs4 import BeautifulSoup
from tqdm import tqdm

START = time.time()

DEST = RAW / "news_intelligence"
CACHE = DEST / "rss_cache"
OUT = PROCESSED / "news_intelligence"

for p in [DEST, CACHE, OUT, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)

AGENT = "FloodWatchResearch/1.0"
HEADERS = {"User-Agent": AGENT}

SEEDS = [
    "https://www.sentinelassam.com/cities/guwahati-city/guwahati-urban-flooding-grips-city-educational-institutions-disrupted",
    "https://timesofindia.indiatimes.com/city/guwahati/early-morning-rain-floods-city-again-leaves-several-areas-submerged/articleshow/122843140.cms",
    "https://timesofindia.indiatimes.com/city/guwahati/guwahati-waterlogged-again-people-stranded/articleshow/123928693.cms",
    "https://timesofindia.indiatimes.com/city/guwahati/guwahati-faces-waterlogging-traffic-disruptions-after-heavy-rain/articleshow/129960097.cms",
    "https://www.sentinelassam.com/cities/guwahati-city/heavy-rain-triggers-fresh-flooding-across-guwahati-city",
    "https://www.sentinelassam.com/cities/guwahati-city/night-rain-triggers-fresh-urban-flooding-in-guwahati-exposes-drainage-failures-again",
    "https://timesofindia.indiatimes.com/city/guwahati/rain-cripples-guwahati-again-residents-seek-lasting-fix/amp_articleshow/133070780.cms",
    "https://www.sentinelassam.com/cities/guwahati-city/guwahati-city-drowns-again-rain-exposes-drainage-failure",
    "https://m.nenow.in/article/assam/assam-over-1-70-lakh-affected-as-floods-worsen-guwahati-reels-under-heavy-rainwaterlogging/523064/amp",
    "https://www.guwahatiplus.com/storage/app/public/e_papers/178/vol-10-issue-34.pdf#page=2"
]

TERMS = [
    "Guwahati urban flood",
    "Guwahati flash flood",
    "Guwahati waterlogging",
    "Guwahati artificial flood",
    "Guwahati submerged roads",
    "Guwahati flood Anil Nagar",
    "Guwahati flood Rukminigaon",
    "Guwahati flood Hatigaon"
]

def uid(value):
    return hashlib.sha256(
        value.encode()
    ).hexdigest()[:24]

def clean(value):
    return BeautifulSoup(
        str(value or ""), "html.parser"
    ).get_text(" ", strip=True)

def normalise_title(value):
    return re.sub(
        r"\W+", " ", value.lower()
    ).strip()

# ------------------------------------------------------------
# 1. HISTORICAL RSS DISCOVERY
# ------------------------------------------------------------

jobs = []

for year in range(2017, 2027):
    for month in range(1, 13):

        start = pd.Timestamp(year, month, 1)
        end = start + pd.offsets.MonthBegin(1)

        if start.date() > datetime.now().date():
            continue

        for term in TERMS:
            query = (
                f"{term} "
                f"after:{start:%Y-%m-%d} "
                f"before:{end:%Y-%m-%d}"
            )
            jobs.append(query)

def discover(query):

    cache = CACHE / f"{uid(query)}.xml"

    try:
        if cache.exists():
            raw = cache.read_bytes()
        else:
            response = requests.get(
                "https://news.google.com/rss/search",
                params={
                    "q": query,
                    "hl": "en-IN",
                    "gl": "IN",
                    "ceid": "IN:en"
                },
                headers=HEADERS,
                timeout=30
            )

            response.raise_for_status()
            raw = response.content

            parsed = feedparser.parse(raw)

            if not parsed.feed:
                raise ValueError("Invalid RSS response")

            cache.write_bytes(raw)
            time.sleep(1)

        feed = feedparser.parse(raw)

        rows = []

        for item in feed.entries:

            title = clean(item.get("title"))

            if not title:
                continue

            source = item.get("source", {})

            rows.append({
                "discovery_url": item.get("link", ""),
                "headline": title,
                "publisher": source.get("title", ""),
                "publisher_url": source.get("href", ""),
                "published_raw": item.get("published", ""),
                "description": clean(
                    item.get("summary", "")
                )[:500],
                "discovery_query": query,
                "discovery_method": "google_news_rss",
                "retrieved_utc": datetime.now(
                    timezone.utc
                ).isoformat()
            })

        return rows, None

    except Exception as exc:
        return [], {
            "query": query,
            "error": str(exc)
        }

print("=" * 72)
print("STEP 86 | AUTHENTIC NEWS ACQUISITION")
print("=" * 72)

print("\n[1/4] Discovering historical news")

records = []
failures = []

with ThreadPoolExecutor(max_workers=3) as pool:

    for rows, error in tqdm(
        pool.map(discover, jobs),
        total=len(jobs),
        desc="Historical news queries"
    ):
        records.extend(rows)

        if error:
            failures.append(error)

# ------------------------------------------------------------
# 2. ADD VERIFIED SOURCE REFERENCES
# ------------------------------------------------------------

for url in SEEDS:

    records.append({
        "discovery_url": url,
        "headline": "",
        "publisher": urlsplit(url).netloc,
        "publisher_url": "",
        "published_raw": "",
        "description": "",
        "discovery_query": "",
        "discovery_method": "verified_seed_reference",
        "retrieved_utc": datetime.now(
            timezone.utc
        ).isoformat()
    })

df = pd.DataFrame(records)

assert not df.empty, "No news records acquired"

df = df[df.discovery_url.ne("")].copy()

df = df.drop_duplicates("discovery_url")

df["article_id"] = df.discovery_url.map(uid)

df["published_utc"] = pd.to_datetime(
    df["published_raw"],
    format="mixed",
    errors="coerce",
    utc=True
)

df["published_ist"] = (
    df.published_utc.dt.tz_convert("Asia/Kolkata")
)

df["headline_key"] = df.headline.map(
    normalise_title
)

nonempty = df.headline_key.ne("")

duplicate = (
    nonempty
    & df.duplicated(
        ["headline_key", "publisher"],
        keep="first"
    )
)

df = df.loc[~duplicate].copy()

print("\n[2/4] Unique discovered records:", len(df))

# ------------------------------------------------------------
# 3. DIRECT ARTICLE METADATA EXTRACTION
# ------------------------------------------------------------

print("\n[3/4] Extracting accessible source metadata")

def robots_allowed(url):

    parts = urlsplit(url)

    robots_url = (
        f"{parts.scheme}://{parts.netloc}/robots.txt"
    )

    try:
        r = requests.get(
            robots_url,
            headers=HEADERS,
            timeout=15
        )

        if r.status_code == 404:
            return True

        if r.status_code != 200:
            return False

        parser = RobotFileParser()
        parser.parse(r.text.splitlines())

        return parser.can_fetch(AGENT, url)

    except requests.RequestException:
        return False

def extract(url):

    result = {
        "article_id": uid(url),
        "article_url": url,
        "article_title": "",
        "article_description": "",
        "article_published_raw": "",
        "image_url": "",
        "image_caption": "",
        "image_reuse_authorised": False,
        "extraction_status": "PENDING"
    }

    try:

        if ".pdf" in urlsplit(url).path.lower():

            result["extraction_status"] = (
                "PDF_REFERENCE_REQUIRES_REVIEW"
            )
            return result

        if not robots_allowed(url):

            result["extraction_status"] = (
                "ROBOTS_OR_ACCESS_UNRESOLVED"
            )
            return result

        r = requests.get(
            url,
            headers=HEADERS,
            timeout=30,
            allow_redirects=False
        )

        if 300 <= r.status_code < 400:

            result["extraction_status"] = (
                "REDIRECT_REQUIRES_REVIEW"
            )
            return result

        r.raise_for_status()

        soup = BeautifulSoup(r.text, "html.parser")

        def meta(*keys):

            for key in keys:

                tag = (
                    soup.find(
                        "meta",
                        attrs={"property": key}
                    )
                    or soup.find(
                        "meta",
                        attrs={"name": key}
                    )
                )

                if tag and tag.get("content"):
                    return clean(tag["content"])

            return ""

        result["article_title"] = (
            meta("og:title", "twitter:title")
            or clean(
                soup.title.get_text()
                if soup.title else ""
            )
        )

        result["article_description"] = meta(
            "og:description", "description"
        )[:500]

        result["article_published_raw"] = meta(
            "article:published_time",
            "datePublished",
            "pubdate"
        )

        result["image_url"] = meta(
            "og:image", "twitter:image"
        )

        result["image_caption"] = meta(
            "og:image:alt", "twitter:image:alt"
        )

        result["extraction_status"] = (
            "METADATA_EXTRACTED"
            if result["article_title"]
            else "METADATA_UNAVAILABLE"
        )

        time.sleep(2)

    except Exception as exc:

        result["extraction_status"] = (
            "FAILED: " + str(exc)
        )

    return result

direct = []

for url in tqdm(SEEDS, desc="Direct source references"):
    direct.append(extract(url))

details = pd.DataFrame(direct)

df = df.merge(
    details,
    on="article_id",
    how="left"
)

df["extraction_status"] = (
    df.extraction_status.fillna(
        "RSS_DISCOVERED_ONLY"
    )
)

# Publication date is NOT the flood occurrence date.

df["event_date"] = pd.NaT
df["event_date_verified"] = False
df["location_verified"] = False
df["independent_validation_approved"] = False

# ------------------------------------------------------------
# 4. SAVE NEWS DATABASE AND QUALITY REPORTS
# ------------------------------------------------------------

print("\n[4/4] Saving news database")

df.to_csv(
    OUT / "86_news_inventory.csv",
    index=False
)

df.to_parquet(
    OUT / "86_news_inventory.parquet",
    index=False
)

details.to_csv(
    REPORTS / "86_direct_article_inventory.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["query", "error"]
).to_csv(
    REPORTS / "86_failed_queries.csv",
    index=False
)

df["publication_year"] = (
    df.published_ist.dt.year
)

annual = (
    df.groupby("publication_year")
    .size()
    .rename("discovered_articles")
    .reset_index()
)

annual.to_csv(
    REPORTS / "86_annual_news_inventory.csv",
    index=False
)

publishers = (
    df.groupby("publisher")
    .size()
    .rename("discovered_articles")
    .sort_values(ascending=False)
    .reset_index()
)

publishers.to_csv(
    REPORTS / "86_publisher_inventory.csv",
    index=False
)

metadata = {
    "status": "NEWS_DISCOVERY_COMPLETE",
    "historical_queries": len(jobs),
    "failed_queries": len(failures),
    "unique_news_records": len(df),
    "direct_seed_references": len(SEEDS),
    "direct_metadata_extracted": int(
        details.extraction_status.eq(
            "METADATA_EXTRACTED"
        ).sum()
    ),
    "records_with_rss_publication_date": int(
        df.published_utc.notna().sum()
    ),
    "image_references_available": int(
        details.image_url.ne("").sum()
    ),
    "verified_flood_incidents": 0,
    "geocoding_completed": False,
    "archive_completeness_verified": False,
    "independent_flood_validation": False,
    "synthetic_data_created": False,
    "images_downloaded": False,
    "elapsed_minutes": round(
        (time.time() - START) / 60, 2
    )
}

(REPORTS / "86_news_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nANNUAL NEWS INVENTORY")
print(annual.to_string(index=False))

print("\nTOP NEWS PUBLISHERS")
print(publishers.head(15).to_string(index=False))

print("\n" + "=" * 72)
print("STEP 86 | EXECUTION SUMMARY")
print("=" * 72)

for key, value in metadata.items():
    print(f"{key}: {value}")

print("=" * 72)
