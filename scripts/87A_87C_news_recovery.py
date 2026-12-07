from pathlib import Path
import sys
import re
import json
import time
import hashlib
from datetime import datetime, timezone
from urllib.parse import urlsplit, urljoin
from urllib.robotparser import RobotFileParser
from functools import lru_cache
from collections import Counter
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import *
import pandas as pd
import requests
import trafilatura
import dateparser
from bs4 import BeautifulSoup
from tqdm import tqdm

START = time.time()

OUT = PROCESSED / "news_intelligence"
CACHE = RAW / "news_intelligence" / "recovery_cache"

for p in [OUT, CACHE, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)

AGENT = "FloodWatchResearch/1.0"

session = requests.Session()
session.headers.update({"User-Agent": AGENT})

FLOOD = re.compile(
    r"\bflood(?:s|ed|ing)?\b|waterlog|water.log|"
    r"submerg|inundat|flash.flood",
    re.I
)

CITY = re.compile(r"guwahati|gauhati", re.I)

LOCALITIES = [
    "Anil Nagar", "Nabin Nagar", "Rukminigaon",
    "Rukmini Nagar", "Hatigaon", "Beltola",
    "Chandmari", "Zoo Road", "Zoo Tiniali",
    "Rajgarh", "Kahilipara", "Panjabari",
    "Hengrabari", "Maligaon", "Pandu",
    "Ambari", "Dispur", "Ganeshguri",
    "Basistha", "Basisthapur", "Beharbari",
    "Sijubari", "Wireless", "Six Mile",
    "Down Town", "Ulubari", "Paltan Bazar",
    "Fancy Bazar", "Bhangagarh", "Christian Basti",
    "Silpukhuri", "Bamunimaidam", "Noonmati",
    "Narengi", "Lokhra", "Garchuk", "Jalukbari",
    "Adabari", "Boragaon", "Fatasil Ambari",
    "Santipur", "Lachit Nagar", "Tarun Nagar",
    "Bharalumukh", "Uzan Bazar", "Mathgharia",
    "Satgaon", "Borbari", "VIP Road",
    "GS Road", "RG Baruah Road"
]

PUBLISHERS = [
    "https://assamtribune.com",
    "https://www.sentinelassam.com",
    "https://www.guwahatiplus.com",
    "https://nenow.in",
    "https://www.eastmojo.com",
    "https://www.indiatodayne.in"
]

failures = []
references = {}

def uid(value):
    return hashlib.sha256(
        value.encode()
    ).hexdigest()[:24]

def record_failure(stage, url, error):
    failures.append({
        "stage": stage,
        "url": url,
        "error": str(error)
    })

def add_reference(url, source, title="", date=""):

    if not isinstance(url, str):
        return

    if not url.startswith(("https://", "http://")):
        return

    if url not in references:
        references[url] = {
            "url": url,
            "discovery_source": source,
            "headline": str(title or ""),
            "discovery_date": str(date or "")
        }

@lru_cache(maxsize=128)
def robots(origin):

    try:
        r = session.get(
            origin + "/robots.txt",
            timeout=15,
            allow_redirects=False
        )

        if r.status_code == 404:
            return "ALLOW", []

        if r.status_code != 200:
            return None, []

        parser = RobotFileParser()
        parser.parse(r.text.splitlines())

        return parser, parser.site_maps() or []

    except Exception:
        return None, []

def permitted(url):

    p = urlsplit(url)
    origin = f"{p.scheme}://{p.netloc}"

    rules, _ = robots(origin)

    if rules == "ALLOW":
        return True

    return (
        rules is not None
        and rules.can_fetch(AGENT, url)
    )

def fetch(url, ttl_hours=168):

    if not permitted(url):
        raise PermissionError(
            "Robots permission unavailable or denied"
        )

    path = CACHE / f"{uid(url)}.bin"

    if path.exists():
        age = time.time() - path.stat().st_mtime

        if age < ttl_hours * 3600:
            return path.read_bytes()

    time.sleep(1)

    r = session.get(
        url,
        timeout=25,
        allow_redirects=False
    )

    if 300 <= r.status_code < 400:
        raise ValueError(
            "Redirect requires source review: "
            + str(r.headers.get("Location"))
        )

    r.raise_for_status()

    path.write_bytes(r.content)

    return r.content

print("=" * 72)
print("STEP 87A–87C | MULTI-SOURCE NEWS RECOVERY")
print("=" * 72)

# ============================================================
# 1. EXISTING INVENTORY AND FAILURE DIAGNOSTICS
# ============================================================

print("\n[1/6] Reviewing existing news inventory")

old = pd.read_parquet(
    OUT / "86_news_inventory.parquet"
)

for _, row in old.iterrows():

    for field in ["article_url", "discovery_url"]:

        url = row.get(field)

        if not isinstance(url, str):
            continue

        if "news.google.com" in url:
            continue

        add_reference(
            url,
            "existing_inventory",
            row.get("headline", ""),
            row.get("published_raw", "")
        )

diagnostics = []

for path in sorted(REPORTS.glob("87*.csv")):

    if "87ABC" in path.name:
        continue

    try:
        table = pd.read_csv(path)

        for col in table.columns:

            if any(
                x in col.lower()
                for x in ["status", "error", "failure"]
            ):

                counts = (
                    table[col].fillna("MISSING")
                    .astype(str).value_counts()
                )

                for value, count in counts.items():

                    diagnostics.append({
                        "file": path.name,
                        "field": col,
                        "value": value,
                        "count": int(count)
                    })

    except Exception as exc:
        record_failure("diagnostics", str(path), exc)

pd.DataFrame(diagnostics).to_csv(
    REPORTS / "87ABC_existing_diagnostics.csv",
    index=False
)

print("Existing direct references:", len(references))

# ============================================================
# 2. GDELT RECENT NEWS DISCOVERY
# ============================================================

print("\n[2/6] GDELT recent news discovery")

queries = [
    'Guwahati flood',
    'Guwahati waterlogging',
    'Guwahati "flash flood"'
]

gdelt_count = 0

for query in tqdm(queries, desc="GDELT"):

    try:
        url = requests.Request(
            "GET",
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params={
                "query": query,
                "mode": "artlist",
                "format": "json",
                "maxrecords": 250,
                "timespan": "3months"
            }
        ).prepare().url

        raw = fetch(url, ttl_hours=24)
        data = json.loads(raw)

        for article in data.get("articles", []):

            add_reference(
                article.get("url", ""),
                "gdelt_recent",
                article.get("title", ""),
                article.get("seendate", "")
            )

            gdelt_count += 1

        time.sleep(5)

    except Exception as exc:
        record_failure("gdelt", query, exc)

print("GDELT returned records:", gdelt_count)

# ============================================================
# 3. PUBLISHER SITEMAP DISCOVERY
# ============================================================

print("\n[3/6] Searching publisher sitemaps")

MAX_SITEMAPS_PER_PUBLISHER = 30

def tag_name(element):
    return element.tag.split("}")[-1]

def children(element, name):

    return [
        child for child in element
        if tag_name(child) == name
    ]

for domain in tqdm(PUBLISHERS, desc="Publishers"):

    _, declared = robots(domain)

    queue = list(dict.fromkeys(
        declared + [domain + "/sitemap.xml"]
    ))

    visited = set()

    while queue and len(visited) < MAX_SITEMAPS_PER_PUBLISHER:

        sitemap = queue.pop(0)

        if sitemap in visited:
            continue

        visited.add(sitemap)

        try:

            raw = fetch(sitemap)

            if raw[:2] == b"\x1f\x8b":
                import gzip
                raw = gzip.decompress(raw)

            root = ET.fromstring(raw)

            if tag_name(root) == "sitemapindex":

                links = []

                for entry in children(root, "sitemap"):

                    loc = children(entry, "loc")

                    if loc and loc[0].text:
                        links.append(loc[0].text)

                links.sort(
                    key=lambda x: (
                        not bool(re.search(
                            r"news|article|post|guwahati",
                            x, re.I
                        )),
                        x
                    )
                )

                queue.extend(links)

            elif tag_name(root) == "urlset":

                for entry in children(root, "url"):

                    loc = children(entry, "loc")

                    if not loc or not loc[0].text:
                        continue

                    url = loc[0].text

                    titles = [
                        x.text for x in entry.iter()
                        if tag_name(x) == "title"
                        and x.text
                    ]

                    title = " ".join(titles)

                    searchable = url.replace("-", " ") + " " + title

                    if CITY.search(searchable) and FLOOD.search(searchable):

                        add_reference(
                            url,
                            "publisher_sitemap",
                            title
                        )

        except Exception as exc:
            record_failure("sitemap", sitemap, exc)

print("Combined direct references:", len(references))

# ============================================================
# 4. ARTICLE EXTRACTION
# ============================================================

print("\n[4/6] Retrieving accessible publisher articles")

articles = []
archive_queue = []

for ref in tqdm(
    list(references.values()),
    desc="Article extraction"
):

    url = ref["url"]

    row = {
        **ref,
        "article_id": uid(url),
        "publisher": urlsplit(url).netloc,
        "publication_date_raw": "",
        "image_url": "",
        "image_reuse_authorised": False,
        "status": "",
        "locality_mentions": "",
        "event_date_candidates": "",
        "date_verified": False
    }

    try:

        if ".pdf" in urlsplit(url).path.lower():
            raise ValueError("PDF requires separate review")

        raw = fetch(url)

        soup = BeautifulSoup(raw, "html.parser")

        def meta(key):

            tag = (
                soup.find("meta", property=key)
                or soup.find("meta", attrs={"name": key})
            )

            return (
                str(tag.get("content", ""))
                if tag else ""
            )

        title = meta("og:title") or ref["headline"]

        body = trafilatura.extract(
            raw.decode("utf-8", errors="replace"),
            include_comments=False,
            include_tables=False,
            favor_precision=True
        ) or ""

        row["headline"] = title

        row["publication_date_raw"] = (
            meta("article:published_time")
            or meta("datePublished")
        )

        image = meta("og:image")

        row["image_url"] = (
            urljoin(url, image) if image else ""
        )

        if len(body) < 200:
            raise ValueError("Insufficient article text")

        combined = title + "\n" + body

        if not CITY.search(combined) or not FLOOD.search(combined):

            row["status"] = "IRRELEVANT"

        else:

            row["status"] = "RELEVANT_ARTICLE"

            locations = []

            for locality in LOCALITIES:

                if re.search(
                    r"(?<!\w)" + re.escape(locality) + r"(?!\w)",
                    combined,
                    re.I
                ):
                    locations.append(locality)

            row["locality_mentions"] = "|".join(locations)

            # Explicit date expressions only.
            # Do not substitute publication dates.

            month = (
                r"January|February|March|April|May|June|"
                r"July|August|September|October|November|December|"
                r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
            )

            pattern = (
                rf"\b\d{{1,2}}\s+(?:{month})\s+20\d{{2}}\b"
                rf"|\b(?:{month})\s+\d{{1,2}},?\s+20\d{{2}}\b"
                r"|\b20\d{2}-\d{2}-\d{2}\b"
            )

            dates = set()

            for match in re.finditer(
                pattern, body, re.I
            ):

                parsed = dateparser.parse(
                    match.group(),
                    settings={
                        "STRICT_PARSING": True,
                        "DATE_ORDER": "DMY"
                    }
                )

                if parsed and 2017 <= parsed.year <= 2026:
                    dates.add(parsed.date().isoformat())

            row["event_date_candidates"] = "|".join(
                sorted(dates)
            )

            # Store only short review context.
            # Full article text is not exported.

            sentences = re.split(
                r"(?<=[.!?])\s+|\n+", body
            )

            evidence = [
                sentence.strip()
                for sentence in sentences
                if FLOOD.search(sentence)
            ]

            row["review_context"] = (
                " ".join(evidence[:2])[:300]
            )

    except Exception as exc:

        row["status"] = "RETRIEVAL_UNRESOLVED"
        row["error"] = str(exc)

        record_failure("article", url, exc)

        if not isinstance(exc, PermissionError):
            archive_queue.append(url)

    articles.append(row)

df = pd.DataFrame(articles)

assert not df.empty, "No direct references available"

df.to_csv(
    OUT / "87ABC_recovered_articles.csv",
    index=False
)

df.to_parquet(
    OUT / "87ABC_recovered_articles.parquet",
    index=False
)

# ============================================================
# 5. ARCHIVE AVAILABILITY
# ============================================================

print("\n[5/6] Checking historical archive availability")

archive_records = []

# Availability checks only. No restricted content bypass.
# Limit requests to keep execution practical.

for url in tqdm(
    archive_queue[:40],
    desc="Archive availability"
):

    try:

        endpoint = requests.Request(
            "GET",
            "https://archive.org/wayback/available",
            params={"url": url}
        ).prepare().url

        data = json.loads(
            fetch(endpoint, ttl_hours=720)
        )

        closest = (
            data.get("archived_snapshots", {})
            .get("closest", {})
        )

        archive_records.append({
            "original_url": url,
            "archive_available": bool(
                closest.get("available", False)
            ),
            "archive_url": closest.get("url", ""),
            "archive_timestamp": closest.get("timestamp", ""),
            "status": "MANUAL_SOURCE_REVIEW_REQUIRED"
        })

    except Exception as exc:
        record_failure("archive", url, exc)

pd.DataFrame(
    archive_records,
    columns=[
        "original_url", "archive_available",
        "archive_url", "archive_timestamp", "status"
    ]
).to_csv(
    OUT / "87ABC_archive_references.csv",
    index=False
)

# ============================================================
# 6. INCIDENT VERIFICATION QUEUE
# ============================================================

print("\n[6/6] Preparing evidence verification queue")

candidates = []

for _, row in df.iterrows():

    if row["status"] != "RELEVANT_ARTICLE":
        continue

    for locality in row["locality_mentions"].split("|"):

        if not locality:
            continue

        candidates.append({
            "candidate_id": uid(
                row["url"] + "|" + locality
            ),
            "article_id": row["article_id"],
            "article_url": row["url"],
            "headline": row["headline"],
            "publisher": row["publisher"],
            "publication_date_raw": row["publication_date_raw"],
            "locality_candidate": locality,
            "date_candidates": row["event_date_candidates"],
            "image_url": row["image_url"],
            "review_context": row.get("review_context", ""),
            "verified_event_date": "",
            "verified_locality": "",
            "latitude": None,
            "longitude": None,
            "ward_number": None,
            "verification_status": "PENDING",
            "independent_validation_approved": False
        })

queue = pd.DataFrame(candidates)

if not queue.empty:

    queue = queue.drop_duplicates("candidate_id")

queue.to_csv(
    OUT / "87ABC_incident_verification_queue.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["stage", "url", "error"]
).to_csv(
    REPORTS / "87ABC_recovery_failures.csv",
    index=False
)

relevant = df[df.status.eq("RELEVANT_ARTICLE")]

metadata = {
    "status": "RECOVERY_AND_REVIEW_QUEUE_COMPLETE",
    "original_news_records": len(old),
    "direct_references_discovered": len(references),
    "gdelt_recent_records": gdelt_count,
    "article_status_counts": {
        str(k): int(v)
        for k, v in df.status.value_counts().items()
    },
    "relevant_articles": len(relevant),
    "articles_with_date_candidates": int(
        relevant.event_date_candidates.ne("").sum()
    ),
    "articles_with_locality_mentions": int(
        relevant.locality_mentions.ne("").sum()
    ),
    "photograph_references": int(
        relevant.image_url.ne("").sum()
    ),
    "incident_candidates": len(queue),
    "archive_checks_completed": len(archive_records),
    "archive_snapshots_available": sum(
        r["archive_available"] for r in archive_records
    ),
    "verified_flood_incidents": 0,
    "independent_flood_validation": False,
    "archive_completeness_verified": False,
    "synthetic_data_created": False,
    "scientific_adoption_hold_preserved": True,
    "elapsed_minutes": round(
        (time.time() - START) / 60, 2
    )
}

(REPORTS / "87ABC_recovery_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n" + "=" * 72)
print("STEP 87A–87C | EXECUTION SUMMARY")
print("=" * 72)

for key, value in metadata.items():
    print(f"{key}: {value}")

print("=" * 72)
