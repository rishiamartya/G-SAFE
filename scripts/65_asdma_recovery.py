import sys
import re
import hashlib
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, unquote

import requests
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW, REPORTS

DEST = RAW / "authentic_sources/asdma_nrsc_reports"
DEST.mkdir(parents=True, exist_ok=True)

SOURCES = [
    "https://asdma.gov.in/index.htm",
    "https://www.asdma.gov.in/",
    "https://www.onlineasdma.assam.gov.in/",
    "https://asdma.assam.gov.in/information-services/assam-flood-report-0"
]

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0"})

class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.href = None
        self.label = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self.href = attrs.get("href")
            self.label = ""
        if tag == "img" and self.href:
            self.label += " " + attrs.get("alt", "")

    def handle_data(self, data):
        if self.href:
            self.label += " " + data

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links.append((self.href, self.label.strip()))
            self.href = None

def links_from(url):
    r = session.get(url, timeout=(10, 25))
    r.raise_for_status()

    parser = Parser()
    parser.feed(r.text)

    return [
        (urljoin(r.url, href), label)
        for href, label in parser.links
    ]

print("=" * 65)
print("STEP 65 | ASDMA AUTOMATIC SOURCE RECOVERY")
print("=" * 65)

archives = set()
pdfs = set()
results = []

for url in SOURCES:
    try:
        links = links_from(url)
        print("[ACCESSIBLE]", url)

        for href, label in links:
            text = unquote(href + " " + label).lower()

            if re.search(r"inundation|nrsc|flood.report", text):
                if urlsplit(href).path.lower().endswith(".pdf"):
                    pdfs.add(href)
                elif urlsplit(href).scheme in ("http", "https"):
                    archives.add(href)

    except Exception as e:
        print("[UNAVAILABLE]", url, str(e))
        results.append({
            "source_url": url,
            "status": "ACCESS_UNRESOLVED",
            "error": str(e)
        })

print("\nRelevant archive links:", len(archives))

for url in sorted(archives)[:20]:
    print("[ARCHIVE]", url)

    try:
        for href, label in links_from(url):
            if urlsplit(href).path.lower().endswith(".pdf"):
                pdfs.add(href)
    except Exception as e:
        print("[FAILED]", str(e))

print("\nPublished PDF links:", len(pdfs))

for url in tqdm(sorted(pdfs), desc="Official reports"):
    name = unquote(Path(urlsplit(url).path).name)
    prefix = hashlib.sha256(url.encode()).hexdigest()[:10]
    path = DEST / f"{prefix}_{name}"
    temp = path.with_suffix(".pdf.part")

    try:
        if not path.exists():
            with session.get(
                url, stream=True, timeout=(15, 45)
            ) as r:
                r.raise_for_status()

                with temp.open("wb") as f:
                    for chunk in r.iter_content(262144):
                        if chunk:
                            f.write(chunk)

            with temp.open("rb") as f:
                assert f.read(5) == b"%PDF-", "Invalid PDF"

            temp.replace(path)

        with path.open("rb") as f:
            assert f.read(5) == b"%PDF-"

        results.append({
            "source_url": url,
            "path": str(path),
            "status": "ACQUIRED_REVIEW_REQUIRED",
            "size_bytes": path.stat().st_size,
            "guwahati_coverage_verified": False,
            "training_labels_approved": False
        })

        print("[PASS]", name)

    except Exception as e:
        temp.unlink(missing_ok=True)

        results.append({
            "source_url": url,
            "status": "FAILED",
            "error": str(e)
        })

        print("[FAILED]", name, str(e))

df = pd.DataFrame(results)

df.to_csv(
    REPORTS / "65_asdma_recovery_inventory.csv",
    index=False
)

pd.DataFrame({
    "archive_url": sorted(archives)
}).to_csv(
    REPORTS / "65_asdma_discovered_archives.csv",
    index=False
)

print("\n" + "=" * 65)
print("ASDMA RECOVERY COMPLETE")
print("Discovered archives:", len(archives))
print("Discovered PDF links:", len(pdfs))

if not df.empty:
    print(df.status.value_counts().to_string())

print("Independent flood validation: PENDING")
print("Synthetic data created: NO")
print("=" * 65)
