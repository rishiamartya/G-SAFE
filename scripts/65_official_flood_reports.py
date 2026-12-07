import sys
import re
import time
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

URL = "https://asdma.assam.gov.in/resource/inundation-mapping-nrsc"

session = requests.Session()

class Links(HTMLParser):

    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            if href:
                self.links.append(href)

print("=" * 65)
print("STEP 65 | OFFICIAL ASDMA-NRSC FLOOD REPORTS")
print("=" * 65)

r = session.get(URL, timeout=(20, 60))
r.raise_for_status()

(DEST / "source_catalog.html").write_text(r.text)

parser = Links()
parser.feed(r.text)

links = sorted({
    urljoin(r.url, href)
    for href in parser.links
    if urlsplit(href).path.lower().endswith(".pdf")
})

print("Published PDF links:", len(links))

results = []

for url in tqdm(links, desc="Official flood reports"):

    name = unquote(Path(urlsplit(url).path).name)
    prefix = hashlib.sha256(url.encode()).hexdigest()[:10]
    path = DEST / f"{prefix}_{name}"
    temp = path.with_suffix(".pdf.part")

    try:

        cached = False

        if path.exists():
            with path.open("rb") as f:
                cached = f.read(5) == b"%PDF-"

        if not cached:

            with session.get(
                url, stream=True, timeout=(20, 90)
            ) as response:

                response.raise_for_status()

                with temp.open("wb") as f:
                    for chunk in response.iter_content(262144):
                        if chunk:
                            f.write(chunk)

            with temp.open("rb") as f:
                assert f.read(5) == b"%PDF-", "Not a PDF"

            temp.replace(path)

        results.append({
            "file": str(path),
            "source_url": url,
            "publisher": "ASDMA / NRSC",
            "size_bytes": path.stat().st_size,
            "status": "CACHED" if cached else "ACQUIRED",
            "guwahati_coverage_verified": False,
            "pixel_labels_approved": False
        })

        print("[PASS]", name)

    except Exception as error:

        temp.unlink(missing_ok=True)

        results.append({
            "source_url": url,
            "status": "FAILED",
            "error": str(error)
        })

        print("[FAILED]", name, error)

    pd.DataFrame(results).to_csv(
        REPORTS / "65_official_flood_reports.csv",
        index=False
    )

    time.sleep(1)

df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("OFFICIAL FLOOD REPORT ACQUISITION")
print("Published links:", len(links))

if not df.empty:
    print(df.status.value_counts().to_string())

print("Independent pixel validation: PENDING")
print("Synthetic data created: NO")
print("Outputs:", DEST)
print("=" * 65)
