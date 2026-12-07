import sys
import re
import time
import html
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import requests
import pandas as pd
from tqdm import tqdm

from dashboard.vision.engine import (
    CATALOGUE, atomic_csv, read_csv
)

API = "https://commons.wikimedia.org/w/api.php"

session = requests.Session()

session.headers.update({
    "User-Agent":
        "FloodWatchGuwahatiResearch/1.0 "
        "(academic flood evidence discovery)"
})

QUERIES = [
    "Guwahati flood",
    "Guwahati floods",
    "Guwahati waterlogging",
    "Gauhati flood",
    "Guwahati urban flooding"
]

rows = []


def clean(value):

    return html.unescape(
        re.sub(
            r"<[^>]+>", "",
            str(value or "")
        )
    ).strip()


for query in tqdm(
    QUERIES, desc="Discovering Commons photographs"
):

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "format": "json"
    }

    try:

        r = session.get(
            API, params=params, timeout=60
        )

        r.raise_for_status()

        pages = r.json().get(
            "query", {}
        ).get("pages", {})

        for page in pages.values():

            info = page.get("imageinfo", [{}])[0]

            if not info.get("mime", "").startswith("image/"):
                continue

            meta = info.get("extmetadata", {})

            def get(key):

                return clean(
                    meta.get(key, {}).get("value", "")
                )

            title = page.get("title", "")
            description = get("ImageDescription")

            text = (
                title + " " + description
            ).lower()

            if not re.search(
                r"\b(guwahati|gauhati)\b", text
            ):
                continue

            if not re.search(
                r"flood|waterlog|inundat", text
            ):
                continue

            licence = get("LicenseShortName")

            rows.append({
                "source_id":
                    "COMMONS_" + str(page["pageid"]),
                "provider": "Wikimedia Commons",
                "title": title,
                "description": description,
                "source_url": info.get(
                    "descriptionurl", ""
                ),
                "image_url": info.get("url", ""),
                "photographer": get("Artist"),
                "licence": licence,
                "licence_url": get("LicenseUrl"),
                "source_date": get("DateTimeOriginal"),
                "location_scope": "City candidate",
                "review_status": "PENDING",
                "inference_authorised": False,
                "display_authorised": False
            })

        time.sleep(1)

    except Exception as exc:

        print(
            f"WARN | {query}: {exc}"
        )

for asset, description in [
    (
        "2288210991",
        "Street inundation with pedestrians, "
        "Guwahati, 4 August 2026"
    ),
    (
        "2288211136",
        "Residents wading through street floodwater, "
        "Guwahati, 4 August 2026"
    )
]:

    rows.append({
        "source_id": "GETTY_" + asset,
        "provider": "Getty Images",
        "title": "Guwahati flood photographic reference",
        "description": description,
        "source_url":
            "https://www.gettyimages.in/detail/news-photo/"
            "india-weather-flood-news-photo/" + asset,
        "image_url": "",
        "photographer": "Biju Boro / AFP",
        "licence": "Commercial editorial rights",
        "licence_url": "",
        "source_date": "2026-08-04",
        "location_scope": "City only",
        "review_status": "RIGHTS_REQUIRED",
        "inference_authorised": False,
        "display_authorised": False
    })

old = read_csv(CATALOGUE)

df = pd.concat(
    [old, pd.DataFrame(rows)],
    ignore_index=True
).drop_duplicates(
    "source_id", keep="first"
)

atomic_csv(df, CATALOGUE)

print("\nSTEP 108 | PHOTOGRAPHIC SOURCE CATALOGUE")

print(
    df.groupby("provider").size().to_string()
)

print("Total candidates:", len(df))
print("Getty image downloads: 0")
print("Catalogue:", CATALOGUE)
