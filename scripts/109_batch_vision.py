import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import requests
from tqdm import tqdm

from dashboard.vision.engine import (
    CATALOGUE, read_csv,
    analyse_photo, integrate
)

df = read_csv(CATALOGUE)

if df.empty:

    print("No photographic candidates available.")
    raise SystemExit(0)

approved = df[
    df.inference_authorised.astype(str)
    .str.lower().eq("true")
    & df.provider.eq("Wikimedia Commons")
].copy()

print(
    "Rights-reviewed Commons candidates:",
    len(approved)
)

session = requests.Session()

session.headers.update({
    "User-Agent":
        "FloodWatchGuwahatiResearch/1.0"
})

for _, row in tqdm(
    approved.iterrows(),
    total=len(approved),
    desc="Visual inference"
):

    try:

        url = str(row.image_url)

        parsed = urlparse(url)

        if (
            parsed.scheme != "https"
            or parsed.hostname != "upload.wikimedia.org"
        ):
            raise ValueError("Unsupported image host.")

        with session.get(
            url,
            stream=True,
            timeout=60,
            allow_redirects=False
        ) as r:

            r.raise_for_status()

            chunks = []
            size = 0

            for chunk in r.iter_content(65536):

                size += len(chunk)

                if size > 25 * 1024 * 1024:
                    raise ValueError("Image too large.")

                chunks.append(chunk)

        result = analyse_photo(
            b"".join(chunks),
            {
                "source_url": row.source_url,
                "photographer": row.photographer,
                "licence": row.licence,
                "event_date": None,
                "locality": "Guwahati candidate",
                "longitude": None,
                "latitude": None,
                "location_verified": False,
                "date_verified": False,
                "inference_authorised": True,
                "display_authorised":
                    str(row.display_authorised)
                    .lower() == "true"
            }
        )

        print(
            result["photo_id"],
            result["severity_label"]
        )

    except Exception as exc:

        print(
            f"WARN | {row.source_id}: {exc}"
        )

print(integrate())
