from pathlib import Path
from datetime import datetime, timezone
import sys
import time
import json
import subprocess
import hashlib
import fcntl

import pandas as pd
import feedparser
import requests

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from config import ROOT, LIVE, PROCESSED

DB = PROCESSED / "news_intelligence"

DB.mkdir(parents=True, exist_ok=True)
LIVE.mkdir(parents=True, exist_ok=True)

def stamp():

    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def refresh_live(force=False):

    with open(LIVE / "96_refresh.lock", "w") as lock:

        try:
            fcntl.flock(
                lock,
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )

        except BlockingIOError:
            print("Live refresh already running.")
            return

        started = stamp()

        atomic_json(
            LIVE / "96_refresh_status.json",
            {
                "status": "RUNNING",
                "started_utc": started
            }
        )

        try:

            cmd = [
                sys.executable,
                str(ROOT / "scripts/63_live_surveillance.py")
            ]

            if force:
                cmd.append("--force")

            result = subprocess.run(
                cmd,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=300
            )

            (LIVE / "96_refresh.log").write_text(
                result.stdout + "\n" + result.stderr
            )

            atomic_json(
                LIVE / "96_refresh_status.json",
                {
                    "status": (
                        "PROCESS_COMPLETE"
                        if result.returncode == 0
                        else "FAILED"
                    ),
                    "started_utc": started,
                    "finished_utc": stamp(),
                    "returncode": result.returncode
                }
            )

        except Exception as exc:

            atomic_json(
                LIVE / "96_refresh_status.json",
                {
                    "status": "FAILED",
                    "finished_utc": stamp(),
                    "error": str(exc)
                }
            )


def refresh_news():

    rows = []
    failures = []

    for query in [
        "Guwahati flood when:7d",
        "Guwahati waterlogging when:7d"
    ]:

        try:

            response = requests.get(
                "https://news.google.com/rss/search",
                params={
                    "q": query,
                    "hl": "en-IN",
                    "gl": "IN",
                    "ceid": "IN:en"
                },
                timeout=30
            )

            response.raise_for_status()

            feed = feedparser.parse(response.content)

            for entry in feed.entries:

                url = entry.get("link", "")

                if not url:
                    continue

                rows.append({
                    "article_id": hashlib.sha256(
                        url.encode()
                    ).hexdigest()[:24],
                    "headline": entry.get("title", ""),
                    "publisher": entry.get(
                        "source", {}
                    ).get("title", ""),
                    "publication_date_raw": entry.get(
                        "published", ""
                    ),
                    "url": url,
                    "retrieved_utc": stamp(),
                    "status": "UNVERIFIED_RSS_DISCOVERY"
                })

            time.sleep(1)

        except Exception as exc:
            failures.append(str(exc))

    path = DB / "96_recent_news_discovery.csv"

    if len(failures) < 2:

        df = pd.DataFrame(
            rows,
            columns=[
                "article_id", "headline", "publisher",
                "publication_date_raw", "url",
                "retrieved_utc", "status"
            ]
        ).drop_duplicates("article_id")

        tmp = path.with_suffix(".tmp")

        df.to_csv(tmp, index=False)
        tmp.replace(path)

    atomic_json(
        DB / "96_news_refresh_status.json",
        {
            "retrieved_utc": stamp(),
            "records": len(rows),
            "failures": failures,
            "verified_incidents": 0,
            "status": (
                "FAILED" if len(failures) == 2
                else "PARTIAL" if failures
                else "DISCOVERY_COMPLETE"
            )
        }
    )


if __name__ == "__main__":

    if "--once" in sys.argv:

        refresh_live(force=True)

    else:

        last_news = 0

        print(
            "FloodWatch refresh service started.",
            flush=True
        )

        while True:

            refresh_live()

            if time.monotonic()-last_news >= 1800 or last_news == 0:

                refresh_news()
                last_news = time.monotonic()

            time.sleep(300)
