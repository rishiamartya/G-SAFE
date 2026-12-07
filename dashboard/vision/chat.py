import re
import json

import pandas as pd

from dashboard.vision.engine import (
    EVIDENCE, read_csv, CLASSES
)


def visual_answer(question):

    q = question.lower()

    if not re.search(
        r"photo|photograph|computer vision|visual evidence",
        q
    ):
        return None

    if re.search(
        r"\bsafe\b|evacuat|will .* flood|flood warning",
        q
    ):
        return None

    df = read_csv(EVIDENCE)

    base = {
        "engine": "Photographic evidence database",
        "plan": {"dataset": "visual_evidence"},
        "result": {}
    }

    if df.empty:

        return {
            **base,
            "text":
                "No authentic photographs have been "
                "analysed yet. Upload or approve "
                "photographic evidence first."
        }

    df = df[
        df.review_status.eq("ACCEPTED")
    ].copy()

    wards = [
        int(x) for x in re.findall(
            r"\bward\s+(\d+)\b", q
        )
    ]

    years = [
        int(x) for x in re.findall(
            r"\b20(?:1[7-9]|2[0-6])\b", q
        )
    ]

    if wards:

        df = df[
            df.ward_number.isin(wards)
            & df.location_verified.astype(str)
            .str.lower().eq("true")
        ]

    if years:

        dates = pd.to_datetime(
            df.event_date,
            errors="coerce"
        )

        df = df[
            dates.dt.year.isin(years)
            & df.date_verified.astype(str)
            .str.lower().eq("true")
        ]

    if df.empty:

        return {
            **base,
            "text":
                "No reviewed photographic evidence "
                "matches the requested filters. "
                "This does not establish flood absence."
        }

    counts = df.reviewed_severity.value_counts()

    lines = [
        "**Reviewed photographic flood evidence**",
        f"Matching photographs: {len(df)}"
    ]

    for code in sorted(counts.index):

        lines.append(
            f"- {CLASSES.get(int(code), 'Unassessable')}: "
            f"{int(counts[code])} photographs"
        )

    lines.append(
        "Photographic severity represents visible "
        "scene impact, not ward-wide flood severity."
    )

    fields = [
        "photo_id", "event_date",
        "locality", "ward_number",
        "reviewed_severity", "source_url"
    ]

    return {
        **base,
        "text": "\n\n".join(lines),
        "result": {
            "dataset": "visual_evidence",
            "source": str(EVIDENCE),
            "modified_utc": pd.Timestamp(
                EVIDENCE.stat().st_mtime,
                unit="s", tz="UTC"
            ).isoformat(),
            "total": len(df),
            "data": json.loads(
                df[fields].head(60).to_json(
                    orient="records"
                )
            )
        }
    }
