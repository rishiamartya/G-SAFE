from dashboard.vision.chat import visual_answer
import re
import json

import pandas as pd

from dashboard.assistant.engine import (
    answer as original_answer,
    load,
    NOTICE
)

from dashboard.quality import (
    weather_context,
    source_inventory
)


def normalise(question):

    q = question.strip()

    q = re.sub(
        r"\bwards?\s+(\d+)\s+(?:and|vs\.?|versus)\s+(\d+)",
        r"Ward \1 and Ward \2",
        q,
        flags=re.I
    )

    return q


def contextual_question(question, history):

    q = normalise(question)

    if not history:
        return q

    if re.match(
        r"^(what about|how about|and|compare with|"
        r"same for|show me the same)\b",
        q, flags=re.I
    ):

        previous = history[-1]

        years = re.findall(
            r"\b(?:201[7-9]|202[0-6])\b", q
        )

        wards = re.findall(
            r"\bward\s+(\d+)\b",
            q, flags=re.I
        )

        if years:

            previous = re.sub(
                r"\b(?:201[7-9]|202[0-6])\b",
                "", previous
            )

        if wards:

            previous = re.sub(
                r"\bward\s+\d+\b",
                "", previous,
                flags=re.I
            )

        return previous.strip(" .?") + " " + q

    return q


def response(text, result=None, plan=None):

    return {
        "text": text,
        "engine": "Deterministic analytical tools",
        "result": result or {},
        "plan": plan or {}
    }


def ward_comparison(question):

    ids = sorted(set(
        int(x) for x in re.findall(
            r"\bward\s+(\d+)\b",
            question, flags=re.I
        )
    ))

    if len(ids) < 2:
        return None

    if any(x < 1 or x > 60 for x in ids):

        return response(
            "Ward numbers must be between 1 and 60."
        )

    q = question.lower()

    if "historical" in q or re.search(
        r"\b(?:201[7-9]|202[0-6])\b", q
    ):
        return None

    if "susceptibility" in q:

        name = "susceptibility"

        fields = [
            "ward_number",
            "refined_susceptibility_rank",
            "mean_occurrence_score",
            "high_relative_area_km2",
            "reliability_warning_pct"
        ]

    else:

        name = "exposure"

        fields = [
            "ward_number",
            "estimated_population_2026",
            "high_relative_population",
            "high_relative_road_km",
            "high_relative_building_area_m2",
            "high_relative_facilities"
        ]

    df, path = load(name)

    df = df[
        df.ward_number.isin(ids)
    ]

    fields = [c for c in fields if c in df]

    df = df[fields].sort_values("ward_number")

    records = json.loads(
        df.to_json(orient="records")
    )

    lines = [
        "**Ward comparison**",
        "The selected wards are compared using "
        "the existing spatial database."
    ]

    for row in records:

        lines.append(
            f"**Ward {row['ward_number']}**"
        )

        for k, v in row.items():

            if k == "ward_number":
                continue

            value = (
                f"{v:,.3f}"
                if isinstance(v, float)
                else str(v) if v is not None
                else "Unavailable"
            )

            lines.append(
                f"- {k.replace('_', ' ').title()}: {value}"
            )

    lines.append(
        "Relative susceptibility and exposure do not "
        "establish confirmed flood impact."
    )

    return response(
        "\n\n".join(lines),
        {
            "dataset": name,
            "label": "Ward comparison",
            "source": str(path),
            "modified_utc": pd.Timestamp(
                path.stat().st_mtime,
                unit="s", tz="UTC"
            ).isoformat(),
            "total": len(df),
            "sort": (
                "high_relative_population"
                if name == "exposure"
                else "refined_susceptibility_rank"
            ),
            "data": records
        },
        {"wards": ids, "dataset": name}
    )


def rainfall_answer(question):

    q = question.lower()

    duration = re.search(
        r"\b(3|6|12|24|48|72|168)[ -]*(?:hour|hr|h)",
        q
    )

    if "7-day" in q or "7 day" in q:
        hours = 168
    else:
        hours = int(duration.group(1)) if duration else 24

    if not any(x in q for x in [
        "forecast", "latest", "current",
        "recent", "next", "past", "last"
    ]):
        return None

    if not any(x in q for x in [
        "rain", "precipitation"
    ]):
        return None

    df, latest = weather_context()

    if df.empty:

        return response(
            "Weather data are currently unavailable."
        )

    period = (
        "forecast"
        if "forecast" in q or "next" in q
        else "recent_model_estimate"
    )

    selected = df[
        df.period.eq(period)
        & df.duration_hours.eq(hours)
    ]

    if selected.empty:
        return None

    row = selected.iloc[0]

    if row.complete_window:

        text = (
            f"The {hours}-hour "
            f"{period.replace('_', ' ')} rainfall "
            f"accumulation is **{row.rainfall_mm:.2f} mm**."
        )

    else:

        text = (
            f"The {hours}-hour rainfall total is unavailable. "
            f"Only {row.valid_hours} of {hours} "
            "required hourly values are available."
        )

    text += (
        f"\n\nWindow: {row.start_ist} to {row.end_ist}."
        "\n\nOpen-Meteo model data, not a validated flood forecast."
    )

    from config import LIVE

    path = LIVE / "63_hourly_weather.parquet"

    return response(
        text,
        {
            "dataset": "weather",
            "label": "Exact-window rainfall query",
            "source": str(path),
            "modified_utc": pd.Timestamp(
                path.stat().st_mtime,
                unit="s", tz="UTC"
            ).isoformat(),
            "total": len(selected),
            "data": json.loads(
                selected.to_json(orient="records")
            )
        },
        {
            "period": period,
            "duration_hours": hours
        }
    )


def answer(question, history=None, use_llm=True):

    visual = visual_answer(question)

    if visual is not None:
        return visual


    history = history or []

    q = contextual_question(
        question, history
    )

    lower = q.lower()

    if re.search(
        r"\b(safe|evacuat\w*|guarantee|"
        r"flood probability|flood warning|"
        r"will .* flood|will .* inundat\w*)\b",
        lower
    ):

        return original_answer(
            q, history, use_llm=False
        )

    if any(x in lower for x in [
        "source freshness",
        "data freshness",
        "data status",
        "last updated"
    ]):

        df = source_inventory()

        text = "**Source retrieval status**\n\n"

        text += "\n\n".join(
            f"- {r['Source']}: "
            f"{r['Retrieval quality']} · "
            f"{r['Retrieval timestamp']}"
            for _, r in df.iterrows()
        )

        return response(
            text + "\n\nRetrieval status is not flood validation."
        )

    try:

        if "compare" in lower:

            result = ward_comparison(q)

            if result is not None:
                return result

        result = rainfall_answer(q)

        if result is not None:
            return result

    except Exception as exc:

        return response(
            "The requested analytical operation "
            f"could not be completed: {exc}"
        )

    return original_answer(
        q,
        history=history,
        use_llm=use_llm
    )
