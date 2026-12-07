import os
import re
import json
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st

from config import REPORTS, PROCESSED, LIVE

MODEL = os.getenv("G-SAFE_LLM", "qwen2.5:3b")
URL = "http://127.0.0.1:11434"
NEWS = PROCESSED / "news_intelligence"

NOTICE = (
    "Experimental research evidence. Not a validated "
    "flood forecast, warning or safety assessment."
)

CATALOGUE = {
    "historical": REPORTS / "84_annual_scenario_summary.csv",
    "historical_ward": REPORTS / "84_annual_ward_scenarios.csv",
    "events": REPORTS / "84_historical_event_catalogue.csv",
    "susceptibility": REPORTS / "73_refined_ward_susceptibility.csv",
    "shap": REPORTS / "71_shap_importance.csv",
    "models": REPORTS / "70_model_comparison.csv",
    "exposure": REPORTS / "82_integrated_ward_exposure.csv",
    "population": REPORTS / "80_population_exposure_2017_2026.csv",
    "city_exposure": REPORTS / "82_citywide_exposure_summary.csv",
    "rainfall": REPORTS / "83_rainfall_thresholds.csv",
    "weather": LIVE / "63_hourly_weather.parquet",
    "sentinel": LIVE / "63_recent_sentinel1.csv",
    "imerg": LIVE / "63_satellite_rainfall.csv",
    "news": NEWS / "89_ground_incidents.parquet",
    "comparison": NEWS / "89_satellite_news_comparison.csv",
    "recent_news": NEWS / "96_recent_news_discovery.csv"
}

SORT = {
    "historical": "year",
    "historical_ward": "candidate_union_area_km2",
    "events": "candidate_detection_area_km2",
    "susceptibility": "refined_susceptibility_rank",
    "shap": "importance_pct",
    "exposure": "high_relative_population",
    "population": "estimated_population",
    "rainfall": "duration_hours"
}

LABELS = {
    "historical": "Historical annual SAR candidate detections",
    "historical_ward": "Ward-level historical SAR evidence",
    "events": "Historical Sentinel-1 acquisitions",
    "susceptibility": "Relative susceptibility ranking",
    "shap": "XGB SHAP predictor importance",
    "models": "Spatial cross-validation performance",
    "exposure": "Estimated population and mapped asset exposure",
    "population": "WorldPop population exposure estimates",
    "city_exposure": "Citywide relative susceptibility exposure",
    "rainfall": "Historical wet-monsoon rainfall percentiles",
    "weather": "Open-Meteo estimates and forecasts",
    "sentinel": "Recent Sentinel-1 inventory",
    "imerg": "GPM IMERG satellite rainfall",
    "news": "News-derived incident candidates",
    "comparison": "Experimental SAR-news comparisons",
    "recent_news": "Unverified recent RSS discoveries"
}

@st.cache_data(show_spinner=False, max_entries=32)
def cached_read(path, modified):
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load(name):
    path = CATALOGUE[name]

    if not path.exists():
        alternate = path.with_suffix(
            ".csv" if path.suffix == ".parquet" else ".parquet"
        )
        if alternate.exists():
            path = alternate

    if not path.exists():
        raise FileNotFoundError(path.name)

    return cached_read(
        str(path), path.stat().st_mtime_ns
    ), path


def available():
    try:
        r = requests.get(URL + "/api/tags", timeout=3)
        r.raise_for_status()
        return any(
            m.get("name") == MODEL
            for m in r.json().get("models", [])
        )
    except Exception:
        return False


def fallback(question):
    q = question.lower()

    if "shap" in q or "predictor" in q or "factor" in q:
        name = "shap"
    elif any(x in q for x in [
        "rmse", "accuracy", "model performance", "cross-validation"
    ]):
        name = "models"
    elif ("news" in q or "reported" in q) and (
        "sar" in q or "satellite" in q
    ):
        name = "comparison"
    elif "latest news" in q or "recent news" in q:
        name = "recent_news"
    elif any(x in q for x in [
        "news", "reported", "incident", "article", "waterlogging"
    ]):
        name = "news"
    elif "imerg" in q or "satellite rainfall" in q:
        name = "imerg"
    elif "recent sentinel" in q or "latest satellite" in q:
        name = "sentinel"
    elif "percentile" in q or "threshold" in q:
        name = "rainfall"
    elif any(x in q for x in [
        "weather", "forecast", "temperature",
        "humidity", "wind", "pressure", "latest rainfall"
    ]):
        name = "weather"
    elif any(x in q for x in [
        "population", "road", "building", "facilit", "exposure"
    ]):
        name = "exposure"
    elif "susceptibility" in q or "vulnerable" in q:
        name = "susceptibility"
    elif "acquisition" in q or "event" in q:
        name = "events"
    elif "historical" in q or re.search(r"\b20(?:1[7-9]|2[0-6])\b", q):
        name = "historical_ward" if "ward" in q else "historical"
    elif "rainfall" in q:
        name = "weather"
    else:
        name = "unsupported"

    years = [
        int(y) for y in re.findall(
            r"\b(?:201[7-9]|202[0-6])\b", q
        )
    ]

    wards = [
        int(w) for w in re.findall(
            r"\bward\s*(?:no\.?\s*)?(\d{1,2})\b", q
        )
    ]

    top = re.search(r"\btop\s+(\d+)\b", q)

    sort = SORT.get(name)

    if name == "exposure":
        if "road" in q:
            sort = "high_relative_road_km"
        elif "building" in q:
            sort = "high_relative_building_area_m2"
        elif "facilit" in q:
            sort = "high_relative_facilities"

    locality = ""

    if name in ("news", "comparison"):
        try:
            df, _ = load(name)
            col = next(
                c for c in ["locality_candidate", "locality"]
                if c in df
            )
            places = sorted(
                df[col].dropna().astype(str).unique(),
                key=len, reverse=True
            )
            locality = next(
                (p for p in places if p.lower() in q), ""
            )
        except Exception:
            pass

    return {
        "dataset": name,
        "years": years,
        "wards": wards,
        "locality": locality,
        "sort": sort,
        "ascending": name in [
            "historical", "susceptibility", "rainfall"
        ],
        "limit": int(top.group(1)) if top else 10
    }


def plan_query(question, history, use_llm):
    default = fallback(question)

    if not use_llm or not available():
        return default, "Deterministic"

    schema = {}

    for name in CATALOGUE:
        try:
            df, _ = load(name)
            schema[name] = {
                "description": LABELS[name],
                "columns": df.columns.tolist()
            }
        except Exception:
            pass

    system = """
You are a read-only query planner for G-SAFE.
Return only a JSON object containing:
dataset, years, wards, locality, sort, ascending, limit.
Choose one supplied dataset or unsupported.
Years and wards are integer arrays.
Use only existing column names for sort.
Use ascending=true for susceptibility rank.
Use descending order for highest exposure or SHAP importance.
For annual comparisons use historical.
For historical ward comparisons use historical_ward.
Do not invent datasets or execute code.
Preserve explicit filters in the user's question.
Recent questions can clarify follow-ups.
"""

    try:
        r = requests.post(
            URL + "/api/chat",
            json={
                "model": MODEL,
                "stream": False,
                "format": "json",
                "messages": [
                    {
                        "role": "system",
                        "content": system + json.dumps(schema)
                    },
                    {
                        "role": "user",
                        "content": json.dumps({
                            "question": question,
                            "history": history[-3:],
                            "suggested_plan": default
                        })
                    }
                ],
                "options": {
                    "temperature": 0,
                    "num_ctx": 8192,
                    "num_predict": 300
                },
                "keep_alive": "5m"
            },
            timeout=90
        )

        r.raise_for_status()

        plan = json.loads(
            r.json()["message"]["content"]
        )

        if not isinstance(plan, dict):
            raise ValueError("Invalid plan")

        if plan.get("dataset") not in CATALOGUE:
            return default, "Deterministic fallback"

        if default["dataset"] != "unsupported":
            plan["dataset"] = default["dataset"]

        for field in ["years", "wards", "locality"]:
            if default.get(field):
                plan[field] = default[field]

        if re.search(r"\btop\s+\d+", question.lower()):
            plan["limit"] = default["limit"]

        if default.get("sort"):
            plan["sort"] = default["sort"]
            plan["ascending"] = default["ascending"]

        return plan, "Local Ollama + Python"

    except Exception:
        return default, "Deterministic fallback"


def weather_summary(df):
    df = df.copy()

    df["time"] = pd.to_datetime(
        df.time, utc=True, errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

    df = df.dropna(subset=["time"])

    cutoff = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).floor("h")

    rows = []

    for period in ["recent_model_estimate", "forecast"]:
        part = df[df.period.eq(period)]

        values = pd.to_numeric(
            part.set_index("time").precipitation,
            errors="coerce"
        )

        values = values[
            ~values.index.duplicated(keep=False)
        ]

        values = values.where(values.ge(0))

        for h in [3, 6, 12, 24, 48, 72]:
            start = (
                cutoff + pd.Timedelta(hours=1)
                if period == "forecast"
                else cutoff - pd.Timedelta(hours=h-1)
            )

            expected = pd.date_range(
                start=start, periods=h, freq="h"
            )

            window = values.reindex(expected)
            complete = bool(window.notna().all())

            rows.append({
                "period": period,
                "duration_hours": h,
                "rainfall_mm": (
                    round(float(window.sum()), 3)
                    if complete else None
                ),
                "valid_hours": int(window.notna().sum()),
                "complete_window": complete,
                "start_ist": str(expected[0]),
                "end_ist": str(expected[-1])
            })

    latest = df[
        df.period.eq("recent_model_estimate")
        & df.time.le(cutoff)
    ].sort_values("time").tail(1)

    fields = [
        "time", "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m", "surface_pressure"
    ]

    return pd.DataFrame(rows), latest[
        [c for c in fields if c in latest]
    ]


def execute(plan):
    name = plan.get("dataset")

    if name not in CATALOGUE:
        return {"error": "No supported database query identified."}

    try:
        df, path = load(name)
        df = df.copy()

        extra = []
        filters = []

        years = plan.get("years", [])
        wards = plan.get("wards", [])

        if not isinstance(years, list):
            years = []

        if not isinstance(wards, list):
            wards = []

        years = [int(y) for y in years]
        wards = [int(w) for w in wards]

        if years:
            if "year" in df:
                df = df[
                    pd.to_numeric(
                        df.year, errors="coerce"
                    ).isin(years)
                ]
            else:
                date = next(
                    (c for c in [
                        "proposed_event_date",
                        "publication_date", "date_ist"
                    ] if c in df), None
                )

                if date is None:
                    raise ValueError(
                        "Dataset does not support year filtering."
                    )

                df = df[
                    pd.to_datetime(
                        df[date], errors="coerce"
                    ).dt.year.isin(years)
                ]

            filters.append(f"Years: {years}")

        if wards:
            if "ward_number" not in df:
                raise ValueError("Ward field unavailable.")

            df = df[
                pd.to_numeric(
                    df.ward_number, errors="coerce"
                ).isin(wards)
            ]

            filters.append(f"Wards: {wards}")

        locality = str(
            plan.get("locality") or ""
        ).strip()

        if locality:
            col = next(
                (c for c in [
                    "locality_candidate", "locality"
                ] if c in df), None
            )

            if col is None:
                raise ValueError("Locality field unavailable.")

            df = df[
                df[col].fillna("").astype(str).str.contains(
                    locality, case=False, regex=False
                )
            ]

            filters.append(f"Locality: {locality}")

        if name == "weather":
            df, latest = weather_summary(df)
            extra = json.loads(
                latest.to_json(
                    orient="records", date_format="iso"
                )
            )

        if name == "imerg":
            if "complete" in df:
                valid = df.complete.astype(str).str.lower().isin(
                    ["true", "1"]
                )

                for c in df.columns:
                    if "rainfall" in c and c.endswith("_mm"):
                        df.loc[~valid, c] = float("nan")
            else:
                return {
                    "error": "IMERG completeness field unavailable. "
                    "Rainfall totals withheld."
                }

        sort = plan.get("sort")

        if not isinstance(sort, str) or sort not in df:
            sort = SORT.get(name)

        if sort in df:
            ascending = plan.get("ascending", False)
            if not isinstance(ascending, bool):
                ascending = False

            df = df.sort_values(
                sort, ascending=ascending
            )

        total = len(df)

        limit = max(1, min(60, int(plan.get("limit", 10))))

        if name == "weather":
            limit = 12

        df = df.head(limit)

        return {
            "dataset": name,
            "label": LABELS[name],
            "source": str(path),
            "modified_utc": datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc
            ).isoformat(),
            "total": total,
            "filters": filters,
            "sort": sort,
            "data": json.loads(
                df.to_json(
                    orient="records", date_format="iso"
                )
            ),
            "latest_weather": extra
        }

    except Exception as exc:
        return {"error": str(exc)}


def answer(question, history=None, use_llm=True):
    q = question.lower()

    if re.search(
        r"\b(safe|evacuat\w*|guarantee|flood probability|"
        r"will it flood|will .* flood|flood warning)\b", q
    ):
        return {
            "text": (
                "G-SAFE cannot establish present safety, "
                "issue evacuation instructions or provide validated "
                "flood warnings. Consult official disaster-management "
                "and meteorological advisories."
            ),
            "engine": "Scientific safety gate",
            "result": {},
            "plan": {}
        }

    plan, engine = plan_query(
        question, history or [], use_llm
    )

    result = execute(plan)

    if "error" in result:
        text = result["error"]

    elif not result["data"]:
        text = "No matching records were found."

    else:
        name = result["dataset"]

        lines = [
            f"**{result['label']}**",
            f"Showing {len(result['data'])} of "
            f"{result['total']} matching records."
        ]

        if result["filters"]:
            lines.append(" · ".join(result["filters"]))

        fields = [
            "year", "ward_number", "feature", "model",
            "locality_candidate", "locality", "headline",
            "period", "duration_hours", "rainfall_mm",
            "candidate_union_area_km2",
            "candidate_detection_area_km2",
            "refined_susceptibility_rank",
            "importance_pct", "comparison_status"
        ]

        if result["sort"]:
            fields.append(result["sort"])

        fields = list(dict.fromkeys(fields))

        records = result["data"]

        if name == "weather":
            duration = re.search(
                r"\b(3|6|12|24|48|72)[ -]*(?:hour|hr|h)", q
            )

            if duration:
                records = [
                    r for r in records
                    if r["duration_hours"] == int(duration.group(1))
                ]

            if "forecast" in q:
                records = [
                    r for r in records
                    if r["period"] == "forecast"
                ]

        for row in records[:5]:
            values = []

            for k in fields:
                if k not in row:
                    continue

                v = row[k]

                if v is None:
                    v = "Unavailable"
                elif isinstance(v, float):
                    v = f"{v:,.3f}"

                values.append(
                    f"{k.replace('_', ' ')}: {v}"
                )

            if values:
                lines.append("- " + " · ".join(values))

        if name == "historical" and len(result["data"]) == 2:
            a, b = sorted(
                result["data"], key=lambda r: r["year"]
            )

            x = a.get("candidate_union_area_km2")
            y = b.get("candidate_union_area_km2")

            if x is not None and y is not None and x > 0:
                change = 100 * (y-x)/x

                lines.append(
                    f"Candidate union area change from "
                    f"{a['year']} to {b['year']}: "
                    f"{change:+.2f}%."
                )

        caveats = {
            "historical": "Annual cumulative candidate detections, not confirmed or simultaneous inundation.",
            "historical_ward": "Experimental SAR candidate evidence.",
            "susceptibility": "Relative ranking, not flood probability.",
            "shap": "SHAP explains the primary XGB model only.",
            "exposure": "Relative susceptibility overlap, not confirmed affected assets.",
            "news": "News-derived candidates; precise flood locations remain unverified.",
            "comparison": "No positive same-day corroboration established in the existing comparison.",
            "weather": "Model estimates and forecasts, not station observations. Incomplete windows are withheld.",
            "rainfall": "Historical percentiles, not validated flood warning thresholds.",
            "models": "Performance against experimental SAR detection targets, not independent flood validation."
        }

        lines.append(caveats.get(name, NOTICE))

        text = "\n\n".join(lines)

    return {
        "text": text,
        "engine": engine,
        "result": result,
        "plan": plan
    }
