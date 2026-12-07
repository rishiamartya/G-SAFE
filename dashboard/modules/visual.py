from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import folium

from dashboard.components import heading
from dashboard.theme import style_chart
from dashboard.maps import (
    base_map, add_wards, display
)

from dashboard.vision.engine import (
    MODEL, CLASSES, COLOURS,
    CATALOGUE, EVIDENCE, OUT,
    available, read_csv, atomic_csv,
    analyse_photo, integrate,
    locate_ward
)


def upload_tab(theme):

    st.subheader("Photographic flood assessment")

    st.caption(
        "AI assesses visible scene impact. "
        "It cannot establish measured water depth "
        "or citywide flood extent."
    )

    photo = st.file_uploader(
        "Upload an authentic flood photograph",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if photo is None:
        return

    st.image(photo, width=480)

    with st.form("visual_upload"):

        source = st.text_input(
            "Original source URL or provenance"
        )

        photographer = st.text_input(
            "Photographer / contributor"
        )

        licence = st.text_input(
            "Licence or permission basis"
        )

        locality = st.text_input("Locality")

        event_date = st.date_input(
            "Event date, if known",
            value=None
        )

        date_verified = st.checkbox(
            "Event date independently checked"
        )

        a, b = st.columns(2)

        lat = a.text_input("Latitude, if known")
        lon = b.text_input("Longitude, if known")

        location_verified = st.checkbox(
            "Photographic location independently checked"
        )

        inference_authorised = st.checkbox(
            "I have permission to process this photograph"
        )

        display_authorised = st.checkbox(
            "I have permission to display it in the dashboard"
        )

        submit = st.form_submit_button(
            "Analyse photograph",
            type="primary"
        )

    if not submit:
        return

    if not inference_authorised or not licence.strip():

        st.error(
            "Permission and licence information are required."
        )
        return

    if not source.strip():

        st.error("Source provenance is required.")
        return

    try:

        if bool(lat.strip()) != bool(lon.strip()):
            raise ValueError(
                "Supply both coordinates or neither."
            )

        latitude = float(lat) if lat.strip() else None
        longitude = float(lon) if lon.strip() else None

        if location_verified:

            if latitude is None:
                raise ValueError(
                    "Verified location requires coordinates."
                )

            if locate_ward(longitude, latitude) is None:
                raise ValueError(
                    "Location does not uniquely intersect "
                    "a Guwahati municipal ward."
                )

        if date_verified and event_date is None:
            raise ValueError(
                "Verified date requires an event date."
            )

        with st.spinner(
            "Local computer vision inference in progress..."
        ):

            row = analyse_photo(
                photo.getvalue(),
                {
                    "source_url": source,
                    "photographer": photographer,
                    "licence": licence,
                    "locality": locality,
                    "event_date":
                        str(event_date) if event_date else None,
                    "longitude": longitude,
                    "latitude": latitude,
                    "location_verified": location_verified,
                    "date_verified": date_verified,
                    "inference_authorised": True,
                    "display_authorised": display_authorised
                }
            )

        st.success(
            "Photograph analysed and registered."
        )

        st.metric(
            "Experimental photographic severity",
            row["severity_label"]
        )

        st.write(row["visual_description"])
        st.caption(row["uncertainty"])

        st.info(
            "Human verification is required before "
            "the record enters the reviewed severity layer."
        )

    except Exception as exc:

        st.error(str(exc))


def catalogue_tab():

    df = read_csv(CATALOGUE)

    st.subheader("Authentic photographic source catalogue")

    if df.empty:

        st.info("No photographic candidates discovered.")
        return

    st.metric("Source candidates", len(df))

    st.dataframe(
        df[[
            "provider", "title",
            "source_date", "photographer",
            "licence", "source_url",
            "review_status"
        ]],
        column_config={
            "source_url": st.column_config.LinkColumn(
                "Original source"
            )
        },
        width="stretch",
        hide_index=True
    )

    commons = df[
        df.provider.eq("Wikimedia Commons")
    ]

    if commons.empty:

        st.info(
            "No Commons candidates discovered. "
            "Use licensed manual uploads."
        )
        return

    source_id = st.selectbox(
        "Review an open-repository candidate",
        commons.source_id.tolist()
    )

    row = commons[
        commons.source_id.eq(source_id)
    ].iloc[0]

    st.write(row.title)
    st.write(row.description)

    if pd.notna(row.source_url):
        st.link_button(
            "Inspect original source",
            str(row.source_url)
        )

    if pd.notna(row.licence_url):
        st.link_button(
            "Inspect licence",
            str(row.licence_url)
        )

    inference = st.checkbox(
        "I checked relevance and inference permission"
    )

    display_permission = st.checkbox(
        "I checked dashboard display permission"
    )

    if st.button("Save rights review"):

        mask = df.source_id.eq(source_id)

        df.loc[mask, "inference_authorised"] = inference

        df.loc[mask, "display_authorised"] = (
            display_permission
        )

        df.loc[mask, "review_status"] = (
            "RIGHTS_REVIEWED"
            if inference else "PENDING"
        )

        atomic_csv(df, CATALOGUE)

        st.success("Rights review saved.")

    st.code(
        "python scripts/109_batch_vision.py",
        language="bash"
    )

    st.caption(
        "Getty references are link-only until "
        "appropriate permissions are obtained."
    )


def review_tab():

    df = read_csv(EVIDENCE)

    st.subheader("Human verification")

    if df.empty:

        st.info("No analysed photographs yet.")
        return

    photo_id = st.selectbox(
        "Photographic record",
        df.photo_id.tolist()
    )

    row = df[df.photo_id.eq(photo_id)].iloc[0]

    if (
        str(row.display_authorised).lower() == "true"
        and Path(row.image_path).exists()
    ):

        st.image(row.image_path, width=480)

    st.write(row.visual_description)
    st.caption(row.uncertainty)

    st.metric(
        "AI severity",
        row.severity_label
    )

    with st.form("photo_review"):

        severity = st.selectbox(
            "Reviewed photographic severity",
            [None, 0, 1, 2, 3, 4],
            format_func=lambda x:
                CLASSES.get(x, "Unassessable")
        )

        status = st.selectbox(
            "Review decision",
            ["PENDING", "ACCEPTED", "REJECTED"]
        )

        notes = st.text_area(
            "Review justification"
        )

        submit = st.form_submit_button(
            "Save human review"
        )

    if submit:

        if status == "ACCEPTED" and (
            severity is None or not notes.strip()
        ):

            st.error(
                "Accepted records require a severity "
                "class and review justification."
            )
            return

        mask = df.photo_id.eq(photo_id)

        df.loc[mask, "review_status"] = status

        df.loc[mask, "reviewed_severity"] = (
            severity
        )

        df.loc[mask, "review_notes"] = notes

        atomic_csv(df, EVIDENCE)

        integrate()

        st.success(
            "Review saved and evidence layer updated."
        )


def intelligence_tab(theme):

    df = read_csv(EVIDENCE)

    if df.empty:

        st.info(
            "No photographs have been analysed. "
            "Upload or approve authentic imagery first."
        )
        return

    accepted = df[
        df.review_status.eq("ACCEPTED")
    ]

    a, b, c = st.columns(3)

    a.metric("Analysed photographs", len(df))
    b.metric("Reviewed evidence", len(accepted))
    c.metric(
        "Pending review",
        int(df.review_status.eq("PENDING").sum())
    )

    if not accepted.empty:

        counts = accepted.groupby(
            "reviewed_severity"
        ).size().reset_index(name="Photographs")

        counts["Severity"] = (
            counts.reviewed_severity.map(CLASSES)
        )

        fig = px.bar(
            counts,
            x="Severity",
            y="Photographs",
            color="Severity",
            color_discrete_map={
                CLASSES[k]: v
                for k, v in COLOURS.items()
            },
            category_orders={
                "Severity": list(CLASSES.values())
            }
        )

        st.plotly_chart(
            style_chart(fig, theme),
            theme=None,
            width="stretch"
        )

    mapped = accepted[
        accepted.location_verified.astype(str)
        .str.lower().eq("true")
        & accepted.ward_number.notna()
        & accepted.latitude.notna()
        & accepted.longitude.notna()
    ]

    if not mapped.empty:

        m = base_map(theme)

        add_wards(m, theme)

        for _, r in mapped.iterrows():

            severity = int(r.reviewed_severity)

            folium.CircleMarker(
                [
                    float(r.latitude),
                    float(r.longitude)
                ],
                radius=8,
                color=COLOURS[severity],
                fill=True,
                fill_opacity=0.9,
                tooltip=(
                    f"Ward {int(r.ward_number)} | "
                    f"{CLASSES[severity]}"
                )
            ).add_to(m)

        display(
            m, "visual_severity_map",
            height=520
        )

        st.caption(
            "Reviewed photographic locations, "
            "not interpolated flood extents."
        )

    else:

        st.info(
            "No reviewed photographs with "
            "verified municipal coordinates."
        )

    st.dataframe(
        df[[
            "photo_id", "event_date", "locality",
            "ward_number", "severity_label",
            "reviewed_severity", "review_status",
            "source_url"
        ]],
        width="stretch",
        hide_index=True
    )

    matches = read_csv(
        OUT / "110_photo_satellite_matches.csv"
    )

    st.subheader("Photograph–satellite temporal matches")

    if matches.empty:

        st.caption("No eligible same-day matches yet.")

    else:

        st.dataframe(
            matches,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Same-day matches are not independent "
            "spatial corroboration."
        )

    st.download_button(
        "Export photographic evidence",
        df.drop(
            columns=["image_path"],
            errors="ignore"
        ).to_csv(index=False),
        "floodwatch_visual_evidence.csv",
        "text/csv"
    )


def render(theme):

    heading(
        "Visual Flood Intelligence",
        "Ground-level computer vision and reviewed photographic evidence"
    )

    if available():
        st.success("Local vision model connected: " + MODEL)
    else:
        st.warning("Local vision model unavailable.")

    tabs = st.tabs([
        "Analyse photograph",
        "Source catalogue",
        "Human verification",
        "Spatial intelligence"
    ])

    with tabs[0]:
        upload_tab(theme)

    with tabs[1]:
        catalogue_tab()

    with tabs[2]:
        review_tab()

    with tabs[3]:
        intelligence_tab(theme)
