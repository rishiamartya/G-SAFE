import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

FACTORS = [
    "Threat to human life",
    "Flood severity",
    "Vulnerable population",
    "Critical infrastructure",
    "Access obstruction",
    "Incident urgency"
]

WEIGHTS = np.array([.35,.25,.15,.10,.10,.05])

AGENCIES = {
    "NDRF": {"base":(26.150,91.730),"units":3},
    "SDRF": {"base":(26.155,91.755),"units":3},
    "Traffic Police":{"base":(26.180,91.750),"units":2},
    "GMC":{"base":(26.145,91.765),"units":2}
}

SCENARIOS = [
    ("Anil Nagar","Residents trapped in flooded houses",
     26.168,91.774,[100,95,90,70,80,100],18),
    ("Nabin Nagar","Residential evacuation required",
     26.165,91.779,[85,90,80,60,70,90],12),
    ("Chandmari","Major road waterlogging",
     26.183,91.773,[25,60,40,65,90,60],0),
    ("Hatigaon","Blocked drainage channel",
     26.133,91.786,[10,30,25,20,40,30],0),
    ("Dispur","Emergency medical access obstructed",
     26.143,91.791,[90,75,85,100,80,95],4),
    ("Beltola","Minor street inundation",
     26.119,91.795,[10,25,20,20,30,25],0)
]

COLORS = {
    "Critical":"#DC2626",
    "High":"#F97316",
    "Medium":"#EAB308",
    "Low":"#16A34A"
}

def priority(score):
    if score>=80:
        return "Critical"
    if score>=65:
        return "High"
    if score>=40:
        return "Medium"
    return "Low"

def recommend(factors):
    life,severity,vulnerable,infra,access,urgency = factors
    if life>=90 and severity>=85:
        return "NDRF"
    if life>=65 or severity>=80:
        return "SDRF"
    if access>=70:
        return "Traffic Police"
    return "GMC"

def make_event(i,scenario):
    locality,description,lat,lon,factors,people = scenario
    score = int(round(np.dot(factors,WEIGHTS)))
    return {
        "id":f"GS-{i:03d}",
        "locality":locality,
        "description":description,
        "lat":lat,"lon":lon,
        "factors":factors,
        "people":people,
        "score":score,
        "priority":priority(score),
        "agency":recommend(factors),
        "status":"Pending",
        "unit":"",
        "start":None,
        "progress":0.0,
        "duration":45,
        "created":time.strftime("%H:%M:%S")
    }

def reset():
    st.session_state.gs_events = [
        make_event(i+1,s) for i,s in enumerate(SCENARIOS)
    ]
    st.session_state.gs_log = []
    st.session_state.gs_auto = False

def record(event,message):
    st.session_state.gs_log.insert(0,{
        "Time":time.strftime("%H:%M:%S"),
        "Incident":event["id"],
        "Location":event["locality"],
        "Activity":message
    })

def active_units():
    return {
        e["unit"] for e in st.session_state.gs_events
        if e["status"] in ("Dispatched","En route","On scene")
    }

def dispatch(event):
    if event["status"]!="Pending":
        return False

    agency = event["agency"]
    occupied = active_units()

    unit = next((
        f"{agency}-{i:02d}"
        for i in range(1,AGENCIES[agency]["units"]+1)
        if f"{agency}-{i:02d}" not in occupied
    ),None)

    if unit is None:
        return False

    event.update(
        status="Dispatched",
        unit=unit,
        start=time.time(),
        progress=0.0
    )

    record(event,f"{unit} assigned and dispatched")
    return True

def update():
    events = st.session_state.gs_events

    if st.session_state.gs_auto:
        for e in sorted(events,key=lambda x:-x["score"]):
            if e["score"]>=80:
                dispatch(e)

    for e in events:
        if e["status"] not in ("Dispatched","En route"):
            continue

        elapsed = time.time()-e["start"]
        e["progress"] = min(elapsed/e["duration"],1)

        if e["progress"]>=1:
            e["status"]="On scene"
            record(e,f"{e['unit']} arrived at incident location")

        elif elapsed>=3 and e["status"]=="Dispatched":
            e["status"]="En route"
            record(e,f"{e['unit']} travelling to incident")

def render(theme=None):
    process_reset()
    if "gs_events" not in st.session_state:
        reset()

    st.markdown("""
    <div style="padding:22px;border-radius:18px;
    background:linear-gradient(120deg,#071C35,#124C76);
    color:white;margin-bottom:16px">
    <div style="font-size:12px;letter-spacing:0px;color:#8BD5FF">
    G-SAFE · EMERGENCY OPERATIONS
    </div>
    <div style="font-size:30px;font-weight:750;margin-top:8px">
    Emergency Dispatch & Monitoring
    </div>
    <div style="font-size:14px;color:#C9E4F6;margin-top:6px">
    Intelligent prioritisation · Resource allocation · Response tracking
    </div>
    </div>
    """,unsafe_allow_html=True)

    st.warning(
        "DEMONSTRATION MODE — Incidents, response units, GPS "
        "positions and arrival times are simulated. "
        "No real emergency dispatch is transmitted."
    )

    a,b,c,d = st.columns([2,1,1,1])

    a.toggle(
        "Automatic critical dispatch",
        key="gs_auto"
    )

    if b.button("Dispatch critical",use_container_width=True):
        for e in sorted(st.session_state.gs_events,
                        key=lambda x:-x["score"]):
            if e["score"]>=80:
                dispatch(e)

    if c.button("Dispatch all",use_container_width=True):
        for e in sorted(st.session_state.gs_events,
                        key=lambda x:-x["score"]):
            dispatch(e)

    if d.button("Reset demo",use_container_width=True):
        st.session_state["gs_reset_requested"]=True
        st.rerun()

    monitor(theme)

def process_reset():
    if st.session_state.pop("gs_reset_requested",False):
        reset()

def render_page(theme=None):
    process_reset()
    render(theme)

@st.fragment(run_every="2s")
def monitor(theme=None):
    update()

    events = st.session_state.gs_events
    active = [e for e in events if e["status"]!="Resolved"]
    deployed = [
        e for e in events
        if e["status"] in ("Dispatched","En route","On scene")
    ]

    capacity = sum(a["units"] for a in AGENCIES.values())

    metrics = st.columns(6)
    metrics[0].metric("Active incidents",len(active))
    metrics[1].metric("Critical",sum(e["score"]>=80 for e in active))
    metrics[2].metric("People at risk",sum(e["people"] for e in active))
    metrics[3].metric("Deployed units",len(deployed))
    metrics[4].metric("Available units",capacity-len(deployed))
    metrics[5].metric("Resolved",len(events)-len(active))

    tab1,tab2,tab3,tab4 = st.tabs([
        "Live Command Centre",
        "Incident Intelligence",
        "Resource Management",
        "Activity Log"
    ])

    with tab1:
        left,right = st.columns([1.7,1])

        with left:
            st.subheader("Response Tracking")

            fig = go.Figure()

            for level,color in COLORS.items():
                subset = [e for e in active if e["priority"]==level]

                fig.add_trace(go.Scattermap(
                    lat=[e["lat"] for e in subset],
                    lon=[e["lon"] for e in subset],
                    mode="markers",
                    marker=dict(size=20,color=color),
                    text=[
                        f"{e['id']} | {e['locality']}<br>"
                        f"{e['description']}<br>"
                        f"Priority: {e['score']}/100<br>"
                        f"Status: {e['status']}"
                        for e in subset
                    ],
                    hoverinfo="text",
                    name=level
                ))

            for agency,info in AGENCIES.items():
                lat,lon = info["base"]

                fig.add_trace(go.Scattermap(
                    lat=[lat],lon=[lon],
                    mode="markers",
                    marker=dict(size=11,color="#64748B"),
                    text=[f"{agency} simulated staging point"],
                    hoverinfo="text",
                    showlegend=False
                ))

            for e in deployed:
                lat,lon = AGENCIES[e["agency"]]["base"]
                p = e["progress"]

                current_lat = lat+(e["lat"]-lat)*p
                current_lon = lon+(e["lon"]-lon)*p

                fig.add_trace(go.Scattermap(
                    lat=[lat,e["lat"]],
                    lon=[lon,e["lon"]],
                    mode="lines",
                    line=dict(width=4,color="#38BDF8"),
                    opacity=.45,
                    showlegend=False,
                    hoverinfo="skip"
                ))

                fig.add_trace(go.Scattermap(
                    lat=[lat,current_lat],
                    lon=[lon,current_lon],
                    mode="lines",
                    line=dict(width=5,color="#2563EB"),
                    showlegend=False,
                    hoverinfo="skip"
                ))

                fig.add_trace(go.Scattermap(
                    lat=[current_lat],
                    lon=[current_lon],
                    mode="markers+text",
                    marker=dict(size=18,color="#007AFF"),
                    text=[e["unit"]],
                    textposition="top center",
                    hovertext=f"{e['unit']} | {e['status']}",
                    name=e["unit"]
                ))

            dark = (
                isinstance(theme,dict)
                and theme.get("bg")=="#000000"
            )

            fig.update_layout(
                map=dict(
                    style="carto-darkmatter" if dark else "open-street-map",
                    center=dict(lat=26.153,lon=91.765),
                    zoom=11.5
                ),
                height=620,
                margin=dict(l=0,r=0,t=20,b=0),
                legend=dict(orientation="h",y=1.03),
                template="plotly_dark" if dark else "plotly_white",
                uirevision="gsafe-dispatch"
            )

            st.plotly_chart(
                fig,use_container_width=True,
                key="gs_tracking_map"
            )

            st.caption(
                "GPS simulation updates every 2 seconds. "
                "Routes are schematic; journeys use accelerated demo time."
            )

        with right:
            st.subheader("Priority Dispatch Queue")

            ordered = sorted(
                events,
                key=lambda e:(e["status"]=="Resolved",-e["score"])
            )

            for e in ordered:
                color = COLORS[e["priority"]]

                with st.container(border=True):
                    st.markdown(
                        f"<span style='color:{color};font-weight:800'>"
                        f"{e['priority'].upper()} · {e['score']}/100"
                        "</span>",
                        unsafe_allow_html=True
                    )

                    st.markdown(f"**{e['locality']} | {e['id']}**")
                    st.caption(e["description"])
                    st.write(f"Agency: **{e['agency']}**")
                    st.write(f"Status: **{e['status']}**")

                    if e["status"]=="Pending":
                        if st.button(
                            f"Dispatch {e['agency']}",
                            key=f"gs_send_{e['id']}",
                            type="primary" if e["score"]>=80 else "secondary",
                            use_container_width=True
                        ):
                            if dispatch(e):
                                st.rerun(scope="fragment")
                            else:
                                st.error("No available response unit.")

                    elif e["status"] in ("Dispatched","En route"):
                        remaining = max(
                            0,int(e["duration"]-(time.time()-e["start"]))
                        )

                        st.progress(e["progress"])
                        st.caption(
                            f"{e['unit']} · Demo ETA: {remaining}s"
                        )

                    elif e["status"]=="On scene":
                        st.success(f"{e['unit']} arrived")

                        if st.button(
                            "Complete mission",
                            key=f"gs_close_{e['id']}",
                            use_container_width=True
                        ):
                            e["status"]="Resolved"
                            record(e,"Mission closed; unit released")
                            st.rerun(scope="fragment")

                    else:
                        st.success("Mission completed")

    with tab2:
        st.subheader("Incident Priority Assessment")

        selected = st.selectbox(
            "Select incident",
            [e["id"] for e in events],
            format_func=lambda x:next(
                f"{e['locality']} — {e['description']}"
                for e in events if e["id"]==x
            ),
            key="gs_selected_incident"
        )

        event = next(e for e in events if e["id"]==selected)

        x,y,z = st.columns(3)
        x.metric("Priority score",f"{event['score']}/100")
        y.metric("Priority",event["priority"])
        z.metric("Recommended agency",event["agency"])

        assessment = pd.DataFrame({
            "Factor":FACTORS,
            "Assessment":event["factors"],
            "Weight (%)":WEIGHTS*100,
            "Weighted contribution":np.array(event["factors"])*WEIGHTS
        })

        fig = go.Figure(go.Bar(
            x=assessment["Weighted contribution"],
            y=assessment["Factor"],
            orientation="h",
            marker_color="#2563EB"
        ))

        fig.update_layout(
            height=360,
            xaxis_title="Weighted priority contribution",
            yaxis=dict(autorange="reversed"),
            margin=dict(l=10,r=20,t=10,b=40)
        )

        st.plotly_chart(fig,use_container_width=True,
                        key="gs_priority_chart")
        st.dataframe(assessment,hide_index=True,
                     use_container_width=True)

        st.caption(
            "Priority = weighted sum of six factors. "
            "Demonstration weights and thresholds require agency validation."
        )

        with st.expander("Create a new simulated incident"):
            with st.form("gs_new_incident"):
                locality = st.text_input("Locality","Guwahati")
                description = st.text_input(
                    "Incident description","Flood emergency"
                )

                a,b = st.columns(2)
                lat = a.number_input("Latitude",value=26.1600,format="%.5f")
                lon = b.number_input("Longitude",value=91.7700,format="%.5f")

                people = st.number_input(
                    "Simulated people at risk",min_value=0,value=5
                )

                factors = [
                    st.slider(f,0,100,50,key=f"gs_factor_{i}")
                    for i,f in enumerate(FACTORS)
                ]

                if st.form_submit_button("Register incident"):
                    if not (26.03<=lat<=26.26 and 91.58<=lon<=91.91):
                        st.error("Enter coordinates within the demonstration area.")
                    else:
                        scenario = (
                            locality,description,lat,lon,factors,people
                        )
                        new = make_event(len(events)+1,scenario)
                        events.append(new)
                        record(new,"New simulated incident registered")
                        st.rerun(scope="fragment")

    with tab3:
        st.subheader("Emergency Response Resources")

        rows = []

        for agency,info in AGENCIES.items():
            busy = sum(e["agency"]==agency for e in deployed)

            rows.append({
                "Agency":agency,
                "Total units":info["units"],
                "Deployed":busy,
                "Available":info["units"]-busy,
                "Utilisation (%)":round(100*busy/info["units"],1)
            })

        df = pd.DataFrame(rows)

        st.dataframe(df,hide_index=True,use_container_width=True)

        fig = go.Figure()

        fig.add_bar(
            x=df["Agency"],y=df["Available"],
            name="Available",marker_color="#22C55E"
        )

        fig.add_bar(
            x=df["Agency"],y=df["Deployed"],
            name="Deployed",marker_color="#2563EB"
        )

        fig.update_layout(
            barmode="stack",
            height=340,
            yaxis_title="Response units",
            legend=dict(orientation="h")
        )

        st.plotly_chart(fig,use_container_width=True,
                        key="gs_resource_chart")

        if deployed:
            st.dataframe(pd.DataFrame([{
                "Unit":e["unit"],
                "Agency":e["agency"],
                "Destination":e["locality"],
                "Status":e["status"],
                "Journey progress (%)":round(e["progress"]*100,1)
            } for e in deployed]),hide_index=True,
                use_container_width=True)

    with tab4:
        st.subheader("Emergency Operations Audit Trail")

        logs = pd.DataFrame(st.session_state.gs_log)

        if logs.empty:
            st.info("Awaiting first incident dispatch.")
        else:
            st.dataframe(logs,hide_index=True,use_container_width=True)

            st.download_button(
                "Export incident activity log",
                logs.to_csv(index=False),
                file_name="GSAFE_simulated_dispatch_log.csv",
                mime="text/csv",
                key="gs_export_log"
            )
