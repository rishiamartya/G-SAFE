import streamlit as st
import pandas as pd
import requests
from config import REPORTS

GUIDES = {
    "Overview": {
        "purpose": "Understand Guwahati's flood susceptibility, historical evidence and potential exposure across municipal wards.",
        "concepts": {
            "Flood susceptibility": "Relative tendency of a location to experience flooding. It is not a confirmed flood forecast.",
            "Population exposure": "Estimated population located within higher-susceptibility areas.",
            "Infrastructure exposure": "Roads, buildings and facilities located within potentially susceptible areas.",
            "Data reliability": "Limitations associated with satellite observations, model coverage and extrapolation."
        },
        "source": "82_integrated_ward_exposure.csv"
    },
    "Live Surveillance": {
        "purpose": "Monitor recent meteorological conditions and available satellite observations.",
        "concepts": {
            "Rainfall accumulation": "Total rainfall received over a specified period, measured in millimetres.",
            "Rainfall forecast": "Model-based estimate of future precipitation, not a guaranteed outcome.",
            "Satellite acquisition": "The time at which a satellite records observations over an area.",
            "Antecedent rainfall": "Previous rainfall that may influence soil saturation and runoff."
        },
        "source": "83_rainfall_thresholds.csv"
    },
    "Monsoon Time Machine": {
        "purpose": "Explore historical satellite-derived flood evidence between 2017 and 2026.",
        "concepts": {
            "SAR": "Synthetic Aperture Radar uses microwave signals to observe the Earth's surface through clouds.",
            "Change detection": "Comparison of satellite observations against reference conditions to identify possible inundation.",
            "Flood recurrence": "Frequency of candidate flood detections relative to usable observations.",
            "Observation coverage": "Area for which usable satellite evidence exists. Missing observations do not mean absence of flooding."
        },
        "source": "84_annual_scenario_summary.csv"
    },
    "Spatial Analytics": {
        "purpose": "Understand the environmental factors associated with historical flood detections and potential exposure.",
        "concepts": {
            "XGBoost": "An ensemble machine learning algorithm that combines sequential decision trees.",
            "Random Forest": "An ensemble of decision trees used to learn nonlinear relationships.",
            "SHAP": "A method for explaining how individual variables contribute to model predictions.",
            "Spatial cross-validation": "Testing models on geographically separated areas to reduce spatial leakage.",
            "Susceptibility": "Relative model-based ranking, not a calibrated probability of flooding.",
            "Exposure": "People and infrastructure located within potentially susceptible areas."
        },
        "source": "71_shap_importance.csv"
    },
    "Ground Intelligence": {
        "purpose": "Use reported incidents to complement satellite-derived evidence.",
        "concepts": {
            "Web scraping": "Automated extraction of information from accessible web sources.",
            "Natural language processing": "Computational extraction and interpretation of information from text.",
            "Geolocation": "Association of reported incidents with geographic locations.",
            "Evidence matching": "Comparison of reported events with satellite observations in space and time.",
            "Verification": "Checking reported dates and locations before treating them as confirmed evidence."
        },
        "source": "89_spatial_comparison_summary.csv"
    },
    "Visual Flood Intelligence": {
        "purpose": "Explore AI-assisted interpretation of ground-level flood photographs.",
        "concepts": {
            "Computer vision": "Computational analysis of visual information.",
            "Vision-language model": "An AI model that interprets images alongside natural-language instructions.",
            "Severity assessment": "Classification of visible inundation and disruption within a photograph.",
            "Human verification": "Reviewing AI-generated interpretations before accepting them.",
            "Limitation": "A photograph cannot establish exact water depth or neighbourhood-wide flood severity without additional evidence."
        },
        "source": None
    },
    "Emergency Dispatch & Monitoring": {
        "purpose": "Demonstrate how emergency incidents can be prioritised, allocated and monitored.",
        "concepts": {
            "Priority scoring": "Weighted assessment of life safety, severity, vulnerability, infrastructure, accessibility and urgency.",
            "Automatic dispatch": "Rule-based allocation of available simulated response units to critical incidents.",
            "NDRF": "National Disaster Response Force.",
            "SDRF": "State Disaster Response Force.",
            "GPS tracking": "Monitoring geographic positions of response units.",
            "ETA": "Estimated time of arrival.",
            "Simulation": "All incidents, vehicles, routes and dispatch actions in this module are illustrative."
        },
        "source": None
    },
    "G-SAFE AI": {
        "purpose": "Interact with flood intelligence using natural-language questions.",
        "concepts": {
            "Large language model": "An AI model that processes and generates natural language.",
            "Data grounding": "Using available project records as the basis for answers.",
            "Local inference": "Running the AI model on the local computer through Ollama.",
            "Limitations": "AI-generated interpretations require verification and cannot replace official emergency instructions."
        },
        "source": None
    }
}

def enabled():
    return st.session_state.get("gsafe_learning_mode", False)

def toolbar():
    _, right = st.columns([4,1.5])
    with right:
        st.toggle(
            "Learning Mode",
            key="gsafe_learning_mode",
            help="Show educational explanations without changing dashboard data."
        )

def context_data(page):
    source = GUIDES.get(page,{}).get("source")
    if not source:
        return "No numerical dataset supplied."

    path = REPORTS / source
    if not path.exists():
        return "Dataset unavailable."

    try:
        df = pd.read_csv(path)
        return (
            f"Source: {source}\n"
            f"Total records: {len(df)}\n"
            f"Columns: {', '.join(df.columns)}\n"
            f"First five records:\n"
            f"{df.head(5).to_csv(index=False)}"
        )
    except Exception:
        return "Dataset could not be read."

@st.cache_data(ttl=900, show_spinner=False)
def explain_ai(page, topic, question, evidence):
    guide = GUIDES.get(page,{})
    prompt = f"""
You are the educational assistant for G-SAFE,
Guwahati Smart Adaptation for Flood Emergencies.

Dashboard section: {page}
Topic: {topic}
Verified educational context: {guide}
Available dataset context: {evidence}
User question: {question}

Explain in simple professional English, using at most 180 words.
Explain what the concept means, how to interpret it and its limitations.
Use only supplied records for numerical claims.
Do not generalise the first five records to the entire city.
Do not invent measurements, flood forecasts or model accuracy.
Distinguish observations, model estimates and simulations.
Historical candidate detections are not independently validated floods.
Emergency dispatch is a demonstration, not an operational service.
Do not give emergency dispatch instructions.
"""
    try:
        r = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model":"qwen2.5:3b",
                "stream":False,
                "messages":[{"role":"user","content":prompt}],
                "options":{
                    "temperature":0.1,
                    "num_predict":350,
                    "num_ctx":4096
                },
                "keep_alive":"2m"
            },
            timeout=60
        )
        r.raise_for_status()
        answer = r.json()["message"]["content"].strip()
        if answer:
            return answer, True
    except Exception:
        pass

    fallback = guide.get("concepts",{}).get(
        topic, guide.get("purpose","Explanation unavailable.")
    )
    return fallback, False

def render(page):
    if not enabled():
        return

    guide = GUIDES.get(page)
    if not guide:
        return

    with st.container(border=True):
        st.markdown("#### Learning Guide")
        st.write(guide["purpose"])

        with st.expander("Understand the concepts",expanded=True):
            for term,definition in guide["concepts"].items():
                st.markdown(f"**{term}**")
                st.write(definition)

        with st.expander("Explain with AI"):
            topic = st.selectbox(
                "Select a concept",
                list(guide["concepts"]),
                key=f"learn_topic_{page}"
            )

            question = st.text_input(
                "Ask a follow-up question",
                placeholder="How should I interpret this information?",
                key=f"learn_question_{page}"
            )

            if st.button(
                "Generate explanation",
                key=f"learn_explain_{page}"
            ):
                with st.spinner("Preparing explanation..."):
                    answer,generated = explain_ai(
                        page,topic,
                        question or f"Explain {topic}",
                        context_data(page)
                    )

                st.session_state[f"learn_result_{page}"] = (
                    answer,generated,topic
                )

            result = st.session_state.get(f"learn_result_{page}")

            if result:
                answer,generated,selected_topic = result
                st.markdown(f"**{selected_topic}**")
                st.write(answer)
                st.caption(
                    "AI-generated explanation · Verify interpretations"
                    if generated else
                    "Curated explanation · Local AI unavailable"
                )
