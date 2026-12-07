# G-SAFE

### Guwahati Smart Adaptation for Flood Emergencies

An integrated geospatial and AI-enabled decision-support
prototype for urban flood management in Guwahati, Assam.

Developed under ICT4AID, a TFK-funded academic collaboration
between IIT Guwahati and Aalto University, Finland.

## Key Features

- Live environmental surveillance
- Historical monsoon analysis (2017–2026)
- Spatial susceptibility modelling and explainable AI
- Population and infrastructure exposure assessment
- Ground intelligence and incident mapping
- Local AI-assisted spatial analysis
- Experimental photographic flood intelligence
- Simulated emergency dispatch and monitoring
- Interactive GIS and Learning Mode

## Research Coverage

- 60 municipal wards
- 279 monsoon satellite acquisitions
- 18 environmental predictors
- 100 m spatial modelling grid

## Technology Stack

Python, Google Earth Engine, Sentinel-1, GeoPandas,
Rasterio, XGBoost, SHAP, Streamlit, Folium, Plotly and Ollama.

## Launch Dashboard

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    bash launch_floodwatch.sh

Open http://localhost:8501

Local AI functionality requires Ollama and compatible models.

## Scientific Disclaimer

G-SAFE is an experimental research prototype.
Candidate flood detections and susceptibility outputs
are not independently validated flood predictions.
Emergency dispatch operations are entirely simulated.
Photographic AI inference remains experimental.

## Data Availability

Raw datasets and high-resolution publication figures
are excluded from this repository. Data access and reuse
remain subject to the respective source licences.

## Developer

Amartya Rishi
Indian Institute of Technology Guwahati
