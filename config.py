from pathlib import Path

PROJECT_NAME = "G-SAFE | Guwahati Smart Adaptation for Flood Emergencies"
ROOT = Path(__file__).resolve().parent

# Directories
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
HISTORICAL = DATA / "historical"
LIVE = DATA / "live"

OUTPUTS = ROOT / "outputs"
MAPS = OUTPUTS / "maps"
CHARTS = OUTPUTS / "charts"
REPORTS = OUTPUTS / "reports"
MODELS = OUTPUTS / "models"

# Study area
CITY = "Guwahati"
STATE = "Assam"
COUNTRY = "India"
LATITUDE = 26.1445
LONGITUDE = 91.7362
TIMEZONE = "Asia/Kolkata"

# Coordinate reference systems
CRS_GEOGRAPHIC = "EPSG:4326"
CRS_PROJECTED = "EPSG:32646"

# Historical monsoon period
START_DATE = "2017-01-01"
END_DATE = "2026-12-01"

# Spatial resolution (metres)
FLOOD_RESOLUTION = 10
TERRAIN_RESOLUTION = 30
ANALYSIS_RESOLUTION = 100

# Google Earth Engine
GEE_PROJECT = "floodwatch-guwahati-516416"

REFRESH_INTERVAL = 300

for directory in [
    RAW, PROCESSED, HISTORICAL, LIVE,
    MAPS, CHARTS, REPORTS, MODELS
]:
    directory.mkdir(parents=True, exist_ok=True)

# Historical data extraction
HISTORICAL_YEARS = list(range(2017, 2027))
MONSOON_MONTHS = [6, 7, 8, 9]
AOI_BUFFER_M = 5000
