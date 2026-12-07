#!/bin/bash

set -e

cd "$(dirname "$0")"

source .venv/bin/activate

python -m compileall -q dashboard app.py scripts/96_refresh_service.py scripts/98_dashboard_validation.py

python scripts/98_dashboard_validation.py

mkdir -p outputs

python -u scripts/96_refresh_service.py \
    > outputs/96_refresh_service.log 2>&1 &

REFRESH_PID=$!

trap 'kill "$REFRESH_PID" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo ""
echo "=========================================="
echo " FLOODWATCH GUWAHATI"
echo " Dashboard: http://127.0.0.1:8501"
echo " Refresh service PID: $REFRESH_PID"
echo "=========================================="
echo ""

(sleep 3; open http://127.0.0.1:8501) &

python -m streamlit run app.py \
    --server.address 127.0.0.1 \
    --server.port 8501
