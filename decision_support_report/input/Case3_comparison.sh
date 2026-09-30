#!/bin/bash
# Find Python interpreter (prefers active python or repository .venv)
if command -v python &>/dev/null && python -c "import matplotlib" &>/dev/null; then
    PYTHON=python
elif [ -x "$(dirname "$0")/../../.venv/bin/python" ]; then
    PYTHON="$(dirname "$0")/../../.venv/bin/python"
else
    PYTHON=python3
fi

CONFIG=./input/report_config_Case3_comparison.yaml

$PYTHON plot_report.py --config "$CONFIG" --map_comparison
