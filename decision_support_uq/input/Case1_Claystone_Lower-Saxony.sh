#!/bin/bash
# Find Python interpreter (prefers active python or repository .venv)
if command -v python &>/dev/null && python -c "import h5py" &>/dev/null; then
    PYTHON=python
elif [ -x "$(dirname "$0")/../../.venv/bin/python" ]; then
    PYTHON="$(dirname "$0")/../../.venv/bin/python"
else
    PYTHON=python3
fi

CONFIG=./input/uq_config_Case1_Claystone_Lower-Saxony.yaml

# Which engine to evaluate (optional; see: python list_engines.py)
CASE=1
ENGINE=6

N_SAMPLES=10000

$PYTHON evaluate_surrogate.py \
    --config "$CONFIG" \
    ${CASE:+--case "$CASE"} \
    ${ENGINE:+--engine "$ENGINE"} \
    --n_samples "$N_SAMPLES"
