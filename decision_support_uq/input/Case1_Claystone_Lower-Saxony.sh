#!/bin/bash
CONFIG=./input/uq_config_Case1_Claystone_Lower-Saxony.yaml

# which engine to plot (see: python list_engines.py)
CASE=1
ENGINE=6

WHAT_TO_PLOT="scatter "             # timeseries timeseries_grid sobol distribution depth_profile surrogate_uncertainty
N_SAMPLES=10000                     # forward-UQ prior sample count (used when no validation file is set)
SCATTER_T="500000"


python plot_surrogate.py \
    --config "$CONFIG" \
    --case "$CASE" \
    --engine "$ENGINE" \
    --what_to_plot $WHAT_TO_PLOT \
    --n_samples "$N_SAMPLES" \
    --scatter_t $SCATTER_T

