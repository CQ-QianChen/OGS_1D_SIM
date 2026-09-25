#!/bin/bash
CONFIG=./input/uq_config_Case3_comparison.yaml

# one plot type for all sites (map_panel, timeseries, timeseries_grid, ...)
WHAT_TO_PLOT=map_panel
N_SAMPLES=10000                     # forward-UQ prior sample count, per site

python plot_surrogate.py \
    --config "$CONFIG" \
    --map_comparison \
    --what_to_plot $WHAT_TO_PLOT \
    --n_samples "$N_SAMPLES"
