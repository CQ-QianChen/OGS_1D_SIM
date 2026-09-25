#!/bin/bash
# Map of Germany with one result panel per host rock formation.
# Engines and their federal states are listed under `sites:` in the config.
CONFIG=./input/uq_config_Case3_comparison.yaml

# ONE plot type, drawn for every site. Choose from:
#   map_panel (default, curves only)  timeseries  timeseries_grid  distribution
#   depth_profile  surrogate_uncertainty  sobol_ranking  sobol  scatter
# Leave empty to use map_comparison.what_to_plot from the config.
WHAT_TO_PLOT=map_panel

N_SAMPLES=10000                     # forward-UQ prior sample count, per site

python plot_surrogate.py \
    --config "$CONFIG" \
    --map_comparison \
    --what_to_plot $WHAT_TO_PLOT \
    --n_samples "$N_SAMPLES"
