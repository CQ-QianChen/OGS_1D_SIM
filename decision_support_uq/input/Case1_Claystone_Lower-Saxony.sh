#!/bin/bash
# ============================================================================
# Case 1 - plot a trained surrogate.  Run from inside decision_support_uq/:
#     cd decision_support_uq && bash ./input/Case1_Claystone_Lower-Saxony.sh
#
# WHICH ENGINE?  set ENGINE to the v-number you want to plot. List them with
#     python list_engines.py
# which prints every trained engine for this case with its family and settings
# (aPCE, GPE, PCE_GPE). CASE/ENGINE override surrogate_file in the yaml.
#
# Nothing here is family-specific: a GP, an aPCE and a PCE+GP hybrid engine are
# all read the same way - how the engine was trained is recovered from its own
# manifest, so this file never needs to know which family it is.
#
# Settings are plain variables: edit any value without worrying about trailing
# backslashes or line continuations.
# ============================================================================

CONFIG=./input/uq_config_Case1_Claystone_Lower-Saxony.yaml

# ---- which engine to plot (see: python list_engines.py) --------------------
CASE=1
ENGINE=6

# ---- which plots to generate ----------------------------------------------
WHAT_TO_PLOT="scatter timeseries timeseries_grid sobol distribution depth_profile surrogate_uncertainty"

# ---- forward-UQ prior sample count (used when no validation file is set) ---
N_SAMPLES=10000

# ---- time (years) to draw the scatter plot at ------------------------------
SCATTER_T=100000

# ============================================================================
# Nothing below needs editing.
# ============================================================================
python plot_surrogate.py \
    --config "$CONFIG" \
    --case "$CASE" \
    --engine "$ENGINE" \
    --what_to_plot $WHAT_TO_PLOT \
    --n_samples "$N_SAMPLES" \
    --scatter_t $SCATTER_T

# ============================================================================
# PLOT REFERENCE  (WHAT_TO_PLOT accepts any subset, or "all")
#
#   scatter                 surrogate prediction vs model output, at SCATTER_T
#   timeseries              stratigraphic column + concentration over time
#   timeseries_grid         the same, one panel per trained depth
#   sobol                   Sobol sensitivity indices over time
#   distribution            concentration histograms at a given (depth, time)
#   depth_profile           concentration vs depth
#   depth_profile_gif       the depth profile, animated
#   surrogate_uncertainty   mean +- std over time for one input sample
#
# SCATTER_T accepts several times for one plot each, e.g. SCATTER_T="5e4 1e5 1e6"
# ============================================================================
