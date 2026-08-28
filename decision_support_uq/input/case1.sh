#!/bin/bash
# ============================================================================
# Case 1 - plot a trained surrogate.  Run from inside decision_support_uq/:
#     cd decision_support_uq && bash ./input/case1.sh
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

CONFIG=./input/uq_config_case1.yaml

# ---- which engine to plot (see: python list_engines.py) --------------------
CASE=1
ENGINE=4

# ---- which plots to generate ----------------------------------------------
WHAT_TO_PLOT="scatter timeseries timeseries_grid sobol distribution depth_profile surrogate_uncertainty uncertainty_calibration"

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
#   uncertainty_calibration observed vs nominal coverage of the error bars:
#                           ~68% of true values should fall inside +-1 sigma and
#                           ~95% inside +-2 sigma. Below the diagonal = the
#                           engine is overconfident. Needs a validation file.
#
# SCATTER_T accepts several times for one plot each, e.g. SCATTER_T="5e4 1e5 1e6"
# ============================================================================
