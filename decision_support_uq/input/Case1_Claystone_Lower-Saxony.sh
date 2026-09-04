
# ============================================================================

CONFIG=./input/uq_config_Case1_Claystone_Lower-Saxony.yaml

# ---- which engine to plot (see: python list_engines.py) --------------------
CASE=1
ENGINE=2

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
