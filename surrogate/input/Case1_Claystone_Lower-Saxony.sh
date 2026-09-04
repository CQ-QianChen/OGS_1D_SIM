#!/bin/bash
# ============================================================================
# Case 1 - train a surrogate.  Run from inside surrogate/:
#     cd surrogate && bash ./input/Case1_Claystone_Lower-Saxony.sh
#
# HOW TO SWITCH SURROGATE FAMILY
#   change TYPE below to:  pce | gpe | gpe_torch | pce_gpe
#
# Every family's parameters can stay set: each TYPE reads only its own block and
# ignores the rest, so the PCE knobs do nothing on a GP run and vice versa.
#
# Each family lands in its OWN engine_v{N}/ (type feeds the engine
# fingerprint), so switching TYPE never overwrites an engine you already
# trained.
# ============================================================================

CONFIG=./input/surrogate_config_Case1_Claystone_Lower-Saxony.yaml

# ---- shared: which model runs to train/validate on (picks the .h5 by name) --
TRAINING_DATA="ensemble_results_with_sample_sobol_size650_seed21.h5"
VALIDATION_DATA="ensemble_results_with_sample_random_size100_seed21.h5"

# ---- shared: how many of those training points to actually fit -------------
# Counted from the START of the training file. Set empty or null for all.
N_INIT=550

# ---- surrogate family: pce | gpe | gpe_torch | pce_gpe ---------------------
TYPE=pce

# ---- PCE params  (used by pce and pce_gpe) ---------------------------------
DEGREE="2 3 4"          # one value, or several to search: "2 3 4"
Q_NORM=0.6
REG_METHOD=FastARDExtended

# ---- GP params   (used by gpe, gpe_torch, and pce_gpe) --------------------
KERNEL=Matern       # Matern | RBF | RQ
ISOTROPY=false      # false = one length scale per parameter (anisotropic)
N_RESTARTS=10       # optimiser restarts; try 3 for a first run
AUTO_SELECT=false   # true = try all three kernels, keep the best (~3x cost)

# ============================================================================
# Nothing below needs editing.
# ============================================================================
python train_surrogate.py \
    --config "$CONFIG" \
    --training_data "$TRAINING_DATA" \
    --validation_data "$VALIDATION_DATA" \
    --n_init "$N_INIT" \
    --type "$TYPE" \
    --degree $DEGREE \
    --q_norm "$Q_NORM" \
    --reg_method "$REG_METHOD" \
    --kernel "$KERNEL" \
    --isotropy "$ISOTROPY" \
    --n_restarts "$N_RESTARTS" \
    --auto_select "$AUTO_SELECT"
