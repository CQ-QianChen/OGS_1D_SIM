#!/bin/bash
CONFIG=./input/surrogate_config_Case1_Claystone_Lower-Saxony.yaml

TRAINING_DATA="ensemble_results_with_sample_sobol_size2000_seed21.h5"
VALIDATION_DATA="ensemble_results_with_sample_random_size500_seed21.h5"

N_INIT=2000
TYPE=pce

# ---- PCE params  (used by pce and pce_gpe) ---------------------------------
DEGREE="3 4 5"          # one value, or several to search: "2 3 4"
Q_NORM=0.6
REG_METHOD=FastARDExtended

# ---- GP params   (used by gpe, gpe_torch, and pce_gpe) --------------------
KERNEL=Matern       # Matern | RBF | RQ
ISOTROPY=false      # false = one length scale per parameter (anisotropic)
N_RESTARTS=10       # optimiser restarts; try 3 for a first run
AUTO_SELECT=false   # true = try all three kernels, keep the best (~3x cost)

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
