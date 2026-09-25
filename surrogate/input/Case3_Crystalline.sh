#!/bin/bash
CONFIG=./input/surrogate_config_Case3_Crystalline.yaml

# no model runs exist for this case yet - set these to files in
# output/Case3_Crystalline/model_results/ once sampling and the model box have run
TRAINING_DATA="ensemble_results_with_sample_sobol_size1000_seed21.h5"
VALIDATION_DATA="ensemble_results_with_sample_random_size500_seed21.h5"

N_INIT=1000
TYPE=pce

# PCE params (used by pce and pce_gpe)
DEGREE="3 4 5"          # one value, or several to search: "2 3 4"
Q_NORM=0.6
REG_METHOD=FastARDExtended

# GP params (used by gpe, gpe_torch, and pce_gpe)
KERNEL=Matern       # Matern | RBF | RQ
ISOTROPY=false      # false = one length scale per parameter (anisotropic)
N_RESTARTS=10       # optimiser restarts; try 3 for a first run
AUTO_SELECT=false   # true = try all three kernels, keep the best (~3x cost)

if [ -z "$TRAINING_DATA" ]; then
    echo "Set TRAINING_DATA (and optionally VALIDATION_DATA, N_INIT) in $0 first."
    echo "Available runs:"
    ls ../output/Case3_Crystalline/model_results/ 2>/dev/null || echo "  none yet - run the sampling and model boxes"
    exit 1
fi

python train_surrogate.py \
    --config "$CONFIG" \
    --training_data "$TRAINING_DATA" \
    ${VALIDATION_DATA:+--validation_data "$VALIDATION_DATA"} \
    ${N_INIT:+--n_init "$N_INIT"} \
    --type "$TYPE" \
    --degree $DEGREE \
    --q_norm "$Q_NORM" \
    --reg_method "$REG_METHOD" \
    --kernel "$KERNEL" \
    --isotropy "$ISOTROPY" \
    --n_restarts "$N_RESTARTS" \
    --auto_select "$AUTO_SELECT"
