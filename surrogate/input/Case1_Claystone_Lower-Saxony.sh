#!/bin/bash
# ============================================================================
# Case 1 - train a surrogate.  Run from inside surrogate/:
#     cd surrogate && bash ./input/Case1_Claystone_Lower-Saxony.sh
#
# HOW TO SWITCH SURROGATE FAMILY
#   change TYPE below to:  aPCE | GPE | PCE_GPE      (that is the only edit)
#
# Every family's parameters can stay set: each TYPE reads only its own block and
# ignores the rest, so the PCE knobs do nothing on a GP run and vice versa.
# They are all listed here so every knob is visible in one place.
#
# Each family lands in its OWN engine_v{N}/ (type feeds the engine
# fingerprint), so switching TYPE never overwrites an engine you already
# trained. List them with:
#     cd ../decision_support_uq && python list_engines.py
#
# Settings are plain variables: edit any value without worrying about trailing
# backslashes or line continuations.
# ============================================================================

CONFIG=./input/surrogate_config_Case1_Claystone_Lower-Saxony.yaml

# ---- shared: which model runs to train/validate on (picks the .h5 by name) --
TRAIN_SIZE=1000
TRAIN_METHOD=sobol
TRAIN_SEED=21
VAL_SIZE=100
VAL_METHOD=random
VAL_SEED=21

# ---- shared: how many of those training points to actually fit -------------
# Counted from the START of the training file. Set equal to TRAIN_SIZE for all.
N_INIT=1000

# ---- surrogate family: aPCE | GPE | PCE_GPE --------------------------------
TYPE=PCE_GPE

# ---- PCE params  (used by aPCE and PCE_GPE) --------------------------------
DEGREE="3 4 5"    # one value, or several to search: "3 4 5"
Q_NORM=0.5

# ---- GP params   (used by GPE and PCE_GPE) ---------------------------------
KERNEL=Matern       # Matern | RBF | RQ
ISOTROPY=false      # false = one length scale per parameter (anisotropic)
N_RESTARTS=10       # optimiser restarts; try 3 for a first run
AUTO_SELECT=false   # true = try all three kernels, keep the best (~3x cost)

# ============================================================================
# Nothing below needs editing.
# ============================================================================
python train_surrogate.py \
    --config "$CONFIG" \
    --train_size "$TRAIN_SIZE" \
    --train_method "$TRAIN_METHOD" \
    --train_seed "$TRAIN_SEED" \
    --val_size "$VAL_SIZE" \
    --val_method "$VAL_METHOD" \
    --val_seed "$VAL_SEED" \
    --n_init "$N_INIT" \
    --type "$TYPE" \
    --degree $DEGREE \
    --q_norm "$Q_NORM" \
    --kernel "$KERNEL" \
    --isotropy "$ISOTROPY" \
    --n_restarts "$N_RESTARTS" \
    --auto_select "$AUTO_SELECT"

# ============================================================================
# PARAMETER REFERENCE
#
# shared
#   TRAIN_*/VAL_*  which training and validation .h5 the model box wrote
#   N_INIT         cap on training points fitted, from the START of the file
#
# PCE  (TYPE=aPCE, and the PCE half of TYPE=PCE_GPE)
#   DEGREE   polynomial degree(s). Several = adaptive search for the best by
#            leave-one-out error, e.g. DEGREE="3 4 5"
#   Q_NORM   hyperbolic truncation norm (lower = sparser basis)
#   reg_method is set in the yaml, not here. FastARDExtended (the default) plus
#            BRR, ARD, FastARD, BCS, VBL, EBL give error bars; OLS, LARS,
#            LassoLars, LassoLarsCV, OMP, PINV do NOT - with those y_std is
#            zero and the uncertainty plots come out blank.
#
# GP   (TYPE=GPE, and the GP half of TYPE=PCE_GPE)
#   KERNEL       Matern - less smooth, usually the best fit for physical data
#                RBF    - very smooth, can be overconfident between points
#                RQ     - mixes several length scales
#   ISOTROPY     false = one length scale PER parameter (anisotropic); the
#                        fitted scales then double as sensitivity information
#                true  = one shared scale: fewer hyperparameters, faster
#   N_RESTARTS   restarts of the hyperparameter optimiser, guarding against bad
#                local optima. Cost scales linearly.
#   AUTO_SELECT  true = fit RBF, Matern AND RQ and keep the best by marginal
#                likelihood. ~3x the cost; KERNEL is then ignored.
#
# GP COST: a GP is fitted per (depth x time step), so training time scales with
# the number of depths in the yaml's z_interest. On a new case start with
# ISOTROPY=true and N_RESTARTS=3, then tighten once you know it works.
# ============================================================================
