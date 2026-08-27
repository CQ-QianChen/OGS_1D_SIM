#!/bin/bash
# Gaussian-process surrogate for Case 1.
#
# RUN FROM INSIDE surrogate/ (the paths below are relative):
#     cd surrogate && bash ./input/case1_gp.sh
#
# The yaml says this is a GP study (surrogate.type: GPE); the flags below say
# what THIS run tries - same contract as the aPCE scripts' --degree/--q_norm.
#
# COST: a GP is fitted per (depth x time step), so training time scales with
# n_depths x n_timesteps, and with --n_restarts (linear) and --auto_select (~3x).
# For a first run keep --isotropy true and --n_restarts 3; switch to
# "--isotropy false --n_restarts 10" once you know it works.
python train_surrogate.py \
--config ./input/surrogate_config_case1_gp.yaml \
--train_size 100 \
--train_method random \
--train_seed 21 \
--val_size 20 \
--val_method sobol \
--val_seed 21 \
--kernel Matern \
--isotropy false \
--n_restarts 10 \
