#!/bin/bash
# Smoke test: 5 training points, no validation set. --n_init 5 uses all of them.
python train_surrogate.py \
--config ./input/surrogate_config_case1_n5_smoke.yaml \
--train_size 5 \
--train_method sobol \
--train_seed 21 \
--n_init 5 \
--degree 2 \
--q_norm 0.5 \
