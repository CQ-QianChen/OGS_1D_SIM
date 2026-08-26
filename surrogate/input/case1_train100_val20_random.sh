#!/bin/bash
# Which model runs to train/validate on -> picks the .h5 files by name.
# --n_init caps how many of the training file's points are actually fitted
# (leave it out, or set it to --train_size, to use all of them).
python train_surrogate.py \
--config ./input/surrogate_config_case1_train100_val20_random.yaml \
--train_size 100 \
--train_method random \
--train_seed 21 \
--val_size 10 \
--val_method sobol \
--val_seed 21 \
--n_init 80 \
--degree 2 \
--q_norm 0.5 \
