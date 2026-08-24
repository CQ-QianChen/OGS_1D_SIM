#!/bin/bash
python train_surrogate.py \
--config ./input/surrogate_config_case1_train100_val20_random.yaml \
--train_size 100 \
--train_method random \
--train_seed 21 \
--val_size 20 \
--val_method sobol \
--val_seed 21 \
