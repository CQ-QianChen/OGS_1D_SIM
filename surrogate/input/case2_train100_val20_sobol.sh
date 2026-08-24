#!/bin/bash
python train_surrogate.py \
--config ./input/surrogate_config_case2_train100_val20_sobol.yaml \
--train_size 100 \
--train_method sobol \
--train_seed 21 \
--val_size 20 \
--val_method random \
--val_seed 21 \
