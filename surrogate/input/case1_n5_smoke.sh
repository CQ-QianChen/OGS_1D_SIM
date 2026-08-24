#!/bin/bash
python train_surrogate.py \
--config ./input/surrogate_config_case1_n5_smoke.yaml \
--train_size 5 \
--train_method sobol \
--train_seed 21 \
