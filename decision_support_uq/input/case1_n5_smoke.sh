#!/bin/bash
# Smoke test: engine v1 is the 5-point run. No validation file in the yaml, so
# this runs forward UQ only and leaves out scatter (it needs validation data).
python plot_surrogate.py \
--config ./input/uq_config_case1_n5_smoke.yaml \
--case 1 \
--engine 1 \
--what_to_plot timeseries timeseries_grid sobol distribution depth_profile surrogate_uncertainty \
--n_samples 10000 \
