#!/bin/bash
# Plots for the GP engine trained by surrogate/input/case1_gp.sh.
#
# RUN FROM INSIDE decision_support_uq/ (the paths below are relative):
#     cd decision_support_uq && bash ./input/case1_gp.sh
#
# --case + --engine are the only knobs you need to point this at a different
# engine: together they override surrogate_file in the yaml, so the yaml itself
# never has to be edited. Run `python list_engines.py --case 1` for the menu.
# v4 is the GP trained by surrogate/input/case1_gp.sh (v1-v3 are aPCE).
# Nothing here is GP-specific: a GP engine reads exactly like a PCE one.
# uncertainty_calibration works for both families and asks whether the
# surrogate's error bars can be trusted.
python plot_surrogate.py \
--config ./input/uq_config_case1_gp.yaml \
--case 1 \
--engine 4 \
--what_to_plot scatter timeseries timeseries_grid sobol distribution depth_profile surrogate_uncertainty uncertainty_calibration \
--n_samples 10000 \
