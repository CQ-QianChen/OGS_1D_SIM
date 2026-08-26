#!/bin/bash
# Which engine to plot: run `python list_engines.py` first to see the menu.
python plot_surrogate.py \
--config ./input/uq_config_case2_train100_val20_sobol.yaml \
--case 2 \
--engine 1 \
--what_to_plot scatter timeseries timeseries_grid sobol distribution depth_profile surrogate_uncertainty \
--n_samples 10000 \
--scatter_t 100000 \
