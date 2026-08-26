#!/bin/bash
# Which engine to plot: run `python list_engines.py` first to see the menu.
# --case/--engine override surrogate_file in the yaml; drop them to use the yaml's own path.
# --what_to_plot accepts a list, or "all" for every plot.
# --scatter_t accepts one or more times (years) -> one PNG per time, per depth.
python plot_surrogate.py \
--config ./input/uq_config_case1_train100_val20_random.yaml \
--case 1 \
--engine 3 \
--what_to_plot scatter timeseries timeseries_grid sobol distribution depth_profile surrogate_uncertainty \
--n_samples 10000 \
--scatter_t 50000 100000 1000000 \
