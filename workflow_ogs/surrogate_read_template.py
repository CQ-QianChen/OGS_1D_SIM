"""
surrogate_read_template.py -
Loads a saved BVR surrogate engine, evaluates it on validation data, prints
validation metrics, and saves three diagnostic plots to disk.

Outputs (saved to results_folder/surrogate_results/):
  Plot 1  –  scatter: surrogate prediction vs OGS output at last time step
  Plot 2  –  stratigraphy column + concentration time series with uncertainty band
  Plot 3  –  Sobol total-order sensitivity heatmap over time
"""

# %% 1. Setup Environment Paths and Imports
import matplotlib  # configure backend before importing pyplot — no display on server
matplotlib.use('Agg')  # non-interactive backend
matplotlib.rcParams['text.usetex'] = False

import sys
import yaml
import joblib
import numpy as np
from pathlib import Path

if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    script_dir = Path.cwd()

for p in [str(script_dir), str(script_dir.parent)]:
    if p not in sys.path:
        sys.path.append(p)

from src_surrogates import validation
from ogs_bvr_adapter import load_and_extract_data
from bayesvalidrox import Sobol
import plots

# %% 2. User Configuration
# ── Engine settings: must match what was used in surrogate_run_template.py ──
meta_model_type  = 'aPCE'
reg_method       = 'FastARDExtended'
output_qoi       = 'I-129'            # 'I-129' or 'I-129Flux'
n_init           = 500                # number of training points used

# ── Validation dataset settings: must match what was used in run_sampling.py ──
val_size   = 200
val_method = 'random'
val_seed   = 21

# ── Paths ──
results_folder  = script_dir / 'Setup1'
config_path     = script_dir / 'inputs' / 'config_python_bc.yaml'

# ── What to visualise ──
z_interest = [-225.0]  # depths to plot (must be a subset of what engine was trained on)
t_interest = None      # None = all time steps; or e.g. [1000000.0] to filter

# ── Auto-built paths (no manual edits needed below) ──
engine_file     = results_folder / 'surrogate_results' / f'engine_{meta_model_type}_{reg_method}_{output_qoi}_{n_init}TP.pkl'
validation_path = results_folder / 'model_results' / f'samples_{val_size}_seed{val_seed}_{val_method}.npz'
output_dir      = results_folder / 'surrogate_results'

# %% 3. Load Engine
print(f"Loading engine from: {engine_file}")
if not engine_file.exists():
    raise FileNotFoundError(f"Engine file not found: {engine_file}\n"
                            "Run surrogate_run_template.py first.")
engine = joblib.load(engine_file)
print("Engine loaded.")

# %% 4. Load Validation Data
print(f"\nLoading validation data from: {validation_path}")
if not validation_path.exists():
    raise FileNotFoundError(f"Validation file not found: {validation_path}\n"
                            "Run run_sampling.py first.")
X_val, valid_y, param_names, t_values_array = load_and_extract_data(
    validation_path, output_qoi, z_interest, t_interest
)
print(f"Validation data loaded: {X_val.shape[0]} samples, {X_val.shape[1]} parameters.")

# %% 5. Evaluate Surrogate on Validation Data
print("\nEvaluating surrogate on validation data...")
y_pred, y_std = engine.eval_metamodel(X_val)

# %% 6. Compute and Print Validation Metrics
print("\nComputing validation metrics...")
val_metrics = validation.validation_error(
    true_y=valid_y, sim_y=y_pred, sim_std=y_std, std_metrics=True
)

print("\nValidation metrics (mean over time steps):")
header = f"{'Output':<20} {'R2':>8} {'RMSE':>12} {'Pearson-R':>12} {'NSE':>8} {'Mean Err':>12} {'Std Err':>10}"
print(header)
print("-" * len(header))
for key in y_pred:
    r2        = np.mean(val_metrics['r2'][key])
    rmse      = np.mean(val_metrics['rmse'][key])
    nse       = np.mean(val_metrics['nse'][key])
    pearson_r = np.mean(val_metrics['pearson_r'][key])
    mean_err  = np.nanmean(val_metrics['mean_error'][key])
    std_err   = np.nanmean(val_metrics['std_error'][key])
    print(f"{key:<20} {r2:>8.4f} {rmse:>12.4e} {pearson_r:>12.4f} {nse:>8.4f} {mean_err:>12.4e} {std_err:>10.4e}")

# %% 7. Load config for stratigraphy
with open(config_path, "r") as f:
    base_config = yaml.safe_load(f)

output_dir.mkdir(parents=True, exist_ok=True)

# %% 8. Plot 1 – Scatter
print("\nGenerating Plot 1: scatter...")
for path in plots.plot_scatter(valid_y, y_pred, val_metrics, output_qoi, n_init, output_dir):
    print(f"  Saved: {path}")

# %% 9. Plot 2 – Stratigraphy + time series
print("\nGenerating Plot 2: stratigraphy + time series...")
for path in plots.plot_timeseries(valid_y, y_pred, t_values_array, base_config,
                                   z_interest, output_qoi, n_init, output_dir):
    print(f"  Saved: {path}")

# %% 10. Plot 3 – Sobol heatmap
print("\nComputing Sobol indices (may take a moment)...")
sobol   = Sobol(engine)
indices = sobol.calc_indices(plot_type='line', save=False, plot=False)
for path in plots.plot_sobol_heatmap(indices, z_interest, output_qoi, n_init, output_dir):
    print(f"  Saved: {path}")

print("\nSurrogate read template completed successfully!")
# %%
