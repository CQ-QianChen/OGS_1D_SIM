    """
surrogate_read_template.py -
Load a saved BVR surrogate, evaluate it on validation data, and generate
all diagnostic plots. Fill in the User Configuration block below — that is
the only section that needs to be edited.

Plots saved to output_dir:
  1  scatter          – surrogate vs OGS at a chosen time step
  2  timeseries       – stratigraphy column + concentration bands
  3  sobol heatmap    – Sobol sensitivity indices over time
  4  distribution     – histogram at a single (z, t) point
  5  depth profile    – concentration vs all depth nodes at fixed time steps
  6  single-sample UQ – surrogate mean ± std for one parameter set

If no validation data is available, set validation_path = None.
Plots 1 and 4 will be skipped; the rest use forward UQ samples instead.
"""

# %% 1. Environment setup
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['text.usetex'] = False

try:
    from IPython.display import display as _ipy_display, Image as _IpyImage
    _HAS_IPY = True
except ImportError:
    _HAS_IPY = False

def _show(path):
    """Display a saved PNG inline (VS Code Interactive) or skip silently."""
    if _HAS_IPY and path is not None:
        _ipy_display(_IpyImage(str(path)))

import sys
from pathlib import Path

if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    script_dir = Path.cwd()

# workflow_ogs/ must be on sys.path so plots.py and ogs_bvr_adapter.py are importable
for p in [str(script_dir), str(script_dir.parent)]:
    if p not in sys.path:
        sys.path.append(p)

from src_surrogates.reader import SurrogateReader

# %% 1b. Discover available engine files (optional helper — run this cell first)
SurrogateReader.find_engines(script_dir / 'Setup1' / 'surrogate_results')

# %% 2. User Configuration + Load surrogate + Load/generate data  ← only edit the config section
# ─────────────────────────────────────────────────────────────────────────────
engine_path     = script_dir / 'Setup1' / 'surrogate_results' / 'aPCE_FastARDExtended_I-129_2000TP' / 'engine_aPCE_FastARDExtended_I-129_2000TP.pkl'
# engine_path   = script_dir / 'Setup1_allnodes' / 'surrogate_results' / 'aPCE_FastARDExtended_I-129_2000TP' / 'engine_aPCE_FastARDExtended_I-129_2000TP.pkl'
validation_path = None #script_dir / 'Setup1' / 'model_results' / 'samples_500_seed21_random.npz'  # set None to skip  and do forward UQ instead
config_path     = script_dir / 'inputs' / 'config_python_bc.yaml'
output_dir      = engine_path.parent

z_interest = [-100.0, -225.0]   # depths to plot — must be a subset of the trained depths
# z_interest = [-25.0, -50.0, -75.0, -100.0, -125.0, -151.0, -175.0, -200.0, -225.0,
#               -250.0, -285.0, -305.0, -350.0, -400.0, -450.0, -500.0, -550.0, -585.0]  # allnodes
scatter_t  = None       # time (years) for the scatter plot; None = last time step
dist_z     = None       # depth(s) for distribution subplots; None = use z_interest
                        # can be a list, e.g. [-100.0, -225.0]
dist_t     = None       # time(s) for distribution subplots; None = use profile_t
                        # can be a list, e.g. [100000, 500000, 1000000, 2000000]
t_start    = 100000     # skip early time steps in metrics + plots (e.g. t_start=10000)
                        # set to None to use all time steps
profile_t  = [500000, 1000000]     # time(s) for the depth profile plot; None = last time step
                        # can also be a list, e.g. [500000, 1000000]
# ─────────────────────────────────────────────────────────────────────────────

reader = SurrogateReader(engine_path, config_path=config_path)

if validation_path is not None:
    reader.load_validation(validation_path, t_start=t_start)
else:
    # No OGS validation set: generate prior samples and evaluate the surrogate.
    # Scatter and distribution plots (which need reference data) will be skipped.
    reader.forward_uq(n=10000)

# %% 4. Save validation metrics to disk
if reader.valid_y is not None:
    reader.save_metrics(output_dir=output_dir)

# %% 5. Plot 1 – Scatter (validation data only)
if reader.valid_y is not None:
    print("\nGenerating Plot 1: scatter...")
    for path in reader.plot_scatter(output_dir=output_dir, t=scatter_t):
        print(f"  Saved: {path}")
        _show(path)

# %% 6. Plot 2 – Stratigraphy + time series (one file per depth)
print("\nGenerating Plot 2: stratigraphy + time series...")
for path in reader.plot_timeseries(z_interest=z_interest, output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

# %% 6b. Plot 2b – Multi-depth grid (all depths in one figure)
print("\nGenerating Plot 2b: timeseries grid (all depths)...")
for path in reader.plot_timeseries_grid(z_interest=z_interest, output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

# %% 7. Plot 3 – Sobol sensitivity heatmap
print("\nGenerating Plot 3: Sobol heatmap...")
for path in reader.plot_sobol(z_interest=z_interest, output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

# %% 8. Plot 4 – Distribution subplots (rows = depths, cols = time steps)
# Defaults: z_interest for depths, profile_t for time steps
print("\nGenerating Plot 4: distribution subplots...")
_z = dist_z if dist_z is not None else z_interest
_t = dist_t if dist_t is not None else profile_t
path = reader.plot_distribution(z=_z, t=_t, output_dir=output_dir)
if path:
    print(f"  Saved: {path}")
    _show(path)

# %% 9. Plot 5 – Depth profile (concentration vs all depths at fixed time steps)
print("\nGenerating Plot 5: depth profile (all nodes, one plot per time step)...")
for path in reader.plot_depth_profile(t=profile_t, output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

# %% 10. Plot 6 – Surrogate uncertainty for a single input sample
print("\nGenerating Plot 6: surrogate uncertainty for one sample...")
for path in reader.plot_surrogate_uncertainty(
        x_sample=reader.X_val[0],
        z_interest=z_interest,
        output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

# %%
