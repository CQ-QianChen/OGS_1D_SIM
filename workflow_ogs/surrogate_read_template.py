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
  5  single-sample UQ – surrogate mean ± std for one parameter set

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

# %% 2. User Configuration  ← only edit this block
# ─────────────────────────────────────────────────────────────────────────────
engine_path     = script_dir / 'Setup1' / 'surrogate_results' / 'engine_aPCE_FastARDExtended_I-129_2000TP.pkl'
validation_path = script_dir / 'Setup1' / 'model_results' / 'samples_500_seed21_random.npz'  # set None to skip
config_path     = script_dir / 'inputs' / 'config_python_bc.yaml'
output_dir      = script_dir / 'Setup1' / 'surrogate_results'

z_interest = [-225.0]   # depths to plot — must be a subset of the trained depths
scatter_t  = None       # time (years) for the scatter plot; None = last time step
dist_z     = None       # depth for the distribution plot; None = first of z_interest
dist_t     = None       # time for the distribution plot; None = last time step
# ─────────────────────────────────────────────────────────────────────────────

# %% 3. Load surrogate (metadata is read automatically from the engine file)
reader = SurrogateReader(engine_path, config_path=config_path)

# %% 4. Load validation data — or fall back to forward UQ if no file is given
if validation_path is not None:
    reader.load_validation(validation_path)
else:
    # No OGS validation set: generate prior samples and evaluate the surrogate.
    # Scatter and distribution plots (which need reference data) will be skipped.
    reader.forward_uq(n=10000)

# %% 5. Plot 1 – Scatter (validation data only)
if reader.valid_y is not None:
    print("\nGenerating Plot 1: scatter...")
    for path in reader.plot_scatter(output_dir=output_dir, t=scatter_t):
        print(f"  Saved: {path}")
        _show(path)

# %% 6. Plot 2 – Stratigraphy + time series
print("\nGenerating Plot 2: stratigraphy + time series...")
for path in reader.plot_timeseries(z_interest=z_interest, output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

# %% 7. Plot 3 – Sobol sensitivity heatmap
print("\nGenerating Plot 3: Sobol heatmap...")
for path in reader.plot_sobol(z_interest=z_interest, output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

# %% 8. Plot 4 – Distribution at a single (z, t) (validation data only)
if reader.valid_y is not None:
    print("\nGenerating Plot 4: distribution...")
    _z = dist_z if dist_z is not None else z_interest[0]
    path = reader.plot_distribution(z=_z, t=dist_t, output_dir=output_dir)
    if path:
        print(f"  Saved: {path}")
        _show(path)

# %% 9. Plot 5 – Surrogate uncertainty for a single input sample
print("\nGenerating Plot 5: surrogate uncertainty for one sample...")
for path in reader.plot_surrogate_uncertainty(
        x_sample=reader.X_val[0],
        z_interest=z_interest,
        output_dir=output_dir):
    print(f"  Saved: {path}")
    _show(path)

print("\nDone.")
# %%
