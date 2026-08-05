"""
surrogate_read_template.py -
Load a saved BVR surrogate, evaluate it on validation data, and generate all
diagnostic plots + an HTML report. The ONLY line you edit is EXPERIMENT below —
everything else (engine path, validation data, config, depths, time steps and
every plot option) is read from that one experiment yaml's `surrogate:` and
`plots:` blocks.

Plots saved to the experiment's surrogate_results_dir:
  1  scatter          – surrogate vs OGS at a chosen time step
  2  timeseries       – stratigraphy column + concentration bands
  3  sobol heatmap    – Sobol sensitivity indices over time
  4  distribution     – histogram at a single (z, t) point
  5  depth profile    – concentration vs all depth nodes at fixed time steps
  6  single-sample UQ – surrogate mean ± std for one parameter set

If the experiment has no validation data, plots 1 and 4 (which need OGS
reference data) are skipped automatically and the rest use forward-UQ samples.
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
    """Display a saved PNG/GIF inline (VS Code Interactive) or skip silently.
    embed=True keeps GIFs animated (otherwise only the first frame shows)."""
    if _HAS_IPY and path is not None:
        _ipy_display(_IpyImage(filename=str(path), embed=True))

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

from src_surrogates.experiment import Experiment
from src_surrogates.reader import SurrogateReader

# %% 1b. (optional) browse every engine on disk. Not needed — the engine path is
# derived from the experiment below. Uncomment if you want to look around:
# SurrogateReader.find_engines(script_dir)

# %% 2. Choose the experiment — the SAME yaml stages 1 & 2 used. Nothing else to edit.
# ─────────────────────────────────────────────────────────────────────────────
EXPERIMENT = "setup4_n2000.yaml"
# ─────────────────────────────────────────────────────────────────────────────

exp = Experiment.load(EXPERIMENT)
print(exp.describe())
exp.require_engine()

# %% 3. Build the reader. from_experiment() derives the engine path, config, qoi
# unit and plot options from the yaml and loads validation data (or forward-UQ if
# none exists). After this, the reader is ready to plot.
reader = SurrogateReader.from_experiment(exp)
out = exp.surrogate_results_dir

# %% Plot 1 – scatter (surrogate vs OGS at one time step)
reader.plot_scatter(output_dir=out, show=_show)  #, t=1_000_000

# %% Plot 2 – stratigraphy + concentration time series (one file per depth)
reader.plot_timeseries(output_dir=out, show=_show)  #, z_interest=[-225.0]

# %% Plot 2b – timeseries grid (all depths in one figure)
reader.plot_timeseries_grid(output_dir=out, show=_show)  #, z_interest=[-100.0, -225.0]

# %% Plot 3 – Sobol sensitivity heatmap
reader.plot_sobol(output_dir=out, show=_show)  #, z_interest=[-225.0]

# %% Plot 4 – distribution subplots (rows = depths, cols = time steps)
reader.plot_distribution(output_dir=out, show=_show)  #, z=[-225.0], t=[500000, 1000000]

# %% Plot 5 – depth profile (concentration vs depth at fixed time steps)
reader.plot_depth_profile(output_dir=out, show=_show)  #, t=[100000, 1000000]

# %% Plot 5b – animated depth profile (GIF of the plume over time)
reader.plot_depth_profile_gif(output_dir=out, show=_show)  #, t=[100000, 1000000], n_interp=10, fps=8

# %% Plot 6 – surrogate uncertainty for one input sample.
# With no x_sample it uses plots.uq_sample_index (default 0); pass an explicit
# vector to pick a scenario, e.g. x_sample=reader.X_val[5].
reader.plot_surrogate_uncertainty(output_dir=out, show=_show)  #, x_sample=reader.X_val[5]

# %% Build the HTML report — collects every plot/GIF saved in `out` into one
# self-contained report.html. run_all() already does this; run this cell when you
# rendered plots individually above and still want the report.
report_path = reader.build_report(output_dir=out)
print(f"Open in a browser: {report_path}")

# %%  Run everything at once — every plot + metrics + HTML report.
report_path = reader.run_all(output_dir=out, show=_show)

# ════════════════════════════════════════════════════════════════════════════
#  …OR render plots one at a time. With no extra args each line is driven entirely
#  by the yaml `plots:` block (depths, time steps, gif speed), and plots that need
#  validation data skip themselves cleanly in forward-UQ mode. Run only the cells
#  you want. The commented-out args after each `#,` show what you can pass to
#  override the yaml for a quick one-off — uncomment and edit as needed.
# ════════════════════════════════════════════════════════════════════════════