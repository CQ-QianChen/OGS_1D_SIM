"""
convergence_sweep_plot.py -

Reads a set of surrogates trained at different training-point counts (TP) —
either produced by convergence_sweep_train.py, or any other collection of
engine.pkl files you point it at — and plots how the pooled validation
metrics (R2, NRMSE, mean/std error; see src_surrogates/validation.py's
pooled_validation_error()) change as TP grows. This is a standalone
diagnostic/model-comparison tool: it does not touch experiments/*.yaml, does
not register anything in engines.json, and only reads engines, never trains.

Why pooled metrics, not the macro ones
----------------------------------------
The per-location "mean over observation locations" metrics in
training_summary.txt can be dominated by a handful of near-zero-signal
locations/time-steps (see docs/validation_explained.html for the full
derivation) and swing across dozens of orders of magnitude between two
otherwise-similar engines. That noise would drown out the convergence trend
this plot exists to show, so this script always uses the pooled metrics.

Usage
-----
Point SWEEP_DIRS at one or more folders that directly contain tp_*/engine.pkl
subfolders (as produced by convergence_sweep_train.py), OR list individual
(label, engine.pkl path, training_points) tuples by hand in ENGINES_MANUAL if
your engines don't follow that layout (e.g. comparing existing engine_v1..v8
that happen to share the same setup/QoI/PCE options). Then run:

    python convergence_sweep_plot.py
"""
# %% 1. Setup Environment Paths and Imports
import sys
import re
from pathlib import Path

if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    script_dir = Path.cwd()

for path in [str(script_dir), str(script_dir.parent)]:
    if path not in sys.path:
        sys.path.append(path)

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.usetex"] = False
import matplotlib.pyplot as plt

from src_surrogates.scaling import descale_data, descale_std
from src_surrogates.validation import pooled_validation_error

# %% 2. USER CONFIGURATION ---------------------------------------------------
# Option A: folders produced by convergence_sweep_train.py, each containing
# tp_<N>/engine.pkl subfolders. TP is parsed from the "tp_<N>" folder name.
SWEEP_DIRS = [
    Path("Setup1/convergence_sweep/aPCE_FastARDExtended_I-129_1N_q05d4"),
]

# Option B: hand-picked engines that don't follow the tp_<N>/ layout, e.g.
# comparing existing engine_v* results. Each tuple is
# (label_for_legend, path_to_engine.pkl, training_points_for_x_axis).
# Leave empty to rely only on SWEEP_DIRS.
ENGINES_MANUAL = [
    # ("v1", Path("Setup4/surrogate_results/engine_v1/engine.pkl"), 1000),
    # ("v8", Path("Setup4/surrogate_results/engine_v8/engine.pkl"), 2000),
]

OUTPUT_DIR = Path("Setup1/convergence_sweep")   # where the plot(s) get saved
# -----------------------------------------------------------------------------


def _collect_from_sweep_dir(sweep_dir):
    """Find tp_<N>/engine.pkl under sweep_dir, sorted by N."""
    found = []
    for tp_dir in sorted(sweep_dir.glob("tp_*")):
        m = re.match(r"tp_(\d+)$", tp_dir.name)
        engine_file = tp_dir / "engine.pkl"
        if m and engine_file.exists():
            found.append((f"TP={m.group(1)}", engine_file, int(m.group(1))))
    return found


def _pooled_metrics_for_engine(engine_path):
    """Load engine.pkl, evaluate it on its OWN stored validation set (x_valid/
    y_valid, saved at training time), and return pooled_validation_error()'s
    dict — same computation training_summary.txt's pooled table uses."""
    engine = joblib.load(engine_path)
    X_val = getattr(engine.exp_design, "x_valid", None)
    if X_val is None:
        raise ValueError(f"{engine_path} has no stored validation data (x_valid is None) — "
                          "cannot compute validation metrics for the convergence plot.")
    sc = getattr(engine, "scaling_config", None)
    y_pred, _ = engine.eval_metamodel(X_val)
    if sc is not None:
        y_pred = descale_data(y_pred, sc)
        valid_y = descale_data(engine.exp_design.y_valid, sc)
    else:
        valid_y = engine.exp_design.y_valid
    return pooled_validation_error(true_y=valid_y, sim_y=y_pred), engine.out_names


# %% 3. Collect all (label, engine_path, tp) entries -------------------------
entries = list(ENGINES_MANUAL)
for sweep_dir in SWEEP_DIRS:
    if not sweep_dir.exists():
        print(f"WARNING: sweep dir not found, skipping: {sweep_dir}")
        continue
    entries.extend(_collect_from_sweep_dir(sweep_dir))

if not entries:
    raise SystemExit("No engines found. Point SWEEP_DIRS or ENGINES_MANUAL at trained engine.pkl files.")

entries.sort(key=lambda e: e[2])  # sort by training points for a clean x-axis
print(f"Found {len(entries)} engines:")
for label, path, tp in entries:
    print(f"  TP={tp:>6}  {label:<12} {path}")

# %% 4. Compute pooled metrics for each engine --------------------------------
tp_values = []
per_output = {}  # out_name -> {metric_name: [values in tp order]}

for label, path, tp in entries:
    pm, out_names = _pooled_metrics_for_engine(path)
    tp_values.append(tp)
    for out in out_names:
        d = per_output.setdefault(out, {
            "r2_pooled": [], "rmse_pooled": [], "nrmse_range": [],
            "mean_error_pooled": [], "std_error_pooled": [],
        })
        for metric in d:
            d[metric].append(pm[metric][out])

tp_values = np.array(tp_values)

# %% 5. Plot: one figure per metric, one line per output ----------------------
# Reset to matplotlib defaults here: importing bayesvalidrox (via
# train_surrogate / pooled_validation_error above) applies its own
# bayesvalidrox.mplstyle, which sets text.usetex=True (no LaTeX installed in
# this environment) and 30pt fonts sized for a 24x16 figure — both wrong for
# this 11x8 multi-panel plot.
matplotlib.rcdefaults()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRIC_PANELS = [
    ("r2_pooled",         "Pooled R2",          False),
    ("nrmse_range",       "NRMSE (over field range)", True),
    ("mean_error_pooled", "Pooled mean error",       False),
    ("std_error_pooled",  "Pooled std error",        False),
]

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
axes = axes.ravel()

for ax, (metric_key, metric_label, as_percent) in zip(axes, METRIC_PANELS):
    for out_name, d in per_output.items():
        y = np.array(d[metric_key], dtype=float)
        if as_percent:
            y = y * 100
        ax.plot(tp_values, y, marker="o", label=str(out_name))
    ax.set_title(metric_label)
    ax.set_xlabel("Training points")
    ax.set_ylabel(metric_label + (" [%]" if as_percent else ""))
    ax.grid(True, alpha=0.3)
    if metric_key == "r2_pooled":
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6)

axes[0].legend(loc="best", fontsize=8)
fig.suptitle("Surrogate convergence vs. training points (pooled validation metrics)")
fig.tight_layout(rect=[0, 0, 1, 0.96])

out_path = OUTPUT_DIR / "convergence_pooled_metrics.png"
fig.savefig(out_path, dpi=150)
print(f"\nSaved: {out_path}")

# %% 5b. Standalone R2-vs-training-points plot -------------------------------
fig_r2, ax_r2 = plt.subplots(figsize=(7, 5))
for out_name, d in per_output.items():
    y = np.array(d["r2_pooled"], dtype=float)
    ax_r2.plot(tp_values, y, marker="o", label=str(out_name))
ax_r2.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
ax_r2.set_xlabel("Training points")
ax_r2.set_ylabel("Pooled R2")
ax_r2.set_title("Surrogate convergence: R2 vs. training points")
ax_r2.grid(True, alpha=0.3)
if len(per_output) > 1:
    ax_r2.legend(loc="best", fontsize=9)
fig_r2.tight_layout()

r2_path = OUTPUT_DIR / "convergence_r2_vs_tp.png"
fig_r2.savefig(r2_path, dpi=150)
print(f"Saved: {r2_path}")

# %% 6. Print a plain-text summary table too, for a quick numeric look --------
print("\nPooled R2 vs training points:")
header = f"{'TP':>8}" + "".join(f"  {str(o):>22}" for o in per_output)
print(header)
for i, tp in enumerate(tp_values):
    row = f"{tp:>8}"
    for out_name, d in per_output.items():
        row += f"  {d['r2_pooled'][i]:>22.4f}"
    print(row)

if matplotlib.get_backend().lower() != "agg":
    plt.show()

# %%
