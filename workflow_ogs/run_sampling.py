"""
Main script to perform parameter sampling for OGS simulation batch runs and running the OGS model
Supports random sampling (via SciPy) and Quasi-Monte Carlo sampling (via SciPy QMC).

Changes compared to the version in the notebook:
1. **Added sampling functions**: Added sampling methods (e.g., Sobol and Latin Hypercube) using 
    `scipy.stats.qmc` and PPF transformations. 
2. **Fixed Rank Correlation**: In random mode, independent samples are generated using a shared random state.
3. **Dynamic Path Resolution**: Paths are resolved dynamically to avoid working directory issues.
4. **Units Geometry Support**: Integrates geometry parameter boundaries into the sampling design.

Main Changes: 
- Saved the uncertain parameters in a .yaml file to be read (declutter, consistent)
- Separated the sampling and running of the model, saved the functions in .py files 
- Removed the need for the "sampling_funcs" variable. It reads what uncertain parameters are given
and calls the functions accordingly

"""

# %% Imports 
import numpy as np
import yaml
import copy
from pathlib import Path
import sys

# Ensure the script directory is in the path to load our custom sampling library
if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    # Fallback to current working directory when running interactively (e.g. Jupyter or VS Code Interactive Window)
    script_dir = Path.cwd()

script_dir_str = str(script_dir)
project_root_str = str(script_dir.parent)
for path in [script_dir_str, project_root_str]:
    if path not in sys.path:
        sys.path.append(path)

from ogs_model.sampling_fun import sample_parameters
from ogs_model.model_fun import run_model
from experiment import Experiment   # single source of truth for all settings

# %% User configuration inputs
# The ONLY thing to choose here is which experiment to run. Everything else
# (setup, sizes, seeds, methods, output paths) is read from that one yaml file
# in experiments/, so stages 1-3 can never drift out of sync.
EXPERIMENT = "setup2_n1000.yaml"

exp = Experiment.load(EXPERIMENT)
print(exp.describe())

# %% Load uncertain parameters + base configuration (paths derived from the experiment)
print(f"\nLoading uncertain parameters from: {exp.parameters_path}")
with open(exp.parameters_path, "r") as f:
    uncertain_parameters = yaml.safe_load(f)

print(f"Loading base configuration from: {exp.config_path}")
with open(exp.config_path, "r") as f:
    config = yaml.safe_load(f)

results_folder = exp.model_results_dir
results_folder.mkdir(parents=True, exist_ok=True)


def _count_samples(output_model):
    """Best-effort count of how many samples actually produced output."""
    try:
        nuclide = next(iter(output_model.values()))
        series = next(iter(nuclide.values()))
        return len(series)
    except Exception:
        return None


def sample_and_run(sample_set, role):
    """Sample parameters, run OGS, save the .npz, and drop a manifest receipt."""
    print(f"\n[{role}] Generating {sample_set.size} samples "
          f"using '{sample_set.method}' (seed={sample_set.seed})...")
    sampled = sample_parameters(
        sample_size=sample_set.size,
        uncertain_parameters=uncertain_parameters,
        sampling_method=sample_set.method,
        seed=sample_set.seed,
    )

    if role == "train":
        # Quick preview so the user can eyeball the draw before the long OGS run
        print("Generated Sample Parameter Keys:", list(sampled.keys()))
        if "units" in sampled:
            print("Geometry samples preview (first 3):")
            for layer, vals in sampled["units"].items():
                print(f"  {layer}: {vals[:3]}")
        if "material_properties" in sampled:
            tertiary = sampled["material_properties"].get("Tertiary", {})
            if tertiary:
                print("Material preview for Tertiary (first 3):")
                for prop, vals in tertiary.items():
                    print(f"  Tertiary_{prop}: {vals[:3]}")

    output_model = run_model(
        sampled_parameters=sampled,
        quantity_of_interests=exp.qois,
        sample_size=sample_set.size,
        final_config=copy.deepcopy(config),
        uncertain_parameters=uncertain_parameters,
        parallel=True,
        model_base_dir=exp.model_base_dir,
        output_base_dir=exp.output_base_dir,
        cleanup=exp.cleanup,
    )

    out_path = results_folder / sample_set.filename
    np.savez_compressed(out_path, inputs=sampled, outputs=output_model)
    n_ok = _count_samples(output_model)
    exp.write_manifest(out_path, stage=f"sampling/{role}", extra={
        "kind": "model_results",
        "role": role,
        "sampling": {"size": sample_set.size, "method": sample_set.method, "seed": sample_set.seed},
        "qois": exp.qois,
        "n_requested": sample_set.size,
        "n_succeeded": n_ok,
        "n_failed": None if n_ok is None else sample_set.size - n_ok,
    })
    print(f"[{role}] Saved {out_path}  ({n_ok}/{sample_set.size} samples)")
    return sampled, output_model


# %% Run the training set (and validation set, if the experiment defines one)
input_uncertain_parameters, output_model = sample_and_run(exp.train, "train")

if exp.val is not None:
    sample_and_run(exp.val, "val")

# %% 
from ogs_bvr_adapter import change_output_format, get_output_at_z
x_of_interest = [-225.0]
output_type = 'I-129'
final_output, z_values_array, t_values_array = change_output_format(output_model, save_name=None)
train_output_at_x = get_output_at_z(final_output, z_values_array, x_of_interest,
                              nuclide=output_type)


layers_colors = {
    'Quaternary': 'peru',              # Brownish earth tone
    'Tertiary': 'tan',                 # Lighter earth tone
    
    # Jurassic Group (Greens/Teals)
    'Jurassic_Upper': 'seagreen',      
    'Jurassic_Middle_sequence1': 'mediumaquamarine',
    'Jurassic_Middle_sequence2': 'turquoise',
    
    # The Clay Highlight
    'Opalinus_Clay': 'lemonchiffon',           # Yellow hue as requested
    
    # Lower Jurassic (Blues)
    'Jurassic_Lower_sequence1': 'steelblue',
    'Jurassic_Lower_sequence2': 'cornflowerblue',
    
    # Triassic Layers (Pinks/Purples/Greys)
    'Keuper_sequence3': 'rosybrown',
    'Muschelkalk_Lower': 'lightsteelblue'
}

source =  config['source']
# %% Mean values: normal surrogate
import matplotlib  # ADDED: configure before importing pyplot
matplotlib.use('Agg')  # ADDED: non-interactive backend — no display available on server
matplotlib.rcParams['text.usetex'] = False  # ADDED: latex not installed on server
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch


for actual_z in x_of_interest:
    # --- Setup and Grid ---
    # Using width_ratios [1, 2.5] for a balanced thick column and wide plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10), gridspec_kw={'width_ratios': [1, 3]})

    # --- LEFT: Thick Stratigraphic Column ---
    units_sorted = sorted(config['units'].items(), key=lambda x: x[1], reverse=True)
    unit_names = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z = [u[1] for u in units_sorted]

    # From surrogate
    mean_x = np.mean(train_output_at_x[actual_z], axis=0)
    std_x = np.std(train_output_at_x[actual_z], axis=0)
    p05 = mean_x - 1 * std_x
    p95 = mean_x + 1 * std_x

    for i in range(len(unit_z)-1):
        name = unit_names[i+1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z[i], unit_z[i+1]
        
        # Draw thick bar
        ax1.fill_betweenx(y=[z_top, z_bot], x1=-1, x2=1, color=color, alpha=0.6, edgecolor='black')
        
        # Add names inside the bars (only if height is enough to see)
        if abs(z_top - z_bot) > 15:
            ax1.text(0, (z_top + z_bot)/2, name, ha='center', va='center', fontsize=10, alpha=0.8)

    # Plot Source
    if source["type"] == "line":
        ax1.plot([0, 0], [source["start_loc"], source["end_loc"]], lw=4, color="red", label='Source', alpha=0.5)

    # Mark the selected Z point
    # ax1.plot(0, actual_z, marker='o', color='black', markersize=6)
    ax1.axhline(actual_z, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_xlim(-1.5, 1.5)
    ax1.set_xticks([])
    ax1.set_ylabel("Depth [m]")
    ax1.set_title("Stratigraphy")

    # --- RIGHT: Time Series Plot ---
    # Statistics: mean_vals, p05, p95 from earlier
    t_yrs = t_values_array
    ax2.plot(t_yrs, mean_x, color='black', lw=2, label='surrogate')
    ax2.fill_between(t_yrs, p05, p95, color='black', alpha=0.15)

    ax2.set_xlabel("Time [years]")
    ax2.set_ylabel("Concentration")
    ax2.set_title(f"Concentration at Depth {actual_z:.1f} m")
    ax2.legend(loc='upper right', fontsize=12)
    # ax2.set_xscale('log')
    ax2.set_xticks(np.arange(0, t_yrs.max()+1e5, 1e5))
    ax2.grid(True, alpha=0.3)

    # --- THE "ZOOM" LINES (ConnectionPatches) ---
    # Line 1: From selected point to top-left of the 2nd plot
    con1 = ConnectionPatch(xyA=(1, actual_z), xyB=(0, 1), coordsA="data", coordsB="axes fraction",
                        axesA=ax1, axesB=ax2, color="black", linestyle="--", alpha=0.5)

    # Line 2: From selected point to bottom-left of the 2nd plot
    con2 = ConnectionPatch(xyA=(1, actual_z), xyB=(0, 0), coordsA="data", coordsB="axes fraction",
                        axesA=ax1, axesB=ax2, color="black", linestyle="--", alpha=0.5)

    fig.add_artist(con1)
    fig.add_artist(con2)

    # plt.tight_layout()
    plt.tight_layout(w_pad=2.0)
    plt.subplots_adjust(wspace=0.35) # Bring plots closer together
    preview_path = results_folder.parent / f"sampling_preview_z{abs(int(actual_z))}.png"  # Setup{SETUP}/...
    plt.savefig(preview_path, dpi=150, bbox_inches='tight')
    print(f"Saved preview plot to: {preview_path}")
# %%
