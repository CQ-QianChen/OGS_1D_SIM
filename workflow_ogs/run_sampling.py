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

# %% User configuration inputs 
# Config file path relative to this script
config_yaml = script_dir / "inputs" / "config_python_bc.yaml"

# Folder to save results. If None, it will create a folder based on the configuration of the uncertain parameters.
results_folder = None

# Folders to run/save the individual parallel simulations. Can be strings or pathlib Path objects.
# Defaults are set to the original locations.
model_base_dir = script_dir.parent / "model" / "material_geometry_sampling_batch_runs"
output_base_dir = script_dir.parent / "results" / "material_geometry_sampling_batch_runs"

# Whether to clean up (delete) individual simulation files after reading them to save space.
cleanup = True

# Training set settings
sample_size = 2000
sampling_method = 'sobol'  # Options: 'random', 'sobol', or 'latin_hypercube'
seed = 21

# ADDED: validation set settings — set val_sample_size to None to skip validation set generation
val_sample_size = 500       
val_sampling_method = 'random'  
val_seed = 21               

# %% Load uncertain parameters configuration
# Choose which setup parameters to load: 'setup_1_parameters.yaml' (without units) or 'setup_2_parameters.yaml' (with units)
parameters_yaml = script_dir / "inputs" / "setup_1_parameters.yaml"

print(f"Loading uncertain parameters configuration from: {parameters_yaml}")
with open(parameters_yaml, "r") as f:
    uncertain_parameters = yaml.safe_load(f)

# %% Load configuration file 
print(f"Loading base configuration from: {config_yaml}")
with open(config_yaml, "r") as f:
    config = yaml.safe_load(f)

# Keep a clean copy of the configuration
final_config = copy.deepcopy(config)

# %% Generate parameter samples 
print(f"Generating {sample_size} samples using method: '{sampling_method}' (seed={seed})...")
input_uncertain_parameters = sample_parameters(
    sample_size=sample_size, 
    uncertain_parameters=uncertain_parameters, 
    sampling_method=sampling_method,
    seed=seed
)

# %% Display generated sample information 
print("\nGenerated Sample Parameter Keys:")
print(input_uncertain_parameters.keys())

# Print a quick preview of geometry and material properties samples
if "units" in input_uncertain_parameters:
    print("\nGeometry Samples Preview (first 3 values):")
    for layer, samples in input_uncertain_parameters["units"].items():
        print(f"  {layer}: {samples[:3]}")

if "material_properties" in input_uncertain_parameters:
    print("\nMaterial Properties Preview for Tertiary (first 3 values):")
    tertiary_props = input_uncertain_parameters["material_properties"].get("Tertiary", {})
    for prop_name, samples in tertiary_props.items():
        print(f"  Tertiary_{prop_name}: {samples[:3]}")

# %% Run model 
output_model = run_model(sampled_parameters=input_uncertain_parameters, 
                        quantity_of_interests=["I-129", "I-129Flux"], sample_size=sample_size,
                        final_config=final_config, 
                        uncertain_parameters=uncertain_parameters, 
                        parallel=True,
                        model_base_dir=model_base_dir,
                        output_base_dir=output_base_dir,
                        cleanup=cleanup)

# %% Save the structured dictionaries to files
if results_folder is None:
    if 'units' in uncertain_parameters:
        results_folder = script_dir / 'Setup2' / 'model_results'
    else:
        results_folder = script_dir / 'Setup1' / 'model_results'

if not results_folder.exists():
    results_folder.mkdir(parents=True)

# # 1. Save inputs and outputs as separate .npy files (easiest to read/load individually)
# save_file_inputs = results_folder / f"samples_{sample_size}_seed{seed}_{sampling_method}.npy"
# save_file_outputs = results_folder / f"outputs_{sample_size}_seed{seed}_{sampling_method}.npy"

# print(f"\nSaving generated samples to: {save_file_inputs}")
# np.save(save_file_inputs, input_uncertain_parameters)

# print(f"Saving simulation outputs to: {save_file_outputs}")
# np.save(save_file_outputs, output_model)
# print("Data saved successfully.")

# 2. Alternatively, to save both in a single compressed .npz file (lighter and keeps them grouped):
save_file_npz = results_folder / f"samples_{sample_size}_seed{seed}_{sampling_method}.npz"
np.savez_compressed(save_file_npz, inputs=input_uncertain_parameters, outputs=output_model)
print(f'Saved data to: {save_file_npz}')

# ADDED: generate and save validation set after training set; skipped if val_sample_size is None
if val_sample_size is not None:
    print(f"\nGenerating {val_sample_size} validation samples using method: '{val_sampling_method}' (seed={val_seed})...")
    val_uncertain_parameters = sample_parameters(  # ADDED
        sample_size=val_sample_size,
        uncertain_parameters=uncertain_parameters,
        sampling_method=val_sampling_method,
        seed=val_seed
    )
    val_output_model = run_model(  # ADDED
        sampled_parameters=val_uncertain_parameters,
        quantity_of_interests=["I-129", "I-129Flux"],
        sample_size=val_sample_size,
        final_config=copy.deepcopy(config),
        uncertain_parameters=uncertain_parameters,
        parallel=True,
        model_base_dir=model_base_dir,
        output_base_dir=output_base_dir,
        cleanup=cleanup
    )
    val_file_npz = results_folder / f"samples_{val_sample_size}_seed{val_seed}_{val_sampling_method}.npz"  # ADDED
    np.savez_compressed(val_file_npz, inputs=val_uncertain_parameters, outputs=val_output_model)  # ADDED
    print(f'Saved validation data to: {val_file_npz}')  # ADDED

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
    plt.show()
# %%
