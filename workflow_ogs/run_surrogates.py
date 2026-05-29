"""
This script sets up and trains surrogate models using bvr 
It is used for development. What works here is added to the runner.py files. 
"""

# %%
import joblib
import numpy as np
import yaml
from pathlib import Path
import sys

# Ensure the script directory is in the path to load local libraries if needed
if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    # Fallback to current working directory when running interactively (e.g. Jupyter or VS Code Interactive Window)
    script_dir = Path.cwd()

script_dir_str = str(script_dir)
if script_dir_str not in sys.path:
    sys.path.append(script_dir_str)

# Import modules
from src_surrogates import prepare_data, validation
from ogs_bvr_adapter import load_and_extract_data

import bayesvalidrox
from bayesvalidrox import (PyLinkForwardModel, ExpDesigns, 
PCE, GPESkl, GPEGPy, Engine, Sobol, PostProcessing)

# %% Setup inputs
# Input settings
parameters_path = script_dir / "inputs" / "setup_1_parameters.yaml"
config_path = script_dir / "inputs" / "config_python_bc.yaml"
rock_layers_path = script_dir / 'inputs' / 'rock_layers_params'

results_folder = script_dir / 'Setup1'

# Training and validation data paths (if available)
training_path = results_folder / 'ModelData' / 'samples_500_seed21_sobol.npz'
validation_path = results_folder / 'ModelData/samples_200_seed21_random.npz'

# %% Surrogate inputs 
# Surrogate inputs: 
n_init = 500

output_qoi = "I-129"
z_interest = [-225.0] #[-40.0, -100.0, -151.0, -225.0, -285.0, -305]
t_interest = [100000.0]

# %% Load configurations and define database paths
with open(parameters_path, "r") as f:
    uncertain_parameters = yaml.safe_load(f)

with open(config_path, "r") as f:
    base_config = yaml.safe_load(f)

# Resolve directories dynamically relative to the workspace root
rock_data_dir = script_dir.parent / "data" / "rock_data"
nuclide_data_dir = script_dir.parent / "data" / "nuclide_data"

# %% Load inputs, if provided 
if training_path is not None:
    X_train, train_output_at_x, param_names, t_values_array = load_and_extract_data(
        training_path, output_qoi, z_interest, t_interest
    )
    
if validation_path is not None:
    X_val, valid_y, _, _ = load_and_extract_data(
        validation_path, output_qoi, z_interest, t_interest
    )
    
# %% 1. Setup the forward model  
model = PyLinkForwardModel()
model.link_type = "Function"  # Use "Function" link type to wrap python function
model.py_file = "ogs_bvr_adapter"  # Module file name (without .py)
model.name = "OGSModel"

# Determine output names dynamically from loaded training dataset or fallback calculation
if training_path is not None:
    output_names = list(train_output_at_x.keys())
else:
    output_names = prepare_data.get_output_names(z_interest, t_interest, output_qoi)

# Identify aligned parameters list
param_names = prepare_data.get_param_names(uncertain_parameters)
model.output.names = output_names

# Pass all parameters to the adapter's keyword arguments
model.func_args = {
    "quantity_of_interests": [output_qoi],
    "final_config": base_config,
    "uncertain_parameters": uncertain_parameters,
    "param_names": param_names,
    "z_interest": z_interest,
    "t_interest": t_interest,
    "default_qoi": output_qoi,
    "parallel": False,
    "cleanup": True
}

# %% 2. Create the Input parameter space in aligned order and names
inputs = prepare_data.create_input_space(
    param_names=param_names,
    base_config=base_config,
    rock_data_dir=rock_data_dir,
    nuclide_data_dir=nuclide_data_dir,
    uncertain_parameters=uncertain_parameters
)

# %% 3. Create Experimental design object 
# For normal training: 
exp_design = ExpDesigns(input_object=inputs, 
                       sampling_method='user' if training_path is not None else 'sobol',
                       n_init_samples=n_init)

# For sequential training: 
# exp_design = ExpDesigns(inputs, 
#                         sampling_method='user' if training_path is not None else 'sobol',
#                         n_init_samples=n_init, 
#                         n_max_samples = n_max, 
#                         tradeoff_scheme='exploit_only',    
#                         explore_method='random', 
#                         n_candidates = 1000, 
#                         n_cand_groups = 2,
#                         exploit_method = "VarOptDesign",
#                         util_func = "ALM"
#                         )
exp_design.init_param_space()

# Assign the training inputs (X_train) matching the parameter ordering
if training_path is not None: 
    exp_design.x = X_train[0:n_init, :]
    exp_design.y = {}
    for key in model.output.names: 
        exp_design.y[key] = train_output_at_x[key][0:n_init, :]
    exp_design.y['x_values'] = t_values_array

if validation_path is not None: 
    exp_design.x_valid = X_val
    exp_design.y_valid = valid_y

# %% 3. Surrogate training: single 

# PCE surrogate 
MetaModelOpts = PCE(input_obj=inputs, 
                    meta_model_type="aPCE",
                    pce_reg_method="FastARDExtended",  # FastARD
                    pce_q_norm=0.5,     # 0.85 if NDIM < 5 else 0.5
                    pce_deg=[4], 
                    )

# # SKL GP 
# MetaModelOpts = GPESkl(input_obj=inputs, 
#                         auto_select=False, 
#                         kernel_type='RBF', 
#                         n_restarts=50,
#                         nugget=1e-5,
#                         isotropy=False,
#                         noisy=True, 
#                         normalize_x_method='standard'
#                         )

# GPyTorch GP
# MetaModelOpts = GPEGPy(input_obj=inputs, 
#                        auto_select=False, 
#                         n_restarts=10,
#                         nugget=1e-5,
#                         kernel_type='RBF', 
#                         isotropy=False,
#                         noisy=True, 
#                         normalize_x_method='norm',
#                         norm_y=True, 
#                         lr=0.05, 
#                         training_iter=150
#                         )

engine = Engine(MetaModelOpts, model, exp_design)
engine.train_normal(parallel=False, verbose=True)

# Save engine: Change name/folder if needed
engine_path = results_folder / 'surrogate_results'
if not engine_path.exists():
    engine_path.mkdir()

joblib.dump(engine, engine_path / f'engine_pce_{output_qoi}_{n_init}TP.pkl')

# %% 4. Post-processing
import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = False

post = PostProcessing(engine)
# Plot the evolution of sequential design diagnostics (e.g. KLD, BME, LOOCV error)
post.plot_seq_design_diagnostics()

print("Diagnostics plotted and saved.")

# Additional validation criteria 
y_pred, y_std = engine.eval_metamodel(X_val)

valid_dict = validation.validation_error(true_y=engine.exp_design.y_valid, 
                            sim_y=y_pred, sim_std=y_std,
                            std_metrics=True)


# %% 5 Post-processing - sobol indices
sobol = Sobol(engine)
indices = sobol.calc_indices(plot_type='line', save=False, plot=False)

# %% Plot 1: Validation scatter plot
import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = False

idx = -1
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(valid_y['-225.0'][:, idx], y_pred['-225.0'][:, idx])
# plot 1:1 line
min_val = valid_y['-225.0'][:, idx].min()
max_val = valid_y['-225.0'][:, idx].max()
ax.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--')
ax.set_xlabel("Validation")
ax.set_ylabel("Surrogate Prediction")
ax.set_title(f'{t_values_array[idx]} - R2{valid_dict["r2"]["-225.0"][idx]:.2f} - MSE{valid_dict["mse"]["-225.0"][idx]:.2e}')

# %% Plot 2: Geological layers + prediction over time at given Z
# Only if t_interest=None 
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

source =  base_config['source']

from matplotlib.patches import ConnectionPatch

for actual_z in z_interest:
    actual_z = str(actual_z)
    # --- Setup and Grid ---
    # Using width_ratios [1, 2.5] for a balanced thick column and wide plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10), gridspec_kw={'width_ratios': [1, 3]})

    # --- LEFT: Thick Stratigraphic Column ---
    units_sorted = sorted(base_config['units'].items(), key=lambda x: x[1], reverse=True)
    unit_names = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z = [u[1] for u in units_sorted]

    # From surrogate
    mean_x = np.mean(y_pred[actual_z], axis=0)
    std_x = np.std(y_pred[actual_z], axis=0)
    p05 = mean_x - 1 * std_x
    p95 = mean_x + 1 * std_x

    # # From model 
    mean_x_val = np.mean(valid_y[actual_z], axis=0)
    std_x_val = np.std(valid_y[actual_z], axis=0)
    p05_val = mean_x_val - 1.0 * std_x_val
    p95_val = mean_x_val + 1.0 * std_x_val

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
    # ax2.plot(t_yrs, mean_x, color='black', lw=2, label='surrogate')
    # ax2.fill_between(t_yrs, p05, p95, color='black', alpha=0.15)

    ax2.plot(t_yrs, mean_x_val, color='blue', lw=2, label='Mean prediction')
    ax2.fill_between(t_yrs, p05_val, p95_val, color='blue', alpha=0.15, label='5-95% Uncertainty')

    ax2.set_xlabel("Time [years]")
    ax2.set_ylabel("Concentration")
    ax2.set_title(f"Concentration at Depth {float(actual_z):.1f} m")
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

# %% Plot 3: Sobol indices heatmaps
import seaborn as sns
import pandas as pd
def plot_sobol_heatmap(sobol_dict, index_type='ST'):
    """
    Visualizes Sobol indices over time using a heatmap.
    index_type: 'S1' (First order) or 'ST' (Total)
    """
    # 1. Convert dictionary to a DataFrame
    # We flatten the array([[values]]) structure into a 1D list for each param
    df_dict = {}
    for param, values in sobol_dict[index_type].items():
        # Flatten the nested array
        df_dict[param] = values.flatten()
        
    df = pd.DataFrame(df_dict).T  # Transpose so rows = Parameters, cols = Timesteps
    
    # 2. Filtering (Optional but recommended)
    # Remove parameters that are 0 or NaN throughout the entire simulation
    # to keep the plot clean.
    df_filtered = df.dropna(how='all').fillna(0)
    # Keep only params where max sensitivity > 0.01
    df_filtered = df_filtered[df_filtered.max(axis=1) > 0.01]

    # 3. Plotting
    plt.figure(figsize=(14, 10))
    
    # Use 'magma' or 'viridis' for better visibility of small values
    sns.heatmap(df_filtered, 
                cmap='magma', 
                cbar_kws={'label': f'Sobol Index ({index_type})'},
                linewidths=0.1, 
                linecolor='gray')

    plt.title(f'Temporal Evolution of {index_type} Sobol Indices', fontsize=16)
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Input Parameters', fontsize=12)
    
    plt.tight_layout()
    plt.show()

# Run the function
plot_sobol_heatmap(indices[str(z_interest[0])], index_type='ST')

# %%
