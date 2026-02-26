"""
"""

# %% Module imports
import sys
import numpy as np
import yaml
import re
import scipy
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from pathlib import Path
import pickle

#  add src_surr.bayesvalidrox to path - 

sys.path.append(str(Path(__file__).parent / 'src_surr'))

from src.param_fun import get_params_chaospy, dict_to_array
from src_surr.prepare_data import change_output_format, get_output_at_t, get_output_at_z
from src_surr.bayesvalidrox import (
    PyLinkForwardModel,
    Observation,
    Input,
    ExpDesigns,
    PCE, GPESkl,
    Engine, 
    GSA, Sobol
)

from src_surr.postprocessing.validation import validation_error, save_valid_criteria

# %load_ext autoreload
# %autoreload 2

# %% Input data 
results_folder = Path(__file__).parent.resolve() / 'Setup1'

# Files to read 
tp_x_file = results_folder / f'samples_500_seed0_sobol.npy'
tp_y_file = results_folder / f'output_500_seed0_sobol.npz'

valid_x_path = results_folder / f'samples_200_seed21_random.npy'
valid_y_path = results_folder / f'output_200_seed21_random.npz'

layers_path = results_folder / 'setup1_geometry.yaml'   
# rock_layers_path = Path('data/rock_data')
rock_layers_path = Path(__file__).parent.resolve() / 'data' / 'rock_data'
uncertain_params = ['intrinsic_permeability', 'porosity', 'density']

# Surrogate inputs: 
n_init = 200
surr = 'pce'

# %% Read data: training -----------------------------------------------------------------------------------
# Read data
material_props_samples = np.load(tp_x_file, allow_pickle=True).item()
results_loaded = np.load(tp_y_file, allow_pickle=True)
t_values_array = results_loaded['t_values']
z_values_array = results_loaded['z_values']
final_output = results_loaded['results'].item()

# Convert data 
x_of_interest = [-100] #[-40.0, -100.0, -165.0, -225.0, -285.0 ]
tp_x, param_names = dict_to_array(material_props_samples)

output_at_x = get_output_at_z(final_output, z_values_array, x_of_interest, nuclide="I-129")
output_at_x['x_values'] = t_values_array

# %% Read data: validation -----------------------------------------------------------------------------------      
material_props_samples_valid = np.load(valid_x_path, allow_pickle=True).item()

valid_x, _ = dict_to_array(material_props_samples_valid)

valid_results_loaded = np.load(valid_y_path, allow_pickle=True)
valid_final_output = valid_results_loaded['results'].item()

valid_y = get_output_at_z(valid_final_output, z_values_array, x_of_interest, nuclide="I-129")

# %% Create model 
model = PyLinkForwardModel()
model.output.names = x_of_interest

# %% Input 
geometry = yaml.safe_load(open(layers_path, 'r'))
units = geometry['units']
rock_layers = [re.sub(r"_bottom$", "", k) for k in units.keys() if k.endswith("_bottom")]

inputs = Input()
# Layer-wise uncertain parameters
for layer in rock_layers:
    rock_layer_props_file = rock_layers_path / f"{layer}.yaml"
    with open(rock_layer_props_file, "r", encoding="utf-8") as f:
            rock_layer_props = yaml.safe_load(f)
    
    material_props_samples[layer] = {}
    for key in uncertain_params:
         info_ = rock_layer_props[key][0]["probability_distribution"]["sampled_data"]
         a, b, c, d, dist_name = get_params_chaospy(info_)
         inputs.add_marginals(
              name=f"{layer}_{key}",
              dist_type=dist_name,
              parameters=[a, b, c, d])
ExpDesign = ExpDesigns(input_object=inputs, 
                           sampling_method='user', 
                           n_init_samples=n_init, 
                           )
ExpDesign.init_param_space()

idx = None
ExpDesign.x = tp_x[:n_init]
ExpDesign.y = {}
for key in model.output.names:
    if idx is not None:
        ExpDesign.y[key] = output_at_x[key][:n_init, idx]
        if len(idx) == 1:
            ExpDesign.y[key] = ExpDesign.y[key].reshape(-1, 1)
    else: 
        ExpDesign.y[key] = output_at_x[key][:n_init, :]

# %% Surrogate training 

if surr == 'pce':
    MetaModelOpts = PCE(input_obj=inputs, 
                        meta_model_type="aPCE",
                        pce_reg_method="FastARD",
                        pce_q_norm=0.5,     # 0.85 if NDIM < 5 else 0.5
                        pce_deg=[3, 5, 7, 8, 9], 
                        )
elif surr == 'gp':
    MetaModelOpts = GPESkl(input_obj=inputs, 
                        auto_select=False, 
                        kernel_type='RBF', 
                        n_restarts=50,
                        nugget=1e-5,
                        isotropy=False,
                        noisy=True, 
                        normalize_x_method='standard'
                        )

engine = Engine(MetaModelOpts, model, ExpDesign)
engine.train_normal(parallel=False, verbose=True)

y_pred, y_std = engine.eval_metamodel(valid_x)

valid_dict = validation_error(true_y=valid_y,
                            sim_y=y_pred, sim_std=y_std,
                            std_metrics=True)

with open(results_folder / f'engine_{surr}_Ntp{n_init}_T.pkl', 'wb') as f:
    pickle.dump(engine, f)

# %% Read existing surrogate model
#read pickle file with trained engine
with open(results_folder / f'engine_{surr}_Ntp{n_init}_T.pkl', 'rb') as f:
    engine = pickle.load(f)

y_pred, y_std = engine.eval_metamodel(valid_x)

valid_dict = validation_error(true_y=valid_y,
                            sim_y=y_pred, sim_std=y_std,
                            std_metrics=True)

# %% Sensitivity analysis 
engine.exp_design.x_values = t_values_array[idx]
sobol = Sobol(engine)
indices = sobol.calc_indices(plot_type='line', save=False, plot=False)

# %% 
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

source = geometry['source']
# %%
z_plot = x_of_interest

for actual_z in z_plot:
    # --- Setup and Grid ---
    # Using width_ratios [1, 2.5] for a balanced thick column and wide plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8), gridspec_kw={'width_ratios': [1, 3]})

    # --- LEFT: Thick Stratigraphic Column ---
    units_sorted = sorted(units.items(), key=lambda x: x[1], reverse=True)
    unit_names = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z = [u[1] for u in units_sorted]

    # From surrogate
    mean_x = np.mean(y_pred[actual_z], axis=0)
    std_x = np.std(y_pred[actual_z], axis=0)
    p05 = mean_x - 1.645 * std_x
    p95 = mean_x + 1.645 * std_x

    # # From model 
    # mean_x_val = np.mean(valid_y[actual_z], axis=0)
    # std_x_val = np.std(valid_y[actual_z], axis=0)
    # p05_val = mean_x_val - 1.645 * std_x_val
    # p95_val = mean_x_val + 1.645 * std_x_val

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
    ax1.tick_params(axis='y', labelsize=18)
    ax1.set_ylabel("Depth [m]", fontsize=20)
    ax1.set_title("Stratigraphy", fontsize=20)

    # --- RIGHT: Time Series Plot ---
    # Statistics: mean_vals, p05, p95 from earlier
    t_yrs = t_values_array
    ax2.plot(t_yrs, mean_x, color='black', lw=2, label='Mean Concentration-surrogate')
    ax2.fill_between(t_yrs, p05, p95, color='black', alpha=0.15, label='5-95% Uncertainty')

    # ax2.plot(t_yrs, mean_x_val, color='blue', lw=2, label='Mean Concentration (Validation)')
    # ax2.fill_between(t_yrs, p05_val, p95_val, color='blue', alpha=0.15, label='5-95% Uncertainty (Validation)')

    ax2.set_xlabel("Time [years]", fontsize=20)
    ax2.set_ylabel("Concentration", fontsize=20)
    ax2.set_title(f"Concentration at Depth {actual_z:.1f} m", fontsize=22)
    ax2.legend(loc='upper right', fontsize=20)
    # ax2.set_xscale('log')
    ax2.set_xticks(np.arange(0, t_yrs.max()+1e5, 1e5))
    ax2.tick_params(axis='both', labelsize=18)
    ax2.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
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

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.25) # Bring plots closer together
    plt.show()
# %%
z_plot = x_of_interest

for actual_z in z_plot:
    # --- Setup and Grid ---
    # Using width_ratios [1, 2.5] for a balanced thick column and wide plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8), gridspec_kw={'width_ratios': [1, 3]})

    # --- LEFT: Thick Stratigraphic Column ---
    units_sorted = sorted(units.items(), key=lambda x: x[1], reverse=True)
    unit_names = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z = [u[1] for u in units_sorted]

    # From surrogate
    idx = 5
    mean_x = y_pred[actual_z][idx, :]
    std_x = y_std[actual_z][idx, :]
    p05 = mean_x - 1.645 * std_x
    p95 = mean_x + 1.645 * std_x

    # # From model 
    # mean_x_val = np.mean(valid_y[actual_z], axis=0)
    # std_x_val = np.std(valid_y[actual_z], axis=0)
    # p05_val = mean_x_val - 1.645 * std_x_val
    # p95_val = mean_x_val + 1.645 * std_x_val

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
    ax1.tick_params(axis='y', labelsize=18)
    ax1.set_ylabel("Depth [m]", fontsize=20)
    ax1.set_title("Stratigraphy", fontsize=20)

    # --- RIGHT: Time Series Plot ---
    # Statistics: mean_vals, p05, p95 from earlier
    t_yrs = t_values_array
    ax2.plot(t_yrs, mean_x, color='black', lw=2, label='Mean Concentration-surrogate')
    ax2.fill_between(t_yrs, p05, p95, color='black', alpha=0.15, label='5-95% Uncertainty')

    # ax2.plot(t_yrs, mean_x_val, color='blue', lw=2, label='Mean Concentration (Validation)')
    # ax2.fill_between(t_yrs, p05_val, p95_val, color='blue', alpha=0.15, label='5-95% Uncertainty (Validation)')

    ax2.set_xlabel("Time [years]", fontsize=20)
    ax2.set_ylabel("Concentration", fontsize=20)
    ax2.set_title(f"Concentration at Depth {actual_z:.1f} m", fontsize=22)
    ax2.legend(loc='upper right', fontsize=20)
    # ax2.set_xscale('log')
    ax2.set_xticks(np.arange(0, t_yrs.max()+1e5, 1e5))
    ax2.tick_params(axis='both', labelsize=18)
    ax2.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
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

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.25) # Bring plots closer together
    plt.show()
# %%
