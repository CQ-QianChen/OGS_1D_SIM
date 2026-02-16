"""
For the case where the layers are constant across all samples (mesh is constant across all model runs)

Constants: 
- Source location 
- Geometry and mesh (layers)
"""

# %% Module imports
import numpy as np
import yaml
import re
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from pathlib import Path


from src.ogs_solver import generate_ogsprj, read_vtu_concentration
from src.create_mesh import generate_1d_meshes

from src.param_fun import sample_scipy_trunc_normal
from src_surr.prepare_data import change_output_format, get_output_at_t, get_output_at_z


# %load_ext autoreload
# %autoreload 2

# %% User inputs ----------------------------------------------------------------------
sample_size = 200
seed = 21
sampling_method = "random" # options: "random", "lhs", "grid"

results_folder = Path('Setup1')

# Information for input files
input_file = results_folder / f'samples_{sample_size}_seed{seed}_{sampling_method}.npy'
# Information for output files
output_file = results_folder / f'output_{sample_size}_seed{seed}_{sampling_method}.npz'

# Run model if output file doesn't exist, otherwise load the output file
# input_file = None
# output_file = None

#  Suggested additional inputs: 
# layers path: has the name of layers and their (bottom) depths
layers_path = Path('Setup1/setup1_geometry.yaml')

# ---------------------------- USER INPUTS --------------------------------------------
# %% Setup: constants here .............................
# nuclides to consider (as a list)
nuclides_to_test = ['I-129']

# Boundary and initial conditions
initial_condition_at_source = 5.0
initial_condition_at_surrounding_layers = 0.0
boundary_condition =  0.0

# Processes to consider: 
decay=True
diffusion=True
advection=True
sorption=True

# %% Geometry and units, source location .........................
geometry = yaml.safe_load(open(layers_path, 'r'))

units = geometry['units']
source = geometry['source']
sequence_map = geometry['sequence_map']

# Where to save the mesh files
output_msh_path = "data/mesh_data/"

# %% Timesteps ........................................
# -----------------------------
# This setting will give output at time steps:
# 10,20,...,100 yrs, 
# 200, 300, ...,1000 yrs, 
# 2000, 3000, ..., 10000 yrs, 
# 20000, 30000, ..., 100000 yrs, 
# 200000, 300000, ..., 1000000 yrs
# -----------------------------
yr_to_s = 3.15576e+7
time_stepping= {
"type": "FixedTimeStepping",
"t_initial": 0.0,
"t_end": 1.0e+6*yr_to_s, 
"time_step": [1.0*yr_to_s, 10.0*yr_to_s, 100.0*yr_to_s, 1000.0*yr_to_s, 10000.0*yr_to_s],
"repeat": [100, 90, 90, 90, 90]}
output_time = {
            "repeat": ['10', '9', '9', '9', '9'],
            "each_steps": ['10', '10', '10', '10', '10']}


# ---------------------------- MODEL SETUP --------------------------------------------
# %% Generate constant mesh
generate_1d_meshes(units=units, source=source, output_msh_path=output_msh_path)
# add meshes
meshes = {"file_path": "data/mesh_data",
          "dimension": 3,
          "domain": "domain", 
          "top": "point_top", 
          "bottom": "point_bottom", 
          "reactive_domain": "reactive_domain"}

# %% Configure layer properties for the model

# Layer names
rock_layers = [re.sub(r"_bottom$", "", k) for k in units.keys() if k.endswith("_bottom")]

len_rock_layers = len(rock_layers)
# create medium properties dictionary
medium_props = {}
for i, layer in enumerate(rock_layers):
    medium_props[f"{len_rock_layers-1-i}"] = {
        "name": layer
    }
  
medium_sequence_map = {k: sequence_map[k] for k in rock_layers}

# %% Pressure setup (for advection)
pressure_setup = {"pressure_initial": 1.0e5, "pressure_top": 1.0e5, "pressure_bottom": 1.0e6}

# %% Nuclide properties 
# load nuclide data
nuclide_yaml_file_path = "data/nuclide_data/nuclide_data.yaml"
with open(nuclide_yaml_file_path, "r", encoding="utf-8") as f:
        nuclide_data = yaml.safe_load(f)

# load nuclide data for each layer and nuclide
nuclide_props = {}
nuclide_setup = {}

if source["type"] == "point":
    initial_condition = f"if ((z >= {source['loc']*0.99}) and (z <= {source['loc']*1.01})) {initial_condition_at_source}; else {initial_condition_at_surrounding_layers};"
else:
    initial_condition = f"if ((z >= {source['end_loc']}) and (z <= {source['start_loc']})) {initial_condition_at_source}; else {initial_condition_at_surrounding_layers};"

for nuclide_to_test in nuclides_to_test:
    nuclide_props[nuclide_to_test] = {}
    for formation, nuc_formation in medium_sequence_map.items():
        nuclide_props[nuclide_to_test][formation] = nuclide_data[nuclide_to_test][nuc_formation]
        
    nuclide_setup[nuclide_to_test] = {"initial_condition": initial_condition, "boundary_condition": boundary_condition}

# print(nuclide_props)

# %% Simulation setup: don't change 
sim_setup = {
    "timeloop": {
        "processes": {
            "nonlinear_solver_name": "basic_picard",
            "convergence_type": "PerComponentDeltaX",
            "norm_type": "NORM2",
            "relative_tol": ("1e-16 " * (len(nuclide_props)+1))[0:-1],
            "time_discretization": "BackwardEuler",
            "time_stepping": 
                            time_stepping
                    },
        "output": output_time
            },
    "non_linear_solver": {
        "name": "basic_picard",
        "type": "Picard",
        "max_iter": "10",
        "linear_solver": "general_linear_solver",
        },
    "linear_solver": {
        "name": ['general_linear_solver', 'general_linear_solver', 'general_linear_solver'],
        "kind": ['lis', 'eigen', 'petsc'],
        "prefix": [None, None, 'hc'],
        "solver_type": ['cg', 'SparseLU', 'bcgs'],
        "precon_type": ['jacobi', 'ILUT', 'bjacobi'],
        "max_iteration_step": ['20000', '10000', '20000'],
        "error_tolerance": ['1e-16', '1e-14', '1e-8']
    }}        

# %%  PARAMETER SETUP -------------------------------------------------------------
uncertain_params = ['intrinsic_permeability', 'porosity', 'density']
if input_file is None or not input_file.exists(): 
    material_props_samples = {}
    for layer in rock_layers:
        rock_layer_props_file = f"data/rock_data/{layer}.yaml"
        with open(rock_layer_props_file, "r", encoding="utf-8") as f:
                rock_layer_props = yaml.safe_load(f)
        
        material_props_samples[layer] = {}
        for key in uncertain_params:
            info_ = rock_layer_props[key][0]["probability_distribution"]["sampled_data"]
            samples = sample_scipy_trunc_normal(info_, n_samples=sample_size, seed=None)
            material_props_samples[layer][key] = samples
else: 
    print(f"Loading material properties samples from {input_file}...")
    material_props_samples = np.load(input_file, allow_pickle=True).item()
    sample_size = len(next(iter(material_props_samples.values()))['intrinsic_permeability'])

# print(material_props_samples)
print(f"Number of samples: {sample_size}")

# %% RUN MODEL 
def run_ogs_for_samples():
    nuclides_results = {}
    for i in range(sample_size):
        print(f"Running sample {i+1}/{sample_size}")
        material_props = {}
        for layer in rock_layers:
            # change material properties for each layer
            material_props[layer] = {"intrinsic_permeability": material_props_samples[layer]["intrinsic_permeability"][i], 
                                    "porosity": material_props_samples[layer]["porosity"][i],  
                                    "density": material_props_samples[layer]["density"][i]}

        # run OGS model
        output_dir = "nuclide_sim_output"
        project_name = "nuclide_sim"
        nuclide_layer_model = generate_ogsprj(
            output_dir=output_dir, 
            project_name=project_name,
            decay=decay,
            diffusion=diffusion,
            advection=advection,
            sorption=sorption,
            meshes=meshes,
            nuclide_props=nuclide_props,
            nuclide_setup=nuclide_setup,
            material_props=material_props,
            medium_props=medium_props,
            sim_setup=sim_setup,
            pressure_setup=pressure_setup
        )
        nuclide_layer_model.run_model(logfile='simulation.log')
        # store results
        c_nuclides = read_vtu_concentration(
        vtu_file_path=output_dir,
        pvd_name=f"{project_name}.pvd",
        field_names=nuclides_to_test)

        nuclides_results[f"sample_combination_{i}"]= {"material_props": material_props[layer], "concentration_profiles": c_nuclides}

    return nuclides_results

if output_file is None or not output_file.exists():
    nuclides_results = run_ogs_for_samples() 
else: 
    nuclides_results = None

# %% Modify data
if nuclides_results is not None:
    if seed is None:
        seed = 21
    save_name = results_folder / f'output_{sample_size}_seed{seed}_{sampling_method}.npz'
    final_output, z_values_array, t_values_array = change_output_format(nuclides_results, save_name=save_name)
else: 
    # load the saved results
    results_loaded = np.load(output_file, allow_pickle=True)
    t_values_array = results_loaded['t_values']
    z_values_array = results_loaded['z_values']
    final_output = results_loaded['results'].item()

# %% Extract data in surrogate model format: for a specific z
x_of_interest = [-40.0, -100.0, -165.0, -225.0, -285.0 ]
output_at_x = get_output_at_z(final_output, z_values_array, x_of_interest,
                              nuclide="I-129")


# %% Extract data in surrogate model format: for all z 
# # Save individual nuclide results for the surrogate model we want 

target_t_list = [1e5, 2e5, 5e5, 1e6]
output_at_t = get_output_at_t(data_dict=final_output, t_array=t_values_array, 
                                   target_t_list=target_t_list, 
                                   nuclide="I-129")


# %% Plot results for given timesteps at every location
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

nuclide = 'I-129'
# plot the cocnentration for all timestep of interest, for each sample
t_plot = [1e6]
for t_target in t_plot:
    fig, ax = plt.subplots(figsize=(8, 6))
    mean_concentration = np.mean(final_output[nuclide][t_target], axis=0)
    std_concentration = np.std(final_output[nuclide][t_target], axis=0)

    ax.plot(z_values_array, mean_concentration, label='Mean Concentration')
    ax.fill_between(z_values_array, mean_concentration - 1.96*std_concentration, 
                    mean_concentration + 1.96*std_concentration, 
                    color='gray', alpha=0.8, label='95% Confidence Interval')
    
    # Plot layers 
    for i in range(len(units)-1): 
        ax.fill_betweenx([0, np.max(final_output[nuclide][t_target])*1.1], units[list(units.keys())[i+1]], units[list(units.keys())[i]], 
                         alpha=0.5, 
                         color=layers_colors[rock_layers[i]])
        # add text for layer names, vertically centered in the layer
        layer_midpoint = (units[list(units.keys())[i+1]] + units[list(units.keys())[i]]) / 2
        ax.text(layer_midpoint, np.max(final_output[nuclide][t_target])/2, rock_layers[i], va='center', rotation=90, alpha=0.3, fontsize=8)

    ax.set_xlabel('Z (m)')
    ax.set_ylabel('Concentration')
    ax.set_title(f'Concentration vs Z at time {t_target} years')
    ax.legend(loc='lower left', ncol=2, bbox_to_anchor=(0.02, -0.2))
    ax.grid()
    plt.show()

# %% Plot results for given locations at every timestep
z_plot = [-165.0, -225.0, -100.0]

for actual_z in z_plot:
    # --- Setup and Grid ---
    # Using width_ratios [1, 2.5] for a balanced thick column and wide plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [1, 3]})

    # --- LEFT: Thick Stratigraphic Column ---
    units_sorted = sorted(units.items(), key=lambda x: x[1], reverse=True)
    unit_names = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z = [u[1] for u in units_sorted]

    mean_x = np.mean(output_at_x[actual_z], axis=0)
    std_x = np.std(output_at_x[actual_z], axis=0)
    p05 = mean_x - 1.645 * std_x
    p95 = mean_x + 1.645 * std_x

    for i in range(len(unit_z)-1):
        name = unit_names[i+1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z[i], unit_z[i+1]
        
        # Draw thick bar
        ax1.fill_betweenx(y=[z_top, z_bot], x1=-1, x2=1, color=color, alpha=0.6, edgecolor='black')
        
        # Add names inside the bars (only if height is enough to see)
        if abs(z_top - z_bot) > 15:
            ax1.text(0, (z_top + z_bot)/2, name, ha='center', va='center', fontsize=9, alpha=0.8)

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
    ax2.plot(t_yrs, mean_x, color='black', lw=2, label='Mean Concentration')
    ax2.fill_between(t_yrs, p05, p95, color='black', alpha=0.15, label='5-95% Uncertainty')

    ax2.set_xlabel("Time [years]")
    ax2.set_ylabel("Concentration")
    ax2.set_title(f"Concentration at Depth {actual_z:.1f} m")
    ax2.legend(loc='upper right')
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

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.15) # Bring plots closer together
    plt.show()

# %%
