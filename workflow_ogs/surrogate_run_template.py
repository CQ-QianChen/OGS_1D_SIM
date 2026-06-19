"""
surrogate_run_template.py -
This script calls the training function of the BVR package with custom inputs 
for the surrogate training.
"""
# %% 1. Setup Environment Paths and Imports
import sys
from pathlib import Path

# Resolve script and project directories
if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    script_dir = Path.cwd()

script_dir_str = str(script_dir)
project_root_str = str(script_dir.parent)
for path in [script_dir_str, project_root_str]:
    if path not in sys.path:
        sys.path.append(path)

from bayesvalidrox import PCE, GPEGPy, ExpDesigns
from src_surrogates import train_surrogate

# %% 2. Configure Setup Paths
setup = 2
parameters_path = script_dir / "inputs" / f"setup_{setup}_parameters.yaml"
config_path = script_dir / "inputs" / "config_python_bc.yaml"
results_folder = script_dir / f"Setup{setup}"          # 2-node surrogate (original)
# results_folder = script_dir / "Setup1_allnodes"  # dense-node surrogate — uncomment to train

# ADDED: training/validation dataset settings — must match what was used in run_sampling.py
train_size, train_method, train_seed = 1000, 'sobol', 21
val_size,   val_method,   val_seed   = 500, 'random', 21

# Auto-builds .npz filename; override manually if your file uses a different extension (e.g. .npy)
# training_path and validation_path always point to Setup1/model_results — the npz data is shared,
# only the surrogate output goes into results_folder / 'surrogate_results'
training_path   = script_dir / f"Setup{setup}" / 'model_results' / f'samples_{train_size}_seed{train_seed}_{train_method}.npz'
validation_path = script_dir / f"Setup{setup}" / 'model_results' / f'samples_{val_size}_seed{val_seed}_{val_method}.npz'


# %% 3. Define Metamodel Options
meta_model_opts = lambda inputs: PCE(
    input_obj=inputs,  # Runner function will automatically generate and bind the input space
    meta_model_type="aPCE",
    pce_reg_method="FastARDExtended",   # 'OLS' or 'FastARDExtended'
    pce_q_norm=0.5,
    pce_deg=[4]
)

# %% 4. Define Experimental Design Options
# Using a lambda to delay initialization until the input space is constructed by the runner.
# This gives the user full control to set up standard training or active learning (sequential design).
exp_design_opts = lambda inputs: ExpDesigns(
    input_object=inputs,
    sampling_method='user' if training_path is not None else 'sobol',
    n_init_samples=train_size,
    
    # # For sequential design (active learning), uncomment and configure options below:
    # n_max_samples=501,
    # tradeoff_scheme='exploit_only',
    # explore_method='random',
    # n_candidates=1000,
    # n_cand_groups=2,
    # exploit_method="VarOptDesign",
    # util_func="ALM"
)

# %% 5. Train the Metamodel
# We omit rock_data_dir and nuclide_data_dir to use package default relative paths:
# (rock_data_dir="../data/rock_data", nuclide_data_dir="../data/nuclide_data")
engine = train_surrogate(
    meta_model_opts=meta_model_opts,
    exp_design_opts=exp_design_opts,
    parameters_path=parameters_path,
    config_path=config_path,
    results_folder=results_folder,
    training_path=training_path,
    validation_path=validation_path,
    output_qoi="I-129", # "I-129" or 'I-129Flux'
    z_interest=[-100.0, -225.0],          # 2 nodes — original Setup1
    # z_interest=[                        # dense nodes — use with Setup1_allnodes
    #     -25.0,  -50.0,  -75.0, -100.0, -125.0,
    #    -151.0, -175.0, -200.0, -225.0, -250.0,
    #    -285.0, -305.0, -350.0, -400.0, -450.0,
    #    -500.0, -550.0, -585.0,
    # ],
    t_interest=None, # [1000000.0], 
    parallel=True,
    verbose=True, 
    transform=None    # "div_by_max", "standardize", "minmax"
)

print("Surrogate training template run completed successfully!")

# TODO: Evaluate engine in validaton data, if available (in here or in another script)
# TODO: evaluate engine in generated samples
# TODO: Plots with validation results/generated samples. 
# %%
