"""
Sampling for Setup1: 
- Qian's 1D layer 
- Considering the fillowing uncertain parameters: 
    - Porosity (x10)
    - density  (x10)
    - permeability (x10)

- Pore diffusion coefficient is not considered uncertain here
- Layers are considered fixed (for now)
"""
# %%
import numpy as np
import yaml
import sys
import re
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append(str(Path(__file__).parent / 'src_surr'))
from src_surr.bayesvalidrox import (
    Input,
    ExpDesigns,
)
from src.param_fun import sample_scipy_trunc_normal, dict_to_array, get_params_chaospy_truncnorm

plt.rcParams.update({
    "text.usetex": False,
    "mathtext.fontset": "cm" # 'cm' makes it look like LaTeX math anyway
})

# %% Input: 
layers_path = Path('Setup1/setup1_geometry.yaml')
rock_layers_path = Path('data/rock_data')
save_path = Path('Setup1')
seed = 21

uncertain_params = ['intrinsic_permeability', 'porosity', 'density']
sample_size = 1000
sampling_method = 'random'  # 'random' or 'sobol'

if seed is None:
    seed = 21

# %% Read layer info
geometry = yaml.safe_load(open(layers_path, 'r'))
units = geometry['units']
rock_layers = [re.sub(r"_bottom$", "", k) for k in units.keys() if k.endswith("_bottom")]

# %% Sample material properties. RANDOM sampling: using Scipy truncated normal
material_props_samples = {}
if sampling_method == 'random':
     # Use Scipy truncated normal
     print('Sampling using Scipy truncated normal...')
     for layer in rock_layers:
         rock_layer_props_file = rock_layers_path / f"{layer}.yaml"
         with open(rock_layer_props_file, "r", encoding="utf-8") as f:
                 rock_layer_props = yaml.safe_load(f)
         
         material_props_samples[layer] = {}
         for key in uncertain_params:
             info_ = rock_layer_props[key][0]["probability_distribution"]["sampled_data"]
             samples = sample_scipy_trunc_normal(info_, n_samples=sample_size, seed=seed)
             material_props_samples[layer][key] = samples
    #  samples_array, param_names = dict_to_array(material_props_samples)
else: 
    # Use BayesValidRox: This doesn't use seeds
    print('Sampling using BayesValidRox...')
    inputs = Input()
    # Layer-wise uncertain parameters
    for layer in rock_layers:
        rock_layer_props_file = rock_layers_path / f"{layer}.yaml"
        with open(rock_layer_props_file, "r", encoding="utf-8") as f:
                rock_layer_props = yaml.safe_load(f)
        
        material_props_samples[layer] = {}
        for key in uncertain_params:
            info_ = rock_layer_props[key][0]["probability_distribution"]["sampled_data"]
            a, b, loc, scale = get_params_chaospy_truncnorm(info_)
            inputs.add_marginals(
                name=f"{layer}_{key}",
                dist_type="truncnorm",
                parameters=[a, b, loc, scale])

    ExpDesign = ExpDesigns(input_object=inputs, 
                            sampling_method='user', 
                            n_init_samples=sample_size, 
                            )
    ExpDesign.init_param_space()

    # Samples as array
    samples_bvr_array = ExpDesign.generate_samples(n_samples=sample_size, 
                                                   sampling_method=sampling_method)

    # Convert samples to array 
    i = 0
    for layer in rock_layers:
        material_props_samples[layer] = {}
        for key in uncertain_params:
            material_props_samples[layer][key] = samples_bvr_array[:, i]
            i += 1
# %% Save dictionary 
if seed is None: 
    seed = 21
if sampling_method != 'random': 
    seed = 0
save_file = save_path / f"samples_{sample_size}_seed{seed}_{sampling_method}.npy"
np.save(save_file, material_props_samples)

# %% Read samples back (test)
# loaded_samples = np.load(save_file, allow_pickle=True).item()
# print(loaded_samples)

# %%
