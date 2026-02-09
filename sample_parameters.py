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
import re
import scipy
import matplotlib.pyplot as pltf
from pathlib import Path

from src.param_fun import sample_scipy_trunc_normal

# %% Input: 
layers_path = Path('Setup1/setup1_geometry.yaml')
rock_layers_path = Path('data/rock_data')
save_path = Path('Setup1')
seed = 42

uncertain_params = ['intrinsic_permeability', 'porosity', 'density']
sample_size = 1000

if seed is None:
    seed = 21
# %% Read layer info
geometry = yaml.safe_load(open(layers_path, 'r'))
units = geometry['units']
rock_layers = [re.sub(r"_bottom$", "", k) for k in units.keys() if k.endswith("_bottom")]

# %% Sample material properties
material_props_samples = {}
for layer in rock_layers:
    rock_layer_props_file = rock_layers_path / f"{layer}.yaml"
    with open(rock_layer_props_file, "r", encoding="utf-8") as f:
            rock_layer_props = yaml.safe_load(f)
    
    material_props_samples[layer] = {}
    for key in uncertain_params:
        info_ = rock_layer_props[key][0]["probability_distribution"]["sampled_data"]
        samples = sample_scipy_trunc_normal(info_, n_samples=sample_size, seed=seed)
        material_props_samples[layer][key] = samples

# %% Save dictionary 
if seed is None: 
     seed = 21
save_file = save_path / f"samples_{sample_size}_seed{seed}_random.npy"
np.save(save_file, material_props_samples)

# %% Read samples back (test)
# loaded_samples = np.load(save_file, allow_pickle=True).item()
# print(loaded_samples)

# %%
