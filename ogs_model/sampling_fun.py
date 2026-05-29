"""
Parameter sampling functions for uncertainty quantification and surrogate modeling.
This module provides sampling functions (SciPy-based and SciPy QMC-based)
to draw realizations from probability distributions defined in project data files.

ToDo: add more distribution options?
"""

# Import modules 
import scipy
import scipy.stats
from scipy.stats import uniform, truncnorm, lognorm
import yaml
import re
import numpy as np
from pathlib import Path

# =====================================================================
# Cleaned / Refactored Sampling Functions (Qian's Code with changes)
# =====================================================================

def geometry_sampling(sample_size, random_state=None, **kwargs):
    """
    Function to sample the boundary layer of each rock unit.

    Args:
        sample_size (int): number of samples to generate for each boundary layer.
        random_state (np.random.RandomState/Generator/int, optional): random state for reproducibility and independence.
        **kwargs: additional keyword arguments for geometry uncertainties. 
            units (dict): dictionary containing names and uncertain ranges for boundary layers.

    Returns:
        dict: dictionary containing names and sampled uncertainties for boundary layers.
        
    Changes from original:
    - Replaced the hardcoded 'random_state=21' inside the uniform distribution sampling with a configurable 'random_state' parameter.
    - If a shared RandomState object is passed, it advances the generator state sequentially, preventing rank correlation.
    """
    geometry_uncertainties = {}
    
    # Check if 'units' geometry configurations are provided
    if kwargs.get('units') is not None:
        for layer, bounds in kwargs.get('units').items():
            # Use scipy.stats.uniform to draw samples. loc is lower bound, scale is width of the interval.
            geometry_uncertainties[layer] = scipy.stats.uniform(
                loc=bounds[0], 
                scale=bounds[1] - bounds[0]
            ).rvs(size=sample_size, random_state=random_state)
        return geometry_uncertainties
    else:
        raise ValueError("No geometry uncertainties specified.")

def medium_properties_sampling(sample_size, random_state=None, **kwargs):
    """
    Function to generate sample data for medium properties.

    Args:
        sample_size (int): number of samples to generate for each property.
        random_state (np.random.RandomState/Generator/int, optional): random state for reproducibility and independence.
        **kwargs: additional keyword arguments for medium properties uncertainties. 
            medium_properties (dict): dictionary containing rock units and their corresponding uncertain properties.

    Returns:
        dict: a dictionary containing sampled medium properties.
        
    Changes from original:
    - Avoids code execution via `eval()`. Instead, it uses `sample_scipy` which parses the distribution strings.
    - Integrates a configurable `random_state` to draw independent samples for each property, eliminating rank correlation.
    - Resolved YAML paths dynamically relative to this script directory to ensure portability.
    """
    medium_props_samples = {}
    if kwargs.get("medium_properties") is not None:
        for rock_unit, uncertain_rock_properties in kwargs["medium_properties"].items():
            # Dynamically resolve file path relative to this script to prevent cwd-dependence
            rock_unit_props_file = Path(__file__).resolve().parent.parent / "data" / "rock_data" / f"{rock_unit}.yaml"
            with open(rock_unit_props_file, "r", encoding="utf-8") as f:
                rock_unit_props = yaml.safe_load(f)

            medium_props_samples[rock_unit] = {}
            for rp in uncertain_rock_properties:
                try:
                    # Retrieve the probability distribution string from the YAML file
                    sampled_data_rvs = rock_unit_props[rp][0]["probability_distribution"]["sampled_data"]
                    
                    # Parse and sample distribution using our robust sample_scipy helper instead of eval()
                    sampled_data = sample_scipy(sampled_data_rvs, n_samples=sample_size, seed=random_state)
                    medium_props_samples[rock_unit].update({rp: sampled_data}) 
                except KeyError:
                    raise KeyError(f"Property {rp} not found for rock unit {rock_unit}. The available properties are: {list(rock_unit_props.keys())}")
        return medium_props_samples
    else:
        raise ValueError("No uncertainties of medium properties specified.")

def nuclide_properties_sampling(sample_size, random_state=None, **kwargs):
    """
    Function to generate sample data for nuclide properties.

    Args:
        sample_size (int): number of samples to generate for each property.
        random_state (np.random.RandomState/Generator/int, optional): random state for reproducibility and independence.
        **kwargs: additional keyword arguments for nuclide properties uncertainties. 
            nuclide_properties (dict): dictionary containing rock units, nuclides, and their corresponding uncertain properties.

    Returns:
        dict: a dictionary containing sampled nuclide properties.
        
    Changes from original:
    - Avoids `eval()` on YAML strings; parses and instantiates SciPy distributions using `sample_scipy`.
    - Accepts a configurable `random_state` for independent and reproducible sampling.
    - Dynamically resolves YAML paths relative to this script's location.
    """
    nuclides_props_samples = {}

    # Map rock unit names to corresponding nuclide data file names
    sequence_map = {
        'Quaternary': 'Quaternary',
        'Tertiary': 'Tertiary',
        'Jurassic_Upper': 'Jurassic_Upper',
        'Jurassic_Middle_sequence1': 'Jurassic_Middle',
        'Jurassic_Middle_sequence2': 'Jurassic_Middle_Zillhausen',
        'Opalinus_Clay': 'Jurassic_Middle_Teufelsloch',
        'Jurassic_Lower_sequence1': 'Jurassic_Lower_Posidonienschiefer',
        'Jurassic_Lower_sequence2': 'Jurassic_Lower',
        'Keuper_sequence3': 'Keuper',
        'Muschelkalk_Lower': 'Muschelkalk'
    }

    if kwargs.get("nuclide_properties") is not None:
        for rock_unit, uncertain_nuclide_properties in kwargs["nuclide_properties"].items():
            nuclides_props_samples[rock_unit] = {}
            for nuclide, nuclide_properties in uncertain_nuclide_properties.items():
                nuclides_props_samples[rock_unit][nuclide] = {}
                
                # Resolve paths relative to the project directory
                nuclide_file = Path(__file__).resolve().parent.parent / "data" / "nuclide_data" / f"{sequence_map[rock_unit]}.yaml"
                with open(nuclide_file, "r", encoding="utf-8") as f:
                    nuclide_data = yaml.safe_load(f)

                # Get samples for each property from the PDF string
                for np_prop in nuclide_properties:
                    try:
                        # Locate the specific nuclide item in the list for the given property
                        np_rvs = next(npd["probability_distribution"]["sampled_data"] for npd in nuclide_data[np_prop] if npd["nuclide"] == nuclide)
                        
                        # Sample distribution programmatically without eval()
                        np_data = sample_scipy(np_rvs, n_samples=sample_size, seed=random_state)
                        nuclides_props_samples[rock_unit][nuclide].update({np_prop: np_data})
                    except KeyError:
                        raise KeyError(f"Property {np_prop} for nuclide {nuclide} not found for rock unit {rock_unit}. The available properties are: {list(nuclide_data.keys())}")
                        
        return nuclides_props_samples
    else:
        raise ValueError("No uncertainties of nuclide properties specified.")

def combine_sampled_material_parameters(**kwargs):
    """
    Function to combine all sampled material parameters into a single dictionary.

    Args:
        **kwargs: additional keyword arguments containing sampled medium properties and/or nuclide properties.

    Returns:
        dict: a combined dictionary containing all sampled parameters grouped by rock unit.
        
    Note:
    - Retained the core logic to combine medium and nuclide properties.
    - Removed the duplicate definition of this function that was present in the original file.

    Changes: 

    """
    phase_properties = {
        rock_unit: {
            f"{phase_type}_{phase_prop}": values
            for phase_type, phase_props in phase_props_dict.items()
            for phase_prop, values in phase_props.items()
        }
        for rock_unit, phase_props_dict in kwargs.get("phase_properties", {}).items()
    }

    nuclide_properties = {
        rock_unit: {
            f"{nuclide}_{nuclide_prop}": values
            for nuclide, nuclide_props in nuclide_props_dict.items()
            for nuclide_prop, values in nuclide_props.items()
        }
        for rock_unit, nuclide_props_dict in kwargs.get("nuclide_properties", {}).items()
    }

    # Use dict.fromkeys to merge keys while preserving insertion order (geological/configuration order)
    all_rock_units = list(dict.fromkeys(
        list(kwargs.get("medium_properties", {}).keys()) +
        list(nuclide_properties.keys()) +
        list(phase_properties.keys())
    ))

    sampled_material_parameters_combined = {
        rock_unit: {
            # Unpack medium properties first, then nuclide, then phase to match configuration ordering
            **kwargs.get("medium_properties", {}).get(rock_unit, {}),
            **nuclide_properties.get(rock_unit, {}),
            **phase_properties.get(rock_unit, {})
        }
        for rock_unit in all_rock_units
    }

    return sampled_material_parameters_combined

# =====================================================================
# Unified Sample Parameters Coordinator (SciPy & SciPy QMC)
# =====================================================================

def sample_parameters(sample_size, uncertain_parameters, sampling_method='random', seed=21, sampling_funcs=None):
    """
    Unified function to sample parameters either randomly using SciPy or 
    quasi-randomly using SciPy QMC (Sobol or Latin Hypercube) for UQ/surrogate training.

    Args:
        sample_size (int): number of samples to generate.
        uncertain_parameters (dict): dictionary of original defined uncertain parameters.
        sampling_method (str): 'random' for SciPy-based sampling, or 'sobol' / 'latin_hypercube' 
                              for SciPy QMC experimental design.
        seed (int): random seed for reproducibility.
        sampling_funcs (dict, optional): unused in this version, kept for signature backward compatibility.

    Returns:
        dict: a dictionary containing all generated samples structured appropriately.
        
    Changes from original:
    - Unified the entire sampling pipeline (both random SciPy and BayesValidRox/Chaospy) in a single coordinator.
    - Handles 'units' (geometry) parameters for both random and BayesValidRox modes.
    - Utilizes a shared RandomState object in 'random' mode to ensure independent parameter values, preventing rank correlation.
    - Safely appends paths to dynamically load the bayesvalidrox package.
    """
    # Create the shared RandomState object for sequential draws (avoids rank correlation)
    rng = np.random.RandomState(seed) if seed is not None else None
    
    sequence_map = {
        'Quaternary': 'Quaternary',
        'Tertiary': 'Tertiary',
        'Jurassic_Upper': 'Jurassic_Upper',
        'Jurassic_Middle_sequence1': 'Jurassic_Middle',
        'Jurassic_Middle_sequence2': 'Jurassic_Middle_Zillhausen',
        'Opalinus_Clay': 'Jurassic_Middle_Teufelsloch',
        'Jurassic_Lower_sequence1': 'Jurassic_Lower_Posidonienschiefer',
        'Jurassic_Lower_sequence2': 'Jurassic_Lower',
        'Keuper_sequence3': 'Keuper',
        'Muschelkalk_Lower': 'Muschelkalk'
    }

    if sampling_method == 'random':
        # -----------------------------------------------------------------
        # Scenario 1: Random Sampling via SciPy
        # -----------------------------------------------------------------
        sampled_uncertain_parameters = {}
        
        # A. Sample geometry (units) if present
        if "units" in uncertain_parameters:
            sampled_uncertain_parameters["units"] = geometry_sampling(sample_size, random_state=rng, **uncertain_parameters)
            
        # B. Sample medium properties if present
        if "medium_properties" in uncertain_parameters:
            sampled_uncertain_parameters["medium_properties"] = medium_properties_sampling(sample_size, random_state=rng, **uncertain_parameters)
            
        # C. Sample nuclide properties if present
        if "nuclide_properties" in uncertain_parameters:
            sampled_uncertain_parameters["nuclide_properties"] = nuclide_properties_sampling(sample_size, random_state=rng, **uncertain_parameters)
            
        # Format the final dictionary structure
        sampled_parameters = {}
        for key, value in sampled_uncertain_parameters.items():
            sampled_parameters[key] = value

        contains_material_properties = any(sampled_uncertain_parameters.get(prop) for prop in ["medium_properties", "nuclide_properties", "phase_properties"])
        if contains_material_properties:
            sampled_parameters["material_properties"] = combine_sampled_material_parameters(**sampled_uncertain_parameters)

        return sampled_parameters

    elif sampling_method in ['sobol', 'latin_hypercube']:
        # -----------------------------------------------------------------
        # Scenario 2: Quasi-Monte Carlo Sampling via SciPy QMC
        # -----------------------------------------------------------------
        import scipy.stats.qmc as qmc
        
        # 1. Flatten all parameters in a fixed order to define the dimensions of the hypercube
        param_list = []
        
        # A. Add 'units' (geometry) parameters
        if "units" in uncertain_parameters:
            for layer, bounds in uncertain_parameters["units"].items():
                param_list.append({
                    'category': 'units',
                    'layer': layer,
                    'key': None,
                    'dist': scipy.stats.uniform(loc=bounds[0], scale=bounds[1] - bounds[0])
                })
                
        # B. Add 'medium_properties' parameters
        if "medium_properties" in uncertain_parameters:
            for layer, props in uncertain_parameters["medium_properties"].items():
                rock_unit_props_file = Path(__file__).resolve().parent.parent / "data" / "rock_data" / f"{layer}.yaml"
                with open(rock_unit_props_file, "r", encoding="utf-8") as f:
                    rock_layer_props = yaml.safe_load(f)
                for key in props:
                    spec = rock_layer_props[key][0]["probability_distribution"]["sampled_data"]
                    if "truncnorm" in spec:
                        a, b, loc, scale, _, _ = parse_truncnorm(spec)
                        dist = scipy.stats.truncnorm(a, b, loc=loc, scale=scale)
                    elif "lognorm" in spec:
                        s, scale, loc, _, _ = parse_lognorm(spec)
                        dist = scipy.stats.lognorm(s, loc=loc, scale=scale)
                    else:
                        raise ValueError(f"Unsupported distribution: {spec}")
                    param_list.append({
                        'category': 'medium_properties',
                        'layer': layer,
                        'key': key,
                        'dist': dist
                    })
                    
        # C. Add 'nuclide_properties' parameters
        if "nuclide_properties" in uncertain_parameters:
            for layer, nuclide_dict in uncertain_parameters["nuclide_properties"].items():
                nuclide_file = Path(__file__).resolve().parent.parent / "data" / "nuclide_data" / f"{sequence_map[layer]}.yaml"
                with open(nuclide_file, "r", encoding="utf-8") as f:
                    nuclide_data = yaml.safe_load(f)
                for nuclide, props in nuclide_dict.items():
                    for key in props:
                        np_rvs = next(npd["probability_distribution"]["sampled_data"] for npd in nuclide_data[key] if npd["nuclide"] == nuclide)
                        if "truncnorm" in np_rvs:
                            a, b, loc, scale, _, _ = parse_truncnorm(np_rvs)
                            dist = scipy.stats.truncnorm(a, b, loc=loc, scale=scale)
                        elif "lognorm" in np_rvs:
                            s, scale, loc, _, _ = parse_lognorm(np_rvs)
                            dist = scipy.stats.lognorm(s, loc=loc, scale=scale)
                        else:
                            raise ValueError(f"Unsupported distribution: {np_rvs}")
                        param_list.append({
                            'category': 'nuclide_properties',
                            'layer': layer,
                            'key': (nuclide, key),
                            'dist': dist
                        })
                        
        ndim = len(param_list)
        if ndim == 0:
            raise ValueError("No uncertain parameters defined to sample.")
            
        # 2. Draw uniform QMC samples in [0, 1)^ndim
        if sampling_method == 'sobol':
            sampler = qmc.Sobol(d=ndim, scramble=True, seed=seed)
        else: # latin_hypercube
            sampler = qmc.LatinHypercube(d=ndim, scramble=True, seed=seed)
            
        qmc_raw = sampler.random(n=sample_size) # shape (sample_size, ndim)
        
        # 3. Apply inverse CDF (PPF) of each target distribution to transform the samples
        samples_transformed = np.zeros_like(qmc_raw)
        for j, param in enumerate(param_list):
            samples_transformed[:, j] = param['dist'].ppf(qmc_raw[:, j])
            
        # 4. Unpack the flat samples array back into the expected hierarchical dict structure
        sampled_parameters = {}
        if "units" in uncertain_parameters:
            sampled_parameters["units"] = {}
            
        temp_medium = {}
        temp_nuclide = {}
        
        for j, param in enumerate(param_list):
            col_samples = samples_transformed[:, j]
            category = param['category']
            layer = param['layer']
            key = param['key']
            
            if category == 'units':
                sampled_parameters["units"][layer] = col_samples
            elif category == 'medium_properties':
                if layer not in temp_medium:
                    temp_medium[layer] = {}
                temp_medium[layer][key] = col_samples
            elif category == 'nuclide_properties':
                nucl, prop_name = key
                if layer not in temp_nuclide:
                    temp_nuclide[layer] = {}
                if nucl not in temp_nuclide[layer]:
                    temp_nuclide[layer][nucl] = {}
                temp_nuclide[layer][nucl][prop_name] = col_samples
                
        # Structure the material properties using combine_sampled_material_parameters
        material_kwargs = {}
        if temp_medium:
            material_kwargs["medium_properties"] = temp_medium
            sampled_parameters["medium_properties"] = temp_medium
        if temp_nuclide:
            material_kwargs["nuclide_properties"] = temp_nuclide
            sampled_parameters["nuclide_properties"] = temp_nuclide
            
        if material_kwargs:
            sampled_parameters["material_properties"] = combine_sampled_material_parameters(**material_kwargs)
            
        return sampled_parameters
        
    else:
        raise ValueError(f"Unsupported sampling method: {sampling_method}")

# =====================================================================
# Scipy Distribution Parsers: NEW
# =====================================================================

def parse_truncnorm(spec: str):
    """
    Parses a string specification of a truncated normal distribution.

    Args:
        spec (str): String specifying the truncated normal distribution.

    Returns:
        tuple: (a, b, loc, scale, orig_size, orig_seed)
    """
    pattern = (
        r"truncnorm\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*loc\s*=\s*([^,]+)\s*,\s*scale\s*=\s*([^)]+)\s*\)"
        r"\.rvs\(\s*size\s*=\s*(\d+)\s*,\s*random_state\s*=\s*(\d+)\s*\)"
    )
    match = re.search(pattern, spec)
    if not match:
        raise ValueError(f"String format does not match expected truncnorm pattern: {spec}")
    
    a, b, loc, scale = map(float, match.groups()[:4])
    orig_size, orig_seed = map(int, match.groups()[4:])

    return a, b, loc, scale, orig_size, orig_seed

def parse_lognorm(spec: str):
    """
    Parses a string specification of a lognormal distribution.

    Args:
        spec (str): String specifying the lognormal distribution.

    Returns:
        tuple: (s, scale, loc, size, seed)
    """
    pattern = (
        r"(?:scipy\.stats\.)?lognorm\s*\(\s*"
        r"s\s*=\s*([^,]+)\s*,\s*"
        r"scale\s*=\s*([^,]+)\s*,\s*"
        r"loc\s*=\s*([^)]+)\s*\)"
        r"\.rvs\(\s*size\s*=\s*(\d+)\s*,\s*"
        r"random_state\s*=\s*(\d+)\s*\)"
    )
    match = re.search(pattern, spec)
    if not match:
        raise ValueError(f"String format does not match expected lognorm pattern: {spec}")
    
    s, scale, loc = map(float, match.groups()[:3])
    size, seed = map(int, match.groups()[3:])
    
    return s, scale, loc, size, seed

def sample_scipy(spec: str, n_samples=None, seed=None): 
    """
    Instantiates a SciPy distribution from its spec string and draws samples.

    Args:
        spec (str): Distribution spec string.
        n_samples (int, optional): Number of samples to generate.
        seed (int/RandomState, optional): Random state for drawing samples.
    """
    if "truncnorm" in spec:
        a, b, loc, scale, orig_size, orig_seed = parse_truncnorm(spec)
        dist = truncnorm(a, b, loc=loc, scale=scale)
    elif "lognorm" in spec:
        s, scale, loc, orig_size, orig_seed = parse_lognorm(spec)
        dist = lognorm(s, loc=loc, scale=scale)
    else: 
        raise ValueError("Unsupported distribution type in spec. Only 'truncnorm' and 'lognorm' are supported.")

    size = n_samples if n_samples is not None else orig_size
    random_state = seed if seed is not None else orig_seed
    
    return dist.rvs(size=size, random_state=random_state)
