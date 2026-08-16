"""File formats input/output data for training surrogate models with BayesValidRox"""

# Imports 
import numpy as np
from pathlib import Path
import re
import yaml


# Input data 
def dict_to_array(param_dict, layer_list=None):
    """
    Converts a dictionary of parameter samples into a 2D NumPy array and a list of parameter names.
    Supports both the new structured format (with 'units' and/or 'material_properties' keys)
    and the legacy format (where rock units are at the top level).

    Args:
        param_dict (dict): The parameter samples dictionary.
        layer_list (list, optional): List of rock layers/units to filter by.

    Returns:
        tuple: (samples_array, param_names)
            - samples_array (np.ndarray): 2D array of shape (sample_size, n_params)
            - param_names (list): List of parameter names in the order they were extracted.
    """
    samples_array = None
    param_names = []

    # Check if this is the new structured format containing 'units' or 'material_properties'
    has_new_keys = "units" in param_dict or "material_properties" in param_dict

    if has_new_keys:
        # 1. Extract 'units' (geometry) if present
        if "units" in param_dict:
            for layer in param_dict["units"].keys():
                # Filter by layer_list if provided
                if layer_list is not None and not any(r in layer for r in layer_list):
                    continue
                param_names.append(f"units_{layer}")
                param_samples = np.array(param_dict["units"][layer]).reshape(-1, 1)
                if samples_array is None:
                    samples_array = param_samples
                else:
                    samples_array = np.hstack((samples_array, param_samples))

        # 2. Extract 'material_properties' if present
        if "material_properties" in param_dict:
            for rock_unit in param_dict["material_properties"].keys():
                # Filter by layer_list if provided
                if layer_list is not None and rock_unit not in layer_list:
                    continue
                for param in param_dict["material_properties"][rock_unit].keys():
                    param_names.append(f"{rock_unit}_{param}")
                    param_samples = np.array(param_dict["material_properties"][rock_unit][param]).reshape(-1, 1)
                    if samples_array is None:
                        samples_array = param_samples
                    else:
                        samples_array = np.hstack((samples_array, param_samples))

    else:
        # Legacy format: top level keys are rock units
        for layer in param_dict.keys():
            # Filter by layer_list if provided
            if layer_list is not None and layer not in layer_list:
                continue
            for param in param_dict[layer].keys():
                param_names.append(f"{layer}_{param}")
                param_samples = np.array(param_dict[layer][param]).reshape(-1, 1)
                if samples_array is None:
                    samples_array = param_samples
                else:
                    samples_array = np.hstack((samples_array, param_samples))

    return samples_array, param_names

def parse_truncnorm(spec: str):
    """
    Parses a string specification of a truncated normal distribution 

    Args:
        spec (str): String specifying the truncated normal distribution in the format:
            "truncnorm(a, b, loc=mean, scale=std).rvs(size=N, random_state=seed)"
    """
    pattern = (
        r"truncnorm\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*loc\s*=\s*([^,]+)\s*,\s*scale\s*=\s*([^)]+)\s*\)"
        r"\.rvs\(\s*size\s*=\s*(\d+)\s*,\s*random_state\s*=\s*(\d+)\s*\)"
    )
    match = re.search(pattern, spec)
    if not match:
        raise ValueError("String format does not match expected truncnorm pattern.")
    
    # Extract parameters
    a, b, loc, scale = map(float, match.groups()[:4])
    orig_size, orig_seed = map(int, match.groups()[4:])

    return a, b, loc, scale, orig_size, orig_seed

def parse_lognorm(spec: str):
    """
    Parses a string specification of a lognormal distribution from scipy.stats.
    Format: "scipy.stats.lognorm(s=..., scale=..., loc=...).rvs(size=..., random_state=...)"
    """
    # Regex pattern to capture s, scale, loc, size, and random_state
    # Handles optional 'scipy.stats.' prefix and variable spacing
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
    
    # Extracting and converting values
    s, scale, loc = map(float, match.groups()[:3])
    size, seed = map(int, match.groups()[3:])
    
    return s, scale, loc, size, seed

def get_params_chaospy(spec: str):
    """Extracts the parameters the input distribution from a string specification 
    and returns them in a format suitable for chaospy.
    Args:
        spec (str): String specifying the truncated normal distribution in the format:
            "truncnorm(a, b, loc=mean, scale=std).rvs(size=N, random_state=seed)"
            "lognorm(s=..., scale=..., loc=...).rvs(size=..., random_state=...)"
    Returns:
        tuple: A tuple containing (lower, upper, loc, scale) for chaospy.
    """
    if "truncnorm" in spec:
        dist_name = "truncnorm"
        a_scipy, b_scipy, loc, scale, orig_size, orig_seed = parse_truncnorm(spec)

        lower_chaos = (a_scipy * scale) + loc
        upper_chaos = (b_scipy * scale) + loc

        return lower_chaos, upper_chaos, loc, scale, dist_name
    elif "lognorm" in spec:
        dist_name = "lognorm"
        s, scale, loc, orig_size, orig_seed = parse_lognorm(spec)

        # 1. Calculate the Arithmetic Mean (m)
        m = scale * np.exp((s**2) / 2)

        # 2. Calculate the Arithmetic Variance (v), then get Std Dev
        v = (scale**2 * np.exp(s**2)) * (np.exp(s**2) - 1)
        std_dev = np.sqrt(v)
        
        return m, std_dev, None, None, dist_name
    else:
        raise ValueError("Unsupported distribution type in spec. Only 'truncnorm' and 'lognorm' are supported.")

def extract_distributions(param_names, base_config, rock_data_dir, nuclide_data_dir, parameters_dict=None):
    """
    Extracts distribution specifications for a list of parameter names from rock and nuclide data files.
    This preserves the exact ordering and naming returned by dict_to_array.
    
    Added for aligning parameter key ordering and naming consistency between sampling and surrogate training.
    """

    rock_data_dir = Path(rock_data_dir)
    nuclide_data_dir = Path(nuclide_data_dir)
    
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
    
    # Get all potential nuclides in the config
    nuclides = base_config.get('process_variables', {}).get('concentration', [])
    
    distributions = []
    
    for name in param_names:
        # Case 1: Geometry (units)
        if name.startswith("units_"):
            layer = name[6:]
            # Look up bounds in parameters_dict if available
            bounds = None
            if parameters_dict and "units" in parameters_dict and layer in parameters_dict["units"]:
                bounds = parameters_dict["units"][layer]
            else:
                # Default fallback or try to infer bounds
                bounds = [-100, -75]
            
            distributions.append({
                "name": name,
                "dist_type": "uniform",
                "parameters": [bounds[0], bounds[1]]
            })
            
        # Case 2: Nuclide properties (e.g. Quaternary_I-129_effective_diffusion_coefficient)
        elif any(f"_{nuc}_" in name for nuc in nuclides):
            nuc = next(nuc for nuc in nuclides if f"_{nuc}_" in name)
            prefix, suffix = name.split(f"_{nuc}_", 1)
            layer = prefix
            prop = suffix
            
            # Load nuclide distribution from YAML
            nuc_file = nuclide_data_dir / f"{sequence_map[layer]}.yaml"
            with open(nuc_file, "r", encoding="utf-8") as f:
                nuc_data = yaml.safe_load(f)
                
            # Get the sampled_data spec string
            spec = next(item["probability_distribution"]["sampled_data"] for item in nuc_data[prop] if item["nuclide"] == nuc)
            
            # Extract chaospy params
            params_ret = get_params_chaospy(spec)
            dist_name = params_ret[4]
            # Filter out None values
            clean_params = [p for p in params_ret[:4] if p is not None]
            
            distributions.append({
                "name": name,
                "dist_type": dist_name,
                "parameters": clean_params
            })
            
        # Case 3: Medium properties (e.g. Quaternary_porosity)
        else:
            # Find the rock layer prefix
            layer = next(l for l in sequence_map.keys() if name.startswith(f"{l}_"))
            prop = name[len(layer)+1:] # remove prefix "{layer}_"
            
            # Load rock properties
            rock_file = rock_data_dir / f"{layer}.yaml"
            with open(rock_file, "r", encoding="utf-8") as f:
                rock_data = yaml.safe_load(f)
                
            spec = rock_data[prop][0]["probability_distribution"]["sampled_data"]
            
            # Extract chaospy params
            params_ret = get_params_chaospy(spec)
            dist_name = params_ret[4]
            # Filter out None values
            clean_params = [p for p in params_ret[:4] if p is not None]
            
            distributions.append({
                "name": name,
                "dist_type": dist_name,
                "parameters": clean_params
            })
            
    return distributions

# Output data functions have been moved to the specific OGS BVR adapter (ogs_bvr_adapter.py)

def get_param_names(uncertain_parameters):
    """
    Extracts the parameter names in the correct aligned order directly from
    the uncertain_parameters dictionary structure.
    
    Args:
        uncertain_parameters (dict): The dictionary listing uncertain parameters.
        
    Returns:
        list: List of aligned parameter names.
    """
    param_names = []
    # 1. Geometry (units)
    if "units" in uncertain_parameters:
        for layer in uncertain_parameters["units"].keys():
            param_names.append(f"units_{layer}")
            
    # 2. Material properties (medium and nuclide) grouped by rock unit
    medium_props = uncertain_parameters.get("medium_properties", {})
    nuclide_props = uncertain_parameters.get("nuclide_properties", {})
    
    # Get all rock units in order
    all_rock_units = list(dict.fromkeys(list(medium_props.keys()) + list(nuclide_props.keys())))
    
    for rock_unit in all_rock_units:
        # First, add medium properties for this rock unit
        if rock_unit in medium_props:
            for prop in medium_props[rock_unit]:
                param_names.append(f"{rock_unit}_{prop}")
        # Second, add nuclide properties for this rock unit
        if rock_unit in nuclide_props:
            for nuclide, props in nuclide_props[rock_unit].items():
                for prop in props:
                    param_names.append(f"{rock_unit}_{nuclide}_{prop}")
                    
    return param_names


def get_output_names(z_interest=None, t_interest=None, output_qoi="I-129"):
    """
    Computes output names for BayesValidRox Model based on depth/time interests.
    
    Args:
        z_interest (list/float/int, optional): Depth of interest.
        t_interest (list/float/int, optional): Time of interest.
        output_qoi (str): The default quantity of interest.
        
    Returns:
        list: List of output names.
    """
    if z_interest is not None:
        z_list = z_interest if isinstance(z_interest, (list, np.ndarray)) else [z_interest]
        # Numeric depths -> "-225.0"; symbolic boundaries (setups 3/4) kept as-is.
        def _name(z):
            try:
                return str(float(z))
            except (ValueError, TypeError):
                return str(z)
        return [_name(z) for z in z_list]
    elif t_interest is not None:
        if isinstance(t_interest, (int, float, np.number)):
            return [f"t_{float(t_interest)}"]
        else:
            return [f"t_{float(t)}" for t in t_interest]
    else:
        return [output_qoi]


def create_input_space(param_names, base_config, rock_data_dir, nuclide_data_dir, uncertain_parameters=None):
    """
    Creates and initializes a BayesValidRox Input object with marginal distributions
    extracted from the database, applying physical correction constraints.
    
    Args:
        param_names (list): List of aligned parameter names.
        base_config (dict): Loaded config_python_bc.yaml dictionary.
        rock_data_dir (str/Path): Path to rock properties data folder.
        nuclide_data_dir (str/Path): Path to nuclide properties data folder.
        uncertain_parameters (dict, optional): The dictionary containing uncertain parameters definition.
        
    Returns:
        Input: The initialized BayesValidRox Input object.
    """
    from .bayesvalidrox import Input
    from .bayesvalidrox.surrogate_models.input_space import InputSpace
    
    inputs = Input()
    
    # Extract distribution configurations
    distributions = extract_distributions(
        param_names=param_names,
        base_config=base_config,
        rock_data_dir=rock_data_dir,
        nuclide_data_dir=nuclide_data_dir,
        parameters_dict=uncertain_parameters
    )
    
    # Add marginal distributions to BVR Input Space sequentially
    for dist in distributions:
        name = dist["name"]
        d_type = dist["dist_type"]
        params = list(dist["parameters"])
        
        # Enforce physical positivity constraints on truncnorm bounds to prevent negative values
        if d_type == "truncnorm":
            lower_chaos = params[0]
            upper_chaos = params[1]
            loc = params[2]
            scale = params[3]
            
            # Enforce physical positivity constraints on bounds
            if "porosity" in name:
                lower_chaos = max(lower_chaos, 0.01)
            elif "permeability" in name:
                lower_chaos = max(lower_chaos, 1e-21)
            elif "diffusion" in name:
                lower_chaos = max(lower_chaos, 1e-15)
                
            params = [lower_chaos, upper_chaos, loc, scale]
            
        inputs.add_marginals(
            name=name,
            dist_type=d_type,
            parameters=params
        )
        
    # Initialize parameter space to compute moments
    input_space = InputSpace(inputs)
    input_space.init_param_space()
    
    return inputs