"""File formats input/output data for training surrogate models with BayesValidRox"""

# Imports
import numpy as np
from pathlib import Path
import re
import yaml

# The order uncertain-parameter groups are walked in. Each name is BOTH the key
# used in sampling_config_{Case}.yaml and the folder name under output/{Case}/ -
# that equivalence is what removed the old hard-coded layer-name lookup table.
# Keep this in sync with data_io.GROUP_ORDER so the columns of X built from the
# HDF5 design and the distributions built from the YAMLs stay aligned.
GROUP_ORDER = (
    "geometry",
    "rock_data",
    "nuclide_sorption_data",
    "nuclide_water_diffusivity_data",
)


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

def parse_uniform(spec: str):
    """Parses a uniform distribution spec from scipy.stats.

    Format: "scipy.stats.uniform(loc=..., scale=...).rvs(size=..., random_state=...)"
    In scipy, uniform spans [loc, loc + scale] - NOT [loc, scale].
    Used by the geometry (rock_interface) bounds.
    """
    pattern = (
        r"(?:scipy\.stats\.)?uniform\s*\(\s*"
        r"loc\s*=\s*([^,]+)\s*,\s*"
        r"scale\s*=\s*([^)]+)\s*\)"
        r"(?:\.rvs\(\s*size\s*=\s*(\d+)\s*,\s*random_state\s*=\s*(\d+)\s*\))?"
    )
    match = re.search(pattern, spec)
    if not match:
        raise ValueError(f"String format does not match expected uniform pattern: {spec}")

    loc, scale = float(match.group(1)), float(match.group(2))
    return loc, scale


def get_params_chaospy(spec: str):
    """Extracts the parameters the input distribution from a string specification
    and returns them in a format suitable for chaospy.
    Args:
        spec (str): String specifying the truncated normal distribution in the format:
            "truncnorm(a, b, loc=mean, scale=std).rvs(size=N, random_state=seed)"
            "lognorm(s=..., scale=..., loc=...).rvs(size=..., random_state=...)"
            "uniform(loc=..., scale=...).rvs(size=..., random_state=...)"
    Returns:
        tuple: A tuple containing (lower, upper, loc, scale) for chaospy.
    """
    if "uniform" in spec:
        # scipy's uniform spans [loc, loc + scale]; BVR wants the two bounds.
        loc, scale = parse_uniform(spec)
        return loc, loc + scale, None, None, "uniform"
    elif "truncnorm" in spec:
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
        raise ValueError(
            "Unsupported distribution type in spec. Only 'uniform', 'truncnorm' "
            f"and 'lognorm' are supported. Got: {spec[:80]}"
        )

def _load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _spec_from_entry(entry):
    """Pull the scipy distribution string out of a data-hub YAML entry.

    Entries are normally a list with one dict; tolerate a bare dict too.
    """
    if isinstance(entry, list):
        if not entry:
            raise ValueError("Empty property entry in data file.")
        entry = entry[0]
    return entry["probability_distribution"]["sampled_data"]


def iter_uncertain(uncertain_parameters):
    """Walk the `uncertain_parameters` block in a fixed, documented order.

    Yields (param_name, folder, layer, prop) where

        folder  is BOTH the config key and the directory name under the case
                folder - that equivalence is the whole point of the new layout,
                and it is why no lookup table is needed any more.
        layer   is the YAML file name inside that folder (minus .yaml)
        prop    is the key to read inside that file

    `geometry` nests one level differently: geometry -> rock_interface -> [names],
    where the names are keys inside geometry/rock_interface.yaml.

    The ordering here defines the column order of X, so get_param_names() and
    extract_distributions() must both use it and cannot drift apart.
    """
    block = uncertain_parameters.get("uncertain_parameters", uncertain_parameters)

    ordered = [g for g in GROUP_ORDER if g in block]
    ordered += sorted(g for g in block if g not in GROUP_ORDER)

    for folder in ordered:
        layers = block[folder] or {}
        for layer in sorted(layers.keys()):
            props = layers[layer] or []
            for prop in props:
                yield f"{folder}_{layer}_{prop}", folder, layer, prop


def get_param_names_from_config(uncertain_parameters):
    """Parameter names in the same order the columns of X use."""
    return [name for name, _, _, _ in iter_uncertain(uncertain_parameters)]


def extract_distributions(uncertain_parameters, case_dir):
    """Read each uncertain parameter's distribution from the case data folders.

    Fully generic: nothing about layer or property names is hard-coded, so the
    same code works for any case even though the rock names differ completely
    between them (Case1 has Aptian/Valanginian_Wealden, Case3_Crystalline has
    Zechstein/basement, ...).

    Args:
        uncertain_parameters (dict): parsed sampling_config_{Case}.yaml.
        case_dir (str|Path): output/{Case}/ - the folder holding rock_data/,
            geometry/, nuclide_*_data/ ...

    Returns:
        list[dict]: one {name, dist_type, parameters} per uncertain parameter,
        in the same order as get_param_names_from_config().
    """
    case_dir = Path(case_dir)
    distributions = []
    cache = {}

    for name, folder, layer, prop in iter_uncertain(uncertain_parameters):
        if folder == "geometry":
            # one shared file whose keys are the interface names
            path = case_dir / folder / f"{layer}.yaml"
            key = prop
        else:
            # folder/{layer}.yaml, property is a key inside
            path = case_dir / folder / f"{layer}.yaml"
            key = prop

        if not path.exists():
            raise FileNotFoundError(
                f"Data file for '{name}' not found: {path}\n"
                f"The config key '{folder}' must match a folder under {case_dir}."
            )

        if path not in cache:
            cache[path] = _load_yaml(path)
        data = cache[path]

        if key not in data:
            raise KeyError(
                f"Property '{key}' not found in {path}. "
                f"Available: {sorted(data.keys())[:10]}"
            )

        spec = _spec_from_entry(data[key])
        params_ret = get_params_chaospy(spec)
        dist_name = params_ret[4]
        clean_params = [v for v in params_ret[:4] if v is not None]

        distributions.append({
            "name": name,
            "dist_type": dist_name,
            "parameters": clean_params,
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


def create_input_space(uncertain_parameters, case_dir):
    """
    Creates and initializes a BayesValidRox Input object with marginal distributions
    read from the case's data folders, applying physical correction constraints.

    Args:
        uncertain_parameters (dict): parsed sampling_config_{Case}.yaml.
        case_dir (str/Path): output/{Case}/ - holds rock_data/, geometry/, ...

    Returns:
        Input: The initialized BayesValidRox Input object.
    """
    from .bayesvalidrox import Input
    from .bayesvalidrox.surrogate_models.input_space import InputSpace

    inputs = Input()

    # Extract distribution configurations (generic - no hard-coded layer names)
    distributions = extract_distributions(uncertain_parameters, case_dir)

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