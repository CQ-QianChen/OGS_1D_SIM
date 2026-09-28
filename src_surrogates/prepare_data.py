"""Input parameters and distributions for BayesValidRox."""

import numpy as np
from pathlib import Path
import re
import yaml

# Order of the parameter groups. Each name is the key in the sampling config
# and the folder name under output/{Case}/. Must match data_io.GROUP_ORDER.
GROUP_ORDER = (
    "geometry",
    "rock_data",
    "nuclide_sorption_data",
    "nuclide_water_diffusivity_data",
)



def parse_truncnorm(spec: str):
    """Parse "truncnorm(a, b, loc=..., scale=...).rvs(...)"."""
    pattern = (
        r"truncnorm\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*loc\s*=\s*([^,]+)\s*,\s*scale\s*=\s*([^)]+)\s*\)"
        r"\.rvs\(\s*size\s*=\s*(\d+)\s*,\s*random_state\s*=\s*(\d+)\s*\)"
    )
    match = re.search(pattern, spec)
    if not match:
        raise ValueError("String format does not match expected truncnorm pattern.")
    
    a, b, loc, scale = map(float, match.groups()[:4])
    orig_size, orig_seed = map(int, match.groups()[4:])

    return a, b, loc, scale, orig_size, orig_seed

def parse_lognorm(spec: str):
    """Parse "scipy.stats.lognorm(s=..., scale=..., loc=...).rvs(...)"."""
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

def parse_uniform(spec: str):
    """Parse "scipy.stats.uniform(loc=..., scale=...).rvs(...)".
    Note scipy's uniform is [loc, loc + scale], not [loc, scale].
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
    """Distribution parameters from a truncnorm, lognorm or uniform string, in
    the form BayesValidRox wants.
    """
    if "uniform" in spec:
        # scipy: [loc, loc + scale]; BVR wants the two bounds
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

        # arithmetic mean
        m = scale * np.exp((s**2) / 2)

        # arithmetic variance -> std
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
    """Distribution string of a data-hub entry (a list of one dict, or a dict)."""
    if isinstance(entry, list):
        if not entry:
            raise ValueError("Empty property entry in data file.")
        entry = entry[0]
    return entry["probability_distribution"]["sampled_data"]


def iter_uncertain(uncertain_parameters):
    """Yield (param_name, folder, layer, prop) for every uncertain parameter.

    folder: key in the config and folder under output/{Case}/
    layer:  yaml file in that folder (without .yaml)
    prop:   key inside that file
    geometry is different: geometry -> rock_interface -> [interface names].

    This order is the column order of X.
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
    """Parameter names, in the column order of X."""
    return [name for name, _, _, _ in iter_uncertain(uncertain_parameters)]


def extract_distributions(uncertain_parameters, case_dir):
    """Distribution of each uncertain parameter, read from the case folders.

    uncertain_parameters: the parsed sampling config.
    case_dir: output/{Case}/
    Returns [{name, dist_type, parameters}], in the same order as the names.
    """
    case_dir = Path(case_dir)
    distributions = []
    cache = {}

    for name, folder, layer, prop in iter_uncertain(uncertain_parameters):
        if folder == "geometry":
            # one file, keys are the interface names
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



def get_output_names(z_interest=None, t_interest=None, output_qoi="I-129"):
    """Output names for the BVR model from z_interest."""
    if z_interest is not None:
        z_list = z_interest if isinstance(z_interest, (list, np.ndarray)) else [z_interest]
        # numbers -> '-225.0'; names stay as they are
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
    """BayesValidRox Input with the marginals read from the case folders."""
    from .bayesvalidrox import Input
    from .bayesvalidrox.surrogate_models.input_space import InputSpace

    inputs = Input()

    # distributions from the case folders
    distributions = extract_distributions(uncertain_parameters, case_dir)

    # add the marginals in order
    for dist in distributions:
        name = dist["name"]
        d_type = dist["dist_type"]
        params = list(dist["parameters"])
        
        # keep truncnorm lower bounds physical (positive)
        if d_type == "truncnorm":
            lower_chaos = params[0]
            upper_chaos = params[1]
            loc = params[2]
            scale = params[3]
            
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
        
    # build the input space
    input_space = InputSpace(inputs)
    input_space.init_param_space()
    
    return inputs