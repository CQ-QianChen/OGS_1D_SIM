"""
OGS-BVR Computational Model Adapter

This module serves as the interface between BayesValidRox (BVR) and the OpenGeosys (OGS) simulator.
It wraps OGS batch simulation executions within a BVR-compatible PyLinkForwardModel structure.

Dependencies:
    - model_fun.py: Contains OGS simulation runners (run_model).
    - sampling_fun.py: Contains OGS parameter configuration utility functions.
    - inputs/config_python_bc.yaml: OGS simulation base config dict.
    - inputs/setup_1_parameters.yaml: Uncertain parameter ranges and specifications.

Input Formats:
    - xx (np.ndarray): 2D array of shape (n_samples, n_params) representing parameter sets sampled by BVR.
    - kwargs (BVR model.func_args):
        - quantity_of_interests (list): List of QoI nuclides (e.g. ["I-129"]).
        - final_config (dict): Parsed OGS base configuration.
        - uncertain_parameters (dict): Parameter configurations.
        - param_names (list): Ordered parameter names matching columns of xx.
        - z_interest (list/float/None): Depth(s) of interest to extract.
        - t_interest (list/float/None): Timestep(s) of interest to extract.
        - default_qoi (str): Quantity of interest name.
        - parallel (bool): Toggles parallel execution.
        - cleanup (bool): Deletes simulation folders after runs are completed.
        - expected_t_values (list/None): Timeline for time-series alignment.

Output Format:
    - dict: A dictionary matching BVR requirements containing:
        - "x_values": np.ndarray of coordinates corresponding to the outputs.
        - "<output_name>": np.ndarray of shape (n_samples, n_features) for each target depth/timestep.
"""

import numpy as np
import sys
from pathlib import Path
import yaml

# Resolve paths dynamically relative to this script directory
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
surrogate_tests_dir = project_root / "Surrogate_tests"

for path in [str(project_root), str(surrogate_tests_dir)]:
    if path not in sys.path:
        sys.path.append(path)

# from ogs_model.model_fun import run_model  # original — moved to function body (see below)
from ogs_model.sampling_fun import combine_sampled_material_parameters
from src_surrogates import prepare_data
from src_surrogates.scaling import scale_data


def array_to_dict(xx, param_names, uncertain_parameters):
    """
    Converts a 2D numpy array xx (shape: n_samples, n_params) of sampled values
    back to the hierarchical dictionary structure expected by run_model().
    """
    n_samples = xx.shape[0]
    sampled_parameters = {}
    
    # Identify unique nuclides from the uncertain parameters config
    nuclides = set()
    if 'nuclide_properties' in uncertain_parameters:
        for layer, nuc_dict in uncertain_parameters['nuclide_properties'].items():
            for nuc in nuc_dict.keys():
                nuclides.add(nuc)
                
    # Rock units list to check medium properties prefix
    rock_units = list(uncertain_parameters.get('medium_properties', {}).keys()) + \
                 list(uncertain_parameters.get('nuclide_properties', {}).keys())
    rock_units = list(dict.fromkeys(rock_units))
    
    temp_medium = {}
    temp_nuclide = {}
    
    for j, name in enumerate(param_names):
        col_samples = xx[:, j]
        
        if name.startswith("units_"):
            layer = name[6:]
            if "units" not in sampled_parameters:
                sampled_parameters["units"] = {}
            sampled_parameters["units"][layer] = col_samples
            
        elif any(f"_{nuc}_" in name for nuc in nuclides):
            nuc = next(nuc for nuc in nuclides if f"_{nuc}_" in name)
            prefix, suffix = name.split(f"_{nuc}_", 1)
            layer = prefix
            prop = suffix
            
            if layer not in temp_nuclide:
                temp_nuclide[layer] = {}
            if nuc not in temp_nuclide[layer]:
                temp_nuclide[layer][nuc] = {}
            temp_nuclide[layer][nuc][prop] = col_samples
            
        else:
            # Medium property: prefix matches a rock unit
            layer = next((r for r in rock_units if name.startswith(f"{r}_")), None)
            if layer is not None:
                prop = name[len(layer)+1:]
                if layer not in temp_medium:
                    temp_medium[layer] = {}
                temp_medium[layer][prop] = col_samples
            else:
                raise ValueError(f"Could not parse parameter name: {name}")
                
    if temp_medium:
        sampled_parameters["medium_properties"] = temp_medium
    if temp_nuclide:
        sampled_parameters["nuclide_properties"] = temp_nuclide
        
    contains_material_properties = bool(temp_medium or temp_nuclide)
    if contains_material_properties:
        sampled_parameters["material_properties"] = combine_sampled_material_parameters(
            medium_properties=temp_medium,
            nuclide_properties=temp_nuclide
        )
        
    return sampled_parameters


def ogs_bvr_adapter(xx, **kwargs):
    """
    Adapter function that acts as the computational model for BVR's PyLink object.
    It receives xx of shape (n_samples, n_params) and returns a dictionary matching BVR's expectations.
    
    Required func_args (passed via kwargs):
        - quantity_of_interests: list of strings (e.g. ["I-129"])
        - final_config: dict
        - uncertain_parameters: dict
        - param_names: list of parameter names matching the columns of xx
    
    Optional func_args:
        - parallel: bool (default: False)
        - cleanup: bool (default: True)
        - z_interest: float, list of floats, or None (default: None)
        - t_interest: float, list of floats, or None (default: None)
        - default_qoi: str (default: first element of quantity_of_interests)
        - expected_t_values: list/array of float time steps to align output to
        - model_base_dir: str or Path
        - output_base_dir: str or Path
    """
    quantity_of_interests = kwargs.get("quantity_of_interests")
    final_config = kwargs.get("final_config")
    uncertain_parameters = kwargs.get("uncertain_parameters")
    param_names = kwargs.get("param_names")
    
    if None in [quantity_of_interests, final_config, uncertain_parameters, param_names]:
        raise ValueError("Missing one or more required arguments: quantity_of_interests, final_config, uncertain_parameters, param_names")
        
    parallel = kwargs.get("parallel", False)
    cleanup = kwargs.get("cleanup", True)
    z_interest = kwargs.get("z_interest", None)
    t_interest = kwargs.get("t_interest", None)
    default_qoi = kwargs.get("default_qoi", quantity_of_interests[0])
    expected_t_values = kwargs.get("expected_t_values", None)
    
    # Resolve default directories under "model_runs" in the current folder (Surrogate_tests)
    model_base_dir = kwargs.get("model_base_dir", str(current_dir / "model_runs" / "model"))
    output_base_dir = kwargs.get("output_base_dir", str(current_dir / "model_runs" / "results"))
    
    n_samples = xx.shape[0]
    
    # If a batch of multiple samples is provided, run them in parallel
    if n_samples > 1:
        parallel = True
    
    # 1. Convert xx to the nested dictionary expected by run_model
    sampled_parameters = array_to_dict(xx, param_names, uncertain_parameters)
    
    # ADDED: deferred import — avoids loading gmsh at module level which requires libGLU.so.1 (missing on headless servers)
    from ogs_model.model_fun import run_model
    # 2. Run the OGS model simulations
    raw_results = run_model(
        sampled_parameters=sampled_parameters,
        quantity_of_interests=quantity_of_interests,
        final_config=final_config,
        sample_size=n_samples,
        uncertain_parameters=uncertain_parameters,
        parallel=parallel,
        cleanup=cleanup,
        model_base_dir=model_base_dir,
        output_base_dir=output_base_dir
    )
    # 3. Format output for BVR
    is_geometry_varying = ("units" in sampled_parameters)
    if is_geometry_varying:
        data_dict, x_values = interpolate_geometry_varying_data(
            outputs_dict=raw_results,
            inputs_dict=sampled_parameters,
            final_config=final_config,
            output_qoi=default_qoi,
            z_interest=z_interest,
            t_interest=t_interest,
            expected_t_values=expected_t_values
        )
    else:
        # First, convert OGS raw results to standard format:
        # final_output: {nuclide: {t_yrs: array(n_samples, n_z)}}
        final_output, z_values_array, t_values_array = change_output_format(raw_results, save_name=None)
        
        # Extract quantity of interest using our local helper
        data_dict, x_values = extract_qoi_data(
            final_output=final_output,
            z_values_array=z_values_array,
            t_values_array=t_values_array,
            nuclide=default_qoi,
            z_interest=z_interest,
            t_interest=t_interest,
            expected_t_values=expected_t_values
        )
    
    out_dict = {"x_values": x_values}
    
    # Apply target scaling/transformation if present in kwargs
    transform_config = kwargs.get("transform_config", None)
    if transform_config is not None:
        data_dict = scale_data(data_dict, transform_config)
        
    out_dict.update(data_dict)
    
    return out_dict


# =========================================================================================
# Output formatting and extraction utilities (coupled to OGS 1D simulation output format)
# =========================================================================================

def change_output_format(nuclides_results, save_name=None):
    """
    Changes the output format from OGS simulations for saving. 
    Input: 
        nuclides_results: dict
            {nuclide: {(z, time): [n_samples, n_z]}
        save_name: Pathlib file or None
            If provided, saves the output to a compressed .npz file.
    Returns:
        final_output: dict
            {nuclide: {t: array(n_samples, n_z)}}
        z_values_array: array
            Array of z-coordinates corresponding to columns in final_output
        t_values_array: array
            Array of time points corresponding to keys in final_output
    """
    
    if save_name is not None and isinstance(save_name, str):
        save_name = Path(save_name)

    yr_to_s = 3.15576e+7 

    # 1. Identify unique z, t, and determine n_samples
    nuclide_names = list(nuclides_results.keys())
    # Use the first nuclide to extract global z and t values
    first_nuc = nuclide_names[0]
    all_keys = nuclides_results[first_nuc].keys() # These are (z, time) tuples
    
    unique_z = sorted(list(set(k[0] for k in all_keys)))
    unique_t = sorted(list(set(k[1] for k in all_keys)))
    
    # Determine n_samples from the first available list
    sample_list_example = next(iter(nuclides_results[first_nuc].values()))
    n_samples = len(sample_list_example)

    z_to_idx = {z: i for i, z in enumerate(unique_z)}
    t_to_idx = {t: i for i, t in enumerate(unique_t)}

    # 2. Initialize final_output structure
    # {nuclide: {t_yrs: array(n_samples, n_z)}}
    final_output = {}

    # 3. Populate the arrays
    for nuc_name, profiles in nuclides_results.items():
        final_output[nuc_name] = {}
        
        # We create a 3D block for this nuclide [time, samples, z]
        # and then split it into the required dictionary format
        data_cube = np.zeros((len(unique_t), n_samples, len(unique_z)))

        for (z, t), samples in profiles.items():
            t_idx = t_to_idx[t]
            z_idx = z_to_idx[z]
            data_cube[t_idx, :, z_idx] = samples

        # Store in the dictionary by time (in years)
        for t_val in unique_t:
            t_yrs = t_val / yr_to_s
            t_idx = t_to_idx[t_val]
            final_output[nuc_name][t_yrs] = data_cube[t_idx]

    z_values_array = np.array(unique_z)
    t_values_array = np.array(unique_t) / yr_to_s

    # 4. Save results 
    if save_name is not None:
        save_dict = {
            't_values': t_values_array,
            'z_values': z_values_array, 
            'results': final_output
        }
        # Note: Saving a nested dict in npz requires 'allow_pickle=True'
        np.savez_compressed(save_name, **save_dict)
    
    return final_output, z_values_array, t_values_array


def get_output_at_z(data_dict, z_array, target_z_list, nuclide):
    """
    Extracts concentration over time for all samples at a specific depth and a given nuclide.
    
    Args: 
        data_dict: dict
            {nuclide: {t: array(n_samples, n_z)}}
        z_array: array
            Array of z-coordinates corresponding to columns in data_dict
        target_z_list: list of floats
            List of target z-values for which to extract time series
        nuclide: str
            The nuclide for which to extract the data (e.g., "I-129")

    Returns: dict {target_z: array(n_samples, n_t)}
    """
    if nuclide not in data_dict:
        raise ValueError(f"Nuclide '{nuclide}' not found in data_dict. Available nuclides: {list(data_dict.keys())}")
    if not isinstance(nuclide, str):
        raise ValueError(f"Nuclide must be a string. Received type {type(nuclide)}")
    
    results_dict = {}
    for target_z in target_z_list:
        # 1. Find the index of the closest z-value
        z_idx = np.argmin(np.abs(z_array - target_z))
        actual_z = z_array[z_idx]
        
        # 2. Get and sort all time steps
        t_values = sorted(data_dict[nuclide].keys())
        n_t = len(t_values)
        
        # 3. Initialize the array: (n_samples, n_t)
        # Get n_samples from the first available time step
        n_samples = data_dict[nuclide][t_values[0]].shape[0]
        result_matrix = np.zeros((n_samples, n_t))
       
        # 4. Fill the matrix
        # For each time step, grab the column corresponding to our z-index
        for t_idx, t in enumerate(t_values):
            # final_output[t] is (n_samples, n_z)
            # We take all samples (rows) at our specific z_idx (column)
            result_matrix[:, t_idx] = data_dict[nuclide][t][:, z_idx]
        
        rounded_z = np.round(actual_z * 2) / 2
        results_dict[rounded_z] = result_matrix
    return results_dict


def get_output_at_t(data_dict, t_array, target_t_list, nuclide):
    """
    Extracts concentration over time for all samples at a specific depth and a given nuclide.
    
    Args: 
        data_dict: dict
            {nuclide: {t: array(n_samples, n_z)}}
        t_array: array
            Array of time coordinates corresponding to keys in data_dict
        target_t_list: list of floats
            List of target time values for which to extract data
        nuclide: str
            The nuclide for which to extract the data (e.g., "I-129")

    Returns: dict {target_t: array(n_samples, n_z)}, and the t_values_array
    """

    results_dict = {}
    for target_t in target_t_list:
        # 1. Find the index of the closest z-value
        t_idx = np.argmin(np.abs(t_array - target_t))
        actual_t = t_array[t_idx]
    
        results_dict[actual_t] = data_dict[nuclide][actual_t]
    
    return results_dict


def align_time_series(val, t_values_array, expected_t_values):
    """
    Aligns a time series array 'val' (shape: n_samples, len(t_values_array))
    to the 'expected_t_values' timeline.
    Fills in NaNs for missing time steps.
    """
    n_samples = val.shape[0]
    n_expected = len(expected_t_values)
    aligned_val = np.full((n_samples, n_expected), np.nan)
    
    # Map each sample time step to the closest expected time step
    for t_idx_sample, t in enumerate(t_values_array):
        idx = np.argmin(np.abs(expected_t_values - t))
        # Check if the time difference is small (within 5% tolerance)
        if np.abs(expected_t_values[idx] - t) / (expected_t_values[idx] + 1e-30) < 0.05:
            aligned_val[:, idx] = val[:, t_idx_sample]
            
    return aligned_val


def resolve_boundary_z(z_name, sample_units):
    """
    Resolves a boundary name to the sample-specific depth dynamically.

    Args:
        z_name (str): The name of the boundary (e.g. 'Opalinus_Clay_bottom').
        sample_units (dict): Mapping from layer boundary names to depth values for the current sample.

    Returns:
        float: Resolved boundary depth coordinate.
    """
    if z_name in sample_units:
        return float(sample_units[z_name])
    # Check common aliases
    alias_map = {
        'Opalinus_Clay_top': 'Jurassic_Middle_sequence2_bottom',
        'host_rock_top': 'Jurassic_Middle_sequence2_bottom',
        'host_rock_bottom': 'Opalinus_Clay_bottom',
    }
    if z_name in alias_map:
        target = alias_map[z_name]
        if target in sample_units:
            return float(sample_units[target])
    raise ValueError(f"Cannot resolve boundary name '{z_name}' in sample units.")


def resolve_boundary_z_constant(z_name, final_config):
    """
    Resolves a boundary name to the constant depth specified in final_config.

    Args:
        z_name (str): The name of the boundary (e.g. 'Opalinus_Clay_bottom').
        final_config (dict): The parsed OGS base configuration.

    Returns:
        float: Resolved constant boundary depth coordinate.
    """
    if final_config is None or 'units' not in final_config:
        raise ValueError(f"Cannot resolve boundary '{z_name}': final_config is not loaded.")
    units = final_config['units']
    if z_name in units:
        return float(units[z_name])
    alias_map = {
        'Opalinus_Clay_top': 'Jurassic_Middle_sequence2_bottom',
        'host_rock_top': 'Jurassic_Middle_sequence2_bottom',
        'host_rock_bottom': 'Opalinus_Clay_bottom',
    }
    if z_name in alias_map:
        target = alias_map[z_name]
        if target in units:
            return float(units[target])
    raise ValueError(f"Cannot resolve boundary name '{z_name}' in config units.")


def extract_qoi_data(final_output, z_values_array, t_values_array, nuclide, z_interest=None, t_interest=None, expected_t_values=None):
    """
    Extracts the quantity of interest data based on spatial (z_interest) and temporal (t_interest) settings.
    
    Args:
        final_output (dict): Output in format {nuclide: {t: array(n_samples, n_z)}}
        z_values_array (array): Array of all z-coordinates in the simulation.
        t_values_array (array): Array of all time values in the simulation.
        nuclide (str): Name of the nuclide (e.g. "I-129").
        z_interest (list/float/None): Depth(s) of interest.
        t_interest (list/float/None): Time step(s) of interest.
        expected_t_values (array/None): Expected timeline for aligning simulated outputs.
        
    Returns:
        tuple: (results_dict, x_values)
            - results_dict (dict): A dictionary of {output_key: array(n_samples, n_features)}
            - x_values (array): Independent coordinates corresponding to the features.
    """
    # Convert scalar inputs to lists/arrays
    if z_interest is not None:
        if isinstance(z_interest, (int, float, np.number, str)):
            z_list = [z_interest]
        else:
            z_list = list(z_interest)
    else:
        z_list = None

    # Load final_config if z_list contains a string
    final_config = None
    if z_list is not None and any(isinstance(z, str) for z in z_list):
        config_path = Path(__file__).resolve().parent / "inputs" / "config_python_bc.yaml"
        if config_path.exists():
            with open(config_path, "r") as f:
                final_config = yaml.safe_load(f)

    if t_interest is not None:
        if isinstance(t_interest, (int, float, np.number)):
            t_list = [float(t_interest)]
        else:
            t_list = [float(t) for t in t_interest]
    else:
        t_list = None

    t_keys = sorted(list(final_output[nuclide].keys()))
    n_samples = final_output[nuclide][t_keys[0]].shape[0]
    n_z = len(z_values_array)
    
    results = {}
    
    # Case 1: Spatial interest specified, no specific temporal interest (return full time series per depth)
    if z_list is not None and t_list is None:
        for z in z_list:
            if isinstance(z, str):
                z_val = resolve_boundary_z_constant(z, final_config)
                key = z
            else:
                z_val = float(z)
                key = str(float(z))
            z_idx = np.argmin(np.abs(z_values_array - z_val))
            actual_z = z_values_array[z_idx]
            
            # Extract time series
            val = np.zeros((n_samples, len(t_keys)))
            for t_idx, t_val in enumerate(t_keys):
                val[:, t_idx] = final_output[nuclide][t_val][:, z_idx]
                
            if expected_t_values is not None:
                val = align_time_series(val, np.array(t_keys), expected_t_values)
                
            results[key] = val
        x_values = np.array(expected_t_values) if expected_t_values is not None else np.array(t_keys)

    # Case 2: Temporal interest specified, no specific spatial interest (return full spatial profiles per timestep)
    elif z_list is None and t_list is not None:
        for t in t_list:
            key = f"t_{t}"
            t_idx = np.argmin(np.abs(np.array(t_keys) - t))
            closest_t = t_keys[t_idx]
            
            if np.abs(closest_t - t) / (t + 1e-30) < 0.05:
                results[key] = final_output[nuclide][closest_t]
            else:
                results[key] = np.full((n_samples, n_z), np.nan)
        x_values = z_values_array

    # Case 3: Both spatial and temporal interests specified (return values at specific times for each depth)
    elif z_list is not None and t_list is not None:
        for z in z_list:
            if isinstance(z, str):
                z_val = resolve_boundary_z_constant(z, final_config)
                key = z
            else:
                z_val = float(z)
                key = str(float(z))
            z_idx = np.argmin(np.abs(z_values_array - z_val))
            actual_z = z_values_array[z_idx]
            
            val = np.zeros((n_samples, len(t_keys)))
            for t_idx, t_val in enumerate(t_keys):
                val[:, t_idx] = final_output[nuclide][t_val][:, z_idx]
                
            if expected_t_values is not None:
                aligned_val = align_time_series(val, np.array(t_keys), expected_t_values)
                selected_val = np.zeros((n_samples, len(t_list)))
                for t_idx, t in enumerate(t_list):
                    t_idx_exp = np.argmin(np.abs(expected_t_values - t))
                    selected_val[:, t_idx] = aligned_val[:, t_idx_exp]
                results[key] = selected_val
            else:
                selected_val = np.zeros((n_samples, len(t_list)))
                for t_idx, t in enumerate(t_list):
                    t_idx_sim = np.argmin(np.abs(np.array(t_keys) - t))
                    selected_val[:, t_idx] = val[:, t_idx_sim]
                results[key] = selected_val
        x_values = np.array(t_list)

    # Case 4: Neither specified (return flattened space-time vector)
    else:
        if expected_t_values is not None:
            n_expected = len(expected_t_values)
            sample_vals = np.full((n_samples, n_z * n_expected), np.nan)
            for z_idx in range(n_z):
                val = np.zeros((n_samples, len(t_keys)))
                for t_idx, t_val in enumerate(t_keys):
                    val[:, t_idx] = final_output[nuclide][t_val][:, z_idx]
                aligned_val = align_time_series(val, np.array(t_keys), expected_t_values)
                for t_idx_exp in range(n_expected):
                    sample_vals[:, t_idx_exp * n_z + z_idx] = aligned_val[:, t_idx_exp]
            x_values = np.arange(n_z * n_expected)
        else:
            sample_vals = np.zeros((n_samples, len(t_keys) * n_z))
            for t_idx, t_val in enumerate(t_keys):
                sample_vals[:, t_idx * n_z : (t_idx + 1) * n_z] = final_output[nuclide][t_val]
            x_values = np.arange(len(t_keys) * n_z)
        results[nuclide] = sample_vals

    # Squeeze the first dimension (n_samples) if there is only 1 sample
    for key in list(results.keys()):
        if n_samples == 1:
            results[key] = results[key][0]
            
    # Convert flux from /second to /year if QoI is a flux
    if "Flux" in nuclide:
        yr_to_s = 3.15576e+7
        for key in list(results.keys()):
            results[key] = results[key] * yr_to_s
            
    return results, x_values


def _get_source_location(source):
    """
    Extracts the start and end z-coordinate locations of the source.

    Args:
        source (dict): Source configuration dictionary with 'start_loc' and 'end_loc'.

    Returns:
        tuple: (source_start, source_end) containing the start and end coordinates.
    """
    source_start = source["start_loc"]
    source_end = source["end_loc"]
    return source_start, source_end


def _generate_1d_grid(units, source, dz_min=1.0, dz_max=200.0, growth_rate=1.5):
    """
    Generates a 1D graded grid with finer spacing near the source locations,
    adapted from the mesh generation logic in src.create_mesh.

    Args:
        units (dict): Geological units mapping to their boundary depths.
        source (dict): Source configuration dictionary.
        dz_min (float, optional): Smallest coordinate step size near the source. Defaults to 1.0.
        dz_max (float, optional): Largest coordinate step size far from the source. Defaults to 200.0.
        growth_rate (float, optional): Growth rate controlling node spacing expansion. Defaults to 1.5.

    Returns:
        np.ndarray: Sorted list of 1D coordinates representing grid points.
    """
    source_start, source_end = _get_source_location(source)

    unit_depths = units.values()
    unit_top = max(unit_depths)
    unit_bottom = min(unit_depths)
    
    dz = dz_min
    points_up = [source_start]
    while points_up[-1] < unit_top:
        dz = min(dz * growth_rate, dz_max)
        points_new = points_up[-1] + dz
        if points_new > unit_top:
            points_new = unit_top
        points_up.append(points_new)

    dz = dz_min
    points_down = [source_end]
    while points_down[-1] > unit_bottom:
        dz = min(dz * growth_rate, dz_max)
        points_new = points_down[-1] - dz
        if points_new < unit_bottom:
            points_new = unit_bottom
        points_down.append(points_new)

    points = np.unique(np.concatenate([points_down, points_up, list(unit_depths)]))

    return np.sort(points)


def interpolate_geometry_varying_data(outputs_dict, inputs_dict, final_config, output_qoi, z_interest=None, t_interest=None, expected_t_values=None):
    """
    Reconstructs spatial profiles for each sample and interpolates the raw UQ outputs 
    to specific depths of interest to handle variable meshes across samples.

    Args:
        outputs_dict (dict): Raw results dictionary matching OGS output.
        inputs_dict (dict): Dictionary containing the sampled input parameters.
        final_config (dict): Default OGS base configuration.
        output_qoi (str): The name of the nuclide or output field of interest.
        z_interest (list/float/None, optional): Target depths to interpolate. Defaults to None.
        t_interest (list/float/None, optional): Target timesteps (in years) to extract. Defaults to None.
        expected_t_values (np.ndarray/None, optional): Reference timeline to align outputs. Defaults to None.

    Returns:
        tuple: (y, x_values) where:
            - y (dict): Mapping target coordinate keys to arrays of shape (n_samples, n_features).
            - x_values (np.ndarray): Array of independent coordinates (time steps or depths).
    """
    from scipy.interpolate import interp1d
    
    sample_size = len(next(iter(inputs_dict['units'].values())))
    
    all_keys = list(outputs_dict[output_qoi].keys())
    unique_z = sorted(list(set(k[0] for k in all_keys)))
    unique_z_arr = np.array(unique_z)
    unique_t = sorted(list(set(k[1] for k in all_keys)))
    yr_to_s = 3.15576e+7
    t_values_array = np.array(unique_t) / yr_to_s
    
    key_counters = {k: 0 for k in all_keys}
    
    if z_interest is not None:
        if isinstance(z_interest, (int, float, np.number, str)):
            z_list = [z_interest]
        else:
            z_list = list(z_interest)
    else:
        z_list = None
        
    if t_interest is not None:
        if isinstance(t_interest, (int, float, np.number)):
            t_list = [float(t_interest)]
        else:
            t_list = [float(t) for t in t_interest]
    else:
        t_list = None
        
    if z_list is None:
        z_list_all = np.linspace(-585.0, 580.0, 1000)
        
    y = {}
    if z_list is not None and t_list is None:
        n_t_out = len(expected_t_values) if expected_t_values is not None else len(unique_t)
        for z in z_list:
            y[str(z)] = np.zeros((sample_size, n_t_out))
    elif z_list is None and t_list is not None:
        for t in t_list:
            y[f"t_{t}"] = np.zeros((sample_size, len(z_list_all)))
    elif z_list is not None and t_list is not None:
        for z in z_list:
            y[str(z)] = np.zeros((sample_size, len(t_list)))
    else:
        # If both are None, default to a predefined space-time grid or just return all points
        pass
        
    for i in range(sample_size):
        sample_units = {}
        for layer, samples in inputs_dict['units'].items():
            sample_units[layer] = float(samples[i])
        for layer, val in final_config['units'].items():
            if layer not in sample_units:
                sample_units[layer] = float(val)
                
        z_coords = _generate_1d_grid(
            units=sample_units,
            source=final_config['source'],
            dz_min=1,
            dz_max=200,
            growth_rate=1.5
        )
        
        # Map each z coordinate to the closest unique_z key to avoid floating-point precision mismatches
        z_to_key = {}
        for z in z_coords:
            idx = np.searchsorted(unique_z_arr, z)
            candidates = []
            if idx < len(unique_z_arr):
                candidates.append(unique_z_arr[idx])
            if idx > 0:
                candidates.append(unique_z_arr[idx - 1])
            z_key = min(candidates, key=lambda x: abs(x - z))
            z_to_key[z] = z_key
        
        temp_val = {}
        if z_list is not None:
            for z in z_list:
                temp_val[z] = np.zeros(len(unique_t))
                
        for t_idx, t in enumerate(unique_t):
            t_yr = t / yr_to_s
            vals = []
            for z in z_coords:
                z_key = z_to_key[z]
                key = (z_key, t)
                vals.append(outputs_dict[output_qoi][key][key_counters[key]])
                key_counters[key] += 1
            vals = np.array(vals)
            
            f_interp = interp1d(z_coords, vals, kind='linear', fill_value='extrapolate')
            
            if z_list is not None and t_list is None:
                for z in z_list:
                    if isinstance(z, str):
                        z_val_sample = resolve_boundary_z(z, sample_units)
                    else:
                        z_val_sample = float(z)
                    temp_val[z][t_idx] = f_interp(z_val_sample)
            elif z_list is None and t_list is not None:
                for t_target in t_list:
                    if np.abs(t_yr - t_target) / (t_target + 1e-30) < 0.05:
                        y[f"t_{t_target}"][i, :] = f_interp(z_list_all)
            elif z_list is not None and t_list is not None:
                for z in z_list:
                    if isinstance(z, str):
                        z_val_sample = resolve_boundary_z(z, sample_units)
                    else:
                        z_val_sample = float(z)
                    temp_val[z][t_idx] = f_interp(z_val_sample)
                    
        # Apply alignment or selection
        if z_list is not None and t_list is None:
            for z in z_list:
                if expected_t_values is not None:
                    aligned = align_time_series(temp_val[z].reshape(1, -1), t_values_array, expected_t_values)
                    y[str(z)][i, :] = aligned[0]
                else:
                    y[str(z)][i, :] = temp_val[z]
        elif z_list is not None and t_list is not None:
            for z in z_list:
                if expected_t_values is not None:
                    aligned = align_time_series(temp_val[z].reshape(1, -1), t_values_array, expected_t_values)
                    for t_target_idx, t_target in enumerate(t_list):
                        t_idx_exp = np.argmin(np.abs(expected_t_values - t_target))
                        y[str(z)][i, t_target_idx] = aligned[0, t_idx_exp]
                else:
                    for t_target_idx, t_target in enumerate(t_list):
                        t_idx_sim = np.argmin(np.abs(t_values_array - t_target))
                        y[str(z)][i, t_target_idx] = temp_val[z][t_idx_sim]
                        
    if z_list is not None and t_list is None:
        x_values = expected_t_values if expected_t_values is not None else t_values_array
    elif z_list is None and t_list is not None:
        x_values = z_list_all
    elif z_list is not None and t_list is not None:
        x_values = np.array(t_list)
    else:
        x_values = None
        
    # Squeeze the first dimension (n_samples) if there is only 1 sample
    for key in list(y.keys()):
        if sample_size == 1:
            y[key] = y[key][0]
            
    # Convert flux from /second to /year if QoI is a flux
    if "Flux" in output_qoi:
        yr_to_s = 3.15576e+7
        for key in list(y.keys()):
            y[key] = y[key] * yr_to_s
            
    return y, x_values


def load_and_extract_data(file_path, output_qoi, z_interest=None, t_interest=None, transform_config=None):
    """
    Loads training/validation NPZ files and extracts input/output arrays formatted for BayesValidRox.
    
    Args:
        file_path (str/Path): Path to the saved .npz dataset.
        output_qoi (str): Quantity of interest.
        z_interest (list/float/None): Depths of interest.
        t_interest (list/float/None): Timesteps of interest.
        transform_config (dict, optional): Scaling configuration to apply to the targets. Defaults to None.
        
    Returns:
        tuple: (X, y, param_names, t_values_array)
            - X (np.ndarray): 2D input samples array.
            - y (dict): Target output dictionary.
            - param_names (list): List of parameter names.
            - t_values_array (np.ndarray): Array of all time values from the simulation.
    """
    print(f"Loading samples from: {file_path}")
    data = np.load(file_path, allow_pickle=True)
    inputs_dict = data['inputs'].item()
    outputs_dict = data['outputs'].item()
    
    X, param_names = prepare_data.dict_to_array(inputs_dict)
    
    is_geometry_varying = ("units" in inputs_dict)
    if is_geometry_varying:
        config_path = Path(__file__).resolve().parent / "inputs" / "config_python_bc.yaml"
        with open(config_path, "r") as f:
            final_config = yaml.safe_load(f)
        y, x_values = interpolate_geometry_varying_data(
            outputs_dict=outputs_dict,
            inputs_dict=inputs_dict,
            final_config=final_config,
            output_qoi=output_qoi,
            z_interest=z_interest,
            t_interest=t_interest
        )
    else:
        final_output, z_values_array, t_values_array = change_output_format(outputs_dict, save_name=None)
        y, x_values = extract_qoi_data(
            final_output=final_output,
            z_values_array=z_values_array,
            t_values_array=t_values_array,
            nuclide=output_qoi,
            z_interest=z_interest,
            t_interest=t_interest
        )
        
    # Set all values smaller than 1e-12 to 0.0 for concentration (non-flux) QOIs
    if "flux" not in output_qoi.lower():
        for key in y.keys():
            y[key][y[key] < 1e-12] = 0.0
        
    if transform_config is not None:
        y = scale_data(y, transform_config)
    
    return X, y, param_names, x_values
