"""
"""
import numpy as np 
from pathlib import Path
from collections import defaultdict

def change_output_format(nuclides_results, save_name=None): 
    """
    Changes the output format from OGS simulations for saving. 
    Input: 
        nuclides_results: dict
            {sample_name: {'concentration_profiles': {nuc_name: {(x,y,z,t): value}}}}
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

    # 1. Identify all unique z, t, and nuclide names across the dataset
    all_keys = []
    nuclide_names = set()
    for sample in nuclides_results.values():
        for nuc_name, nuc_data in sample['concentration_profiles'].items():
            nuclide_names.add(nuc_name)
            all_keys.extend(nuc_data.keys())

    unique_t = sorted(list(set(k[3] for k in all_keys)))
    unique_z = sorted(list(set(k[2] for k in all_keys)))
    
    z_to_idx = {z: i for i, z in enumerate(unique_z)}
    t_to_idx = {t: i for i, t in enumerate(unique_t)}

    # 2. Initialize the result structure: {nuc: {time: [rows of samples]}}
    # We use a nested lambda to handle the extra nuclide layer
    temp_storage = defaultdict(lambda: defaultdict(lambda: [None] * len(nuclides_results)))

    # 3. Populate the storage
    for sample_idx, (sample_name, sample_data) in enumerate(nuclides_results.items()):
        nuc_profiles = sample_data['concentration_profiles']
        
        for nuc_name in nuclide_names:
            profiles = nuc_profiles[nuc_name]
            
            # Pre-fill local matrix for this sample [time x z]
            sample_matrix = np.zeros((len(unique_t), len(unique_z)))
            
            for (x, y, z, t), value in profiles.items():
                t_idx = t_to_idx[t]
                z_idx = z_to_idx[z]
                sample_matrix[t_idx, z_idx] = value
            
            # Add this sample's data to the global structure
            for t_idx, t_val in enumerate(unique_t):
                t_yrs = t_val / yr_to_s
                temp_storage[nuc_name][t_yrs][sample_idx] = sample_matrix[t_idx]

    # 4. Final conversion: Convert the lists of samples into 2D NumPy arrays
    final_output = {}
    for nuc in nuclide_names:
        final_output[nuc] = {t: np.array(samples) for t, samples in temp_storage[nuc].items()}

    z_values_array = np.array(unique_z)
    t_values_array = np.array(unique_t) / yr_to_s

    # 5. Save results 
    if save_name is not None:
        # We unpack the nuc dictionaries into individual arrays for npz storage
        # Note: This names arrays in the file as 'I-129_t0', 'I-129_t315', etc.
        # Alternatively, we save as a single object if preferred.
        save_dict = {
            't_values': t_values_array,
            'z_values': z_values_array
        }
        # Adding the nuclide data
        for nuc_name, time_dict in final_output.items():
            for t_val, arr in time_dict.items():
                save_dict[f"{nuc_name}_t{t_val}"] = arr
                
        np.savez_compressed(save_name, **save_dict)
    
    return final_output, z_values_array, t_values_array
    

# Save individual nuclide results for the surrogate model we want 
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