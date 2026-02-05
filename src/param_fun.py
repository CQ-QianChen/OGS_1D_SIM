"""
Functions to estimate parameters based on other parameters 
"""
import re
import os
from scipy.stats import truncnorm
import numpy as np
import pandas as pd
from scipy.optimize import root


def parse_truncnorm(spec: str, n_samples=None, seed=None):
    """
    Parses a string specification of a truncated normal distribution 
    and returns samples from a scipy.stats.truncnorm object.
    Args:
        spec (str): String specifying the truncated normal distribution in the format:
            "truncnorm(a, b, loc=mean, scale=std).rvs(size=N, random_state=seed)"
        n_samples (int, optional): Number of samples to generate. If None, uses the size from the spec.
        seed (int, optional): Random seed for reproducibility. If None, uses the seed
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

    dist = truncnorm(a, b, loc=loc, scale=scale)
    if n_samples is not None:
        size = n_samples
    else:
        size = orig_size
    if seed is not None:
        random_state = seed
    else:
        random_state = orig_seed
    
    samples = dist.rvs(size=size, random_state=random_state)

    return samples

def dict_to_array(param_dict):
    """
    Converts a nested dictionary of material property samples into a 2D array and a list of parameter names.
    Args:
        param_dict (dict): Nested dictionary with structure {layer: {param: samples_array}}
    Returns:
        tuple: A tuple containing:
            - samples_array (np.ndarray): 2D array where each column corresponds to a parameter.
            - param_names (list): List of parameter names corresponding to the columns in samples_array.
    """

    samples_array = None 
    param_names = []

    for layer in param_dict:
        for param in param_dict[layer]:
            param_names.append(f"{layer}_{param}")
            param_samples = param_dict[layer][param].reshape(-1,1)  
            if samples_array is None:
                samples_array = param_samples
            else:
                samples_array = np.hstack((samples_array, param_samples))
    return samples_array, param_names


def read_constants(nuclide, folder_path): 
    """Reads constant parameters (De and Kd) for a given nuclide from CSV files in the specified folder.
    Args:
        nuclide (str): The nuclide for which to read the parameters.
        folder_path (str or Path): The path to the folder containing the CSV files.
    Returns:
        tuple: Two dictionaries containing De and Kd values.
    """
    # Construct file paths
    de_path = folder_path / 'nuclide_diffusion_parameters.csv'
    kd_path = folder_path / 'nuclide_sorption_parameters.csv'

    # Check if files exist
    if not os.path.exists(de_path):
        raise FileNotFoundError(f"De file not found: {de_path}")
    if not os.path.exists(kd_path):
        raise FileNotFoundError(f"Kd file not found: {kd_path}")

    # Read De -----------------------------
    de_data = pd.read_csv(de_path, delimiter=';')
    de_data = de_data.iloc[1:]

    de_data['De'] = de_data['De'].str.replace(',', '.', regex=False)
    de_data['De'] = pd.to_numeric(de_data['De'], errors='coerce')

    # Extract values
    de_value = de_data.loc[de_data['nuclide'] == nuclide, 'De'].values

    # Build dict
    de_dict = {i: float(de_value[i]) for i in range(10)}

    # Read Kd -----------------------------
    kd_data = pd.read_csv(kd_path, delimiter=';')
    kd_data = kd_data.iloc[1:]

    kd_data['Kd'] = kd_data['Kd'].str.replace(',', '.', regex=False)
    kd_data['Kd'] = pd.to_numeric(kd_data['Kd'], errors='coerce')

    kd_value = kd_data.loc[kd_data['nuclide'] == nuclide, 'Kd'].values
    kd_dict = {i: float(kd_value[i]) for i in range(10)}

    return de_dict, kd_dict


# Not used currently, but might be useful in the future
# def fit_truncnorm_from_moments(xmin, xmax, mean, std):
#     """Fits a truncated normal distribution to given moments (mean and std) and truncation limits (xmin, xmax).
#     I created this function since I noticed that Qian's implementation (scipy_stats_rvs) was not consistent with the input data 
#     (not for all, but only some cases).
#     Args:
#         xmin (float): Minimum truncation limit.
#         xmax (float): Maximum truncation limit.
#         mean (float): Desired mean of the distribution.
#         std (float): Desired standard deviation of the distribution.
#         Returns:
#         tuple: A tuple containing the parameters (a, b, loc, scale) of the fitted truncated normal distribution.
#         """
#     def equations(p):
#         loc, scale = p
#         a = (xmin - loc) / scale
#         b = (xmax - loc) / scale
#         Z = norm.cdf(b) - norm.cdf(a)
#         Δ = (norm.pdf(a) - norm.pdf(b)) / Z
#         T = 1 + (a * norm.pdf(a) - b * norm.pdf(b)) / Z - Δ**2
#         mean_model = loc + scale * Δ
#         std_model = scale * np.sqrt(T)
#         return [mean_model - mean, std_model - std]

#     # Initial guesses
#     loc0 = mean
#     scale0 = std
#     sol = root(equations, [loc0, scale0])
#     loc, scale = sol.x
#     a = (xmin - loc) / scale
#     b = (xmax - loc) / scale
#     return a, b, loc, scale
  
# def read_parameter_file(file_dict, use_dict=False, scipy_format=False):
#     """Reads a parameter specification from a dictionary and returns the distribution name and parameters
#     The format is to be read in BayesValidRox (ChaosPy)
#     Args:
#         file_dict (dict): Dictionary containing parameter specifications.
#         use_dict (bool): If True, reads the inputs from the dictionary scipy_stats_rvs.
#         scipy_format (bool): If True, returns the parameters in the format used by scipy.stats.
#         Returns:
#         tuple: A tuple containing the distribution name and its parameters.
#     """
#     dist_name = file_dict['scipy_stats_rvs'].split('(')[0]

#     if dist_name == 'uniform':
#         a = file_dict["value_min"]
#         b = file_dict["value_max"]

#         name_ = 'unif'
#         params = [a, b]
#     elif dist_name == 'norm':
#         a = file_dict["value"]
#         b = file_dict["value_Std"]

#         name_ = 'norm'
#         params = [a, b]
#     elif dist_name == 'truncnorm':
#         if use_dict: 
#             pattern = r"truncnorm\(([^,]+), ([^,]+), loc=([^,]+), scale=([^\)]+)\)"
#             a, b, loc, scale = map(float, re.search(pattern, file_dict["scipy_stats_rvs"]).groups())
#         else: 
#             a, b, loc, scale = fit_truncnorm_from_moments(file_dict["value_min"], 
#                                                           file_dict["value_max"], 
#                                                           file_dict["value"], 
#                                                           file_dict["value_std"])

#         if scipy_format: 
#             params = [loc, scale, a, b]
#         else: 
#             min_val = file_dict["value_min"]
#             max_val = file_dict["value_max"]
#             params = [loc, scale, min_val, max_val]

#         name_ = 'truncnorm'
#     else: 
#         raise ValueError(f"Unsupported distribution: {dist_name}")
    
#     return name_, params