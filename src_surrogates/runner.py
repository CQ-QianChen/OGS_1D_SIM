"""
runner.py - High-level execution API for training OGS-BVR surrogates.
"""
import joblib
import yaml
import sys
from pathlib import Path
import warnings
import numpy as np

from src_surrogates import prepare_data
# Import adapter from sys.path (since ogs_bvr_adapter.py remains in Surrogate_tests)
try:
    from ogs_bvr_adapter import load_and_extract_data
except ImportError:
    # If run in an environment where Surrogate_tests is not on sys.path, 
    # the calling script is expected to add it.
    load_and_extract_data = None

from bayesvalidrox import (PyLinkForwardModel, ExpDesigns, Engine)

def train_surrogate(
    meta_model_opts,
    exp_design_opts=None,
    parameters_path="inputs/setup_1_parameters.yaml",
    config_path="inputs/config_python_bc.yaml",
    results_folder="Setup1",
    rock_data_dir="../data/rock_data",
    nuclide_data_dir="../data/nuclide_data",
    training_path=None,
    validation_path=None,
    output_qoi="I-129",
    z_interest=None,
    t_interest=None,
    n_init=500,
    sampling_method=None,  # e.g., 'user' or 'sobol' (defaults to 'user' if training_path exists)
    parallel=False,
    cleanup=True,
    verbose=True
):
    """
    High-level API to load data, configure parameter spaces, 
    link the OGS forward model, and train a BayesValidRox surrogate.
    
    Returns:
        Engine: The trained BayesValidRox Engine object.
    """
    parameters_path = Path(parameters_path)
    config_path = Path(config_path)
    results_folder = Path(results_folder)
    
    # Resolve data directories dynamically if they do not exist relative to current working directory
    rock_data_dir = Path(rock_data_dir)
    nuclide_data_dir = Path(nuclide_data_dir)
    if not rock_data_dir.exists():
        inferred_root = parameters_path.resolve()
        for _ in range(5):
            inferred_root = inferred_root.parent
            candidate_rock = inferred_root / "data" / "rock_data"
            candidate_nuclide = inferred_root / "data" / "nuclide_data"
            if candidate_rock.exists():
                rock_data_dir = candidate_rock
                nuclide_data_dir = candidate_nuclide
                break
    
    # 1. Load configuration files
    with open(parameters_path, "r") as f:
        uncertain_parameters = yaml.safe_load(f)
    with open(config_path, "r") as f:
        base_config = yaml.safe_load(f)
        
    # 2. Load training and validation datasets if paths are provided and files exist
    X_train, train_output_at_x, t_values_array = None, None, None
    if training_path is not None: 
        if Path(training_path).exists():
            if load_and_extract_data is None:
                raise ImportError("Could not import ogs_bvr_adapter. Please ensure its directory is in sys.path.")
            X_train, train_output_at_x, param_names, t_values_array = load_and_extract_data(
                training_path, output_qoi, z_interest, t_interest
            )
        else: 
            sys.exit("Training path does not exist. Provide valid input training data or modify sampling_method in exp_design_opts.")
        
    X_val, valid_y = None, None
    if validation_path is not None:
        if Path(validation_path).exists():
            if load_and_extract_data is None:
                raise ImportError("Could not import ogs_bvr_adapter. Please ensure its directory is in sys.path.")
            X_val, valid_y, _, _ = load_and_extract_data(
                validation_path, output_qoi, z_interest, t_interest
            )
        else:
            warnings.warn(
                f"Validation data path {validation_path} does not exist. Running with no validation.",
                UserWarning
            )

    # 3. Setup the Forward Model Link
    model = PyLinkForwardModel()
    model.link_type = "Function"
    model.py_file = "ogs_bvr_adapter"
    model.name = "OGSModel"
    
    # Identify output names dynamically
    if X_train is not None:
        output_names = list(train_output_at_x.keys())
    else:
        output_names = prepare_data.get_output_names(z_interest, t_interest, output_qoi)
        
    param_names = prepare_data.get_param_names(uncertain_parameters)
    model.output.names = output_names
    
    # Pass execution arguments to the adapter
    model.func_args = {
        "quantity_of_interests": [output_qoi],
        "final_config": base_config,
        "uncertain_parameters": uncertain_parameters,
        "param_names": param_names,
        "z_interest": z_interest,
        "t_interest": t_interest,
        "default_qoi": output_qoi,
        "parallel": parallel,
        "cleanup": cleanup
    }

    # 4. Create the Input parameter space (marginal distributions)
    inputs = prepare_data.create_input_space(
        param_names=param_names,
        base_config=base_config,
        rock_data_dir=rock_data_dir,
        nuclide_data_dir=nuclide_data_dir,
        uncertain_parameters=uncertain_parameters
    )
    
    # Bind the inputs to the metamodel options
    if callable(meta_model_opts):
        meta_model_opts = meta_model_opts(inputs)
    else:
        meta_model_opts.input_obj = inputs
    # 5. Create / Resolve Experimental Design
    if callable(exp_design_opts):
        exp_design = exp_design_opts(inputs)
    elif exp_design_opts is not None:
        exp_design = exp_design_opts
        exp_design.input_object = inputs
    else:
        if sampling_method is None:
            sampling_method = 'user' if X_train is not None else 'sobol'
            
        exp_design = ExpDesigns(
            input_object=inputs,
            sampling_method=sampling_method,
            n_init_samples=n_init
        )
        
    if not hasattr(exp_design, 'param_space') or exp_design.param_space is None:
        exp_design.init_param_space()

    # Populate loaded data
    if X_train is not None:
        if hasattr(exp_design, 'n_init_samples') and exp_design.n_init_samples is not None:
            n_init = exp_design.n_init_samples
            
        num_tp = X_train.shape[0]
        if num_tp < n_init:
            warnings.warn(
                f"Number of training points provided ({num_tp}) is smaller than n_init ({n_init}). "
                "Fewer training points will be used.",
                UserWarning
            )
        exp_design.x = X_train[0:n_init, :]
        exp_design.y = {}
        for key in model.output.names:
            exp_design.y[key] = train_output_at_x[key][0:n_init, :]
        exp_design.y['x_values'] = t_values_array

    if X_val is not None:
        exp_design.x_valid = X_val
        exp_design.y_valid = valid_y

    # User message before training
    init_n_samples = getattr(exp_design, 'n_init_samples', n_init)
    n_max_samples = getattr(exp_design, 'n_max_samples', init_n_samples)
    if n_max_samples is None:
        n_max_samples = init_n_samples
    n_itrs = n_max_samples - init_n_samples
    if n_itrs > 0:
        print(f"Sequential training will be done. Number of sequential steps: {n_itrs}")
    else: 
        print(f'Training surrogate with {n_init} points.')

    # 6. Train the Metamodel 
    engine = Engine(meta_model_opts, model, exp_design)
    engine.train_sequential(parallel=parallel, verbose=verbose)

    # 7. Save the trained engine
    output_path = results_folder / 'surrogate_results'
    output_path.mkdir(parents=True, exist_ok=True)
    engine_file = output_path / f"engine_{meta_model_opts.meta_model_type}_{output_qoi}_{n_init}TP.pkl"
    joblib.dump(engine, engine_file)
    
    # TODO: read BVR validation criteria (if given)
    # TODO: create a summary file 

    if verbose:
        print(f"Metamodel engine trained and saved to {engine_file}")
        
    return engine
