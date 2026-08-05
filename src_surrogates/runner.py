"""
runner.py - High-level execution API for training OGS-BVR surrogates.
"""
import joblib
import yaml
import sys
from pathlib import Path
import warnings
import numpy as np
import time  # ADDED: measure wall-clock training duration

from src_surrogates import prepare_data
from src_surrogates.scaling import fit_scaling, scale_data, descale_data, descale_std
from src_surrogates.validation import validation_error, pooled_validation_error

# Import adapter from sys.path (since ogs_bvr_adapter.py remains in Surrogate_tests)
try:
    from ogs_bvr_adapter import load_and_extract_data
except ImportError:
    # If run in an environment where Surrogate_tests is not on sys.path, 
    # the calling script is expected to add it.
    load_and_extract_data = None

from bayesvalidrox import (PyLinkForwardModel, ExpDesigns, Engine)


# ADDED: returns base_path if it does not exist, else appends _v2, _v3, ... to avoid overwriting
def _get_unique_path(base_path):
    base_path = Path(base_path)
    if not base_path.exists():
        return base_path
    stem = base_path.stem
    suffix = base_path.suffix
    parent = base_path.parent
    counter = 2
    while True:
        candidate = parent / f"{stem}_v{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


# ADDED: builds a list of formatted summary strings from training metadata and optional validation metrics
def _build_summary_lines(method, n_tp, t_elapsed, val_metrics, output_names, pooled_metrics=None):
    lines = [
        f"Method          : {method}",
        f"Training points : {n_tp}",
        f"Training time   : {t_elapsed:.1f} s",
    ]
    if val_metrics is None:
        lines.append("\nNo validation data provided.")
        return lines

    lines.append("\nValidation metrics (mean over observation locations):")
    header = f"{'Output':<20} {'R2':>8} {'RMSE':>12} {'Pearson-R':>12} {'NSE':>8} {'Mean Err':>12} {'Std Err':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for out in output_names:
        if out not in val_metrics.get('r2', {}):
            continue
        r2        = np.nanmean(val_metrics['r2'][out])
        rmse      = np.nanmean(val_metrics['rmse'][out])
        pearson_r = np.nanmean(val_metrics['pearson_r'][out])
        nse       = np.nanmean(val_metrics['nse'][out])
        mean_err  = np.nanmean(val_metrics['mean_error'][out])  # ADDED: nanmean instead of mean — mean_error divides by mean(true) per time step, which is 0 at early steps where concentration hasn't arrived yet, producing nan; nanmean skips those and averages only meaningful time steps
        std_err   = np.nanmean(val_metrics['std_error'][out])   # ADDED: same reason — std_error divides by std(true) per time step, also 0 at early zero-concentration steps
        lines.append(
            f"{out:<20} {r2:>8.4f} {rmse:>12.4e} {pearson_r:>12.4f} {nse:>8.4f} {mean_err:>12.4e} {std_err:>10.4e}"
        )

    # ADDED: pooled (micro-averaged) metrics — sum numerators/denominators across all locations
    # before dividing, instead of averaging per-location ratios. Keeps every location (including
    # near-zero-signal ones) in the result without a single one dominating via a tiny denominator.
    if pooled_metrics is not None:
        lines.append("\nPooled validation metrics (sum-then-divide across observation locations):")
        header2 = f"{'Output':<20} {'R2 (pooled)':>12} {'RMSE (pooled)':>14} {'NRMSE (range)':>14} {'Mean Err':>12} {'Std Err':>10}"
        lines.append(header2)
        lines.append("-" * len(header2))
        for out in output_names:
            if out not in pooled_metrics.get('r2_pooled', {}):
                continue
            r2p     = pooled_metrics['r2_pooled'][out]
            rmsep   = pooled_metrics['rmse_pooled'][out]
            nrmse   = pooled_metrics['nrmse_range'][out]
            me_p    = pooled_metrics['mean_error_pooled'][out]
            se_p    = pooled_metrics['std_error_pooled'][out]
            lines.append(
                f"{out:<20} {r2p:>12.4f} {rmsep:>14.4e} {nrmse:>14.4%} {me_p:>12.4e} {se_p:>10.4e}"
            )
    return lines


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
    verbose=True,
    transform=None,
    engine_path=None,  # ADDED: exact save path chosen by the caller (Experiment.engine_path).
                       # When given, the runner saves the engine here instead of building its
                       # own descriptive folder/file name — one source of truth for naming.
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
        
    # Fit target scaling/transformation if scaling is requested
    scaling_config = None
    if transform is not None and transform != 'none':
        scaling_config = fit_scaling(train_output_at_x, scale_type=transform)
        if train_output_at_x is not None:
            train_output_at_x = scale_data(train_output_at_x, scaling_config)
        
    X_val, valid_y = None, None
    if validation_path is not None:
        if Path(validation_path).exists():
            if load_and_extract_data is None:
                raise ImportError("Could not import ogs_bvr_adapter. Please ensure its directory is in sys.path.")
            X_val, valid_y, _, _ = load_and_extract_data(
                validation_path, output_qoi, z_interest, t_interest
            )
            if valid_y is not None and scaling_config is not None:
                valid_y = scale_data(valid_y, scaling_config)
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
        "cleanup": cleanup,
        "transform_config": scaling_config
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
    engine.scaling_config = scaling_config
    t_start = time.time()  # ADDED: start training timer
    engine.train_sequential(parallel=parallel, verbose=verbose)
    t_elapsed = time.time() - t_start  # ADDED: compute elapsed training time

    # 7. Save the trained engine
    if engine_path is not None:
        # Caller (Experiment) decides the exact path — short engine_v{N}/engine.pkl.
        # The runner no longer invents a descriptive folder/file name.
        engine_file = Path(engine_path)
        output_path = engine_file.parent
    else:
        # Legacy fallback for standalone callers: build a descriptive path here.
        reg_method   = getattr(meta_model_opts, 'pce_reg_method', '')
        n_nodes      = len(engine.out_names)
        run_name     = f"{meta_model_opts.meta_model_type}{'_' + reg_method if reg_method else ''}_{output_qoi}_{n_nodes}N_{n_init}TP"
        output_path  = results_folder / 'surrogate_results' / run_name
        engine_file  = output_path / f"engine_{run_name}.pkl"
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(engine, engine_file)

    # ADDED: evaluate surrogate on validation data and compute metrics (only when validation_path was given)
    val_metrics = None
    if X_val is not None:
        y_pred, y_std = engine.eval_metamodel(X_val)
        # De-scale data if scaling is active
        if scaling_config is not None:
            y_pred_phys = descale_data(y_pred, scaling_config)
            y_std_phys = descale_std(y_std, scaling_config)
            valid_y_phys = descale_data(valid_y, scaling_config)
        else:
            y_pred_phys = y_pred
            y_std_phys = y_std
            valid_y_phys = valid_y
        # Compute metrics
        val_metrics = validation_error(true_y=valid_y_phys, sim_y=y_pred_phys, sim_std=y_std_phys, std_metrics=True)
        # ADDED: pooled (sum-then-divide) metrics — see pooled_validation_error() docstring
        pooled_metrics = pooled_validation_error(true_y=valid_y_phys, sim_y=y_pred_phys)
    else:
        pooled_metrics = None

    # ADDED: build, print, and save structured training summary; _get_unique_path prevents overwriting
    method_str   = f"{getattr(engine.meta_model, 'meta_model_type', 'PCE')} / {getattr(engine.meta_model, 'pce_reg_method', '')}"
    n_tp         = engine.exp_design.x.shape[0]
    lines        = _build_summary_lines(method_str, n_tp, t_elapsed, val_metrics, engine.out_names, pooled_metrics)
    if verbose:
        print("\n".join(lines))
    summary_path = _get_unique_path(output_path / "training_summary.txt")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if verbose:
        print(f"Metamodel engine trained and saved to {engine_file}")
        
    return engine
