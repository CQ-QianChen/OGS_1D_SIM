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

from . import prepare_data
from .scaling import fit_scaling, scale_data, descale_data, descale_std
from .validation import validation_error, pooled_validation_error

# Data layer: reads the model box's HDF5 output (replaces the old NPZ adapter).
from .data_io import load_and_extract_data

from .bayesvalidrox import (PyLinkForwardModel, ExpDesigns, Engine)


# ---------------------------------------------------------------------------
# Sequential / active-learning design is DISABLED in this workflow:
#   * running OGS is the model box's job. Calling it from inside the surrogate
#     box would mean importing the model package here, which breaks the
#     isolation the box architecture depends on (and the two boxes pin
#     conflicting versions of ogs/ogstools, so they cannot share one
#     environment anyway).
#   * the loop also raises questions nobody has settled yet - whether new
#     points extend the existing dataset or write a copy, and how that is
#     versioned.
# To re-enable it later, the intended route is UM-Bridge: the model box runs
# as a server, and the surrogate box queries it as a client. Both keep their
# own environments. Until then, provide pre-computed training data from the
# model box.
# ---------------------------------------------------------------------------

def warn_if_sequential_requested(n_init_samples, n_max_samples):
    """Warn (don't crash) when a config asks for more points than it provides.

    A user who sets n_max_samples > n_init_samples is asking for sequential
    design. Rather than silently training on fewer points than requested - which
    looks like it worked - say plainly that the extra points will not be
    generated, and return the number actually used.
    """
    if n_max_samples is None or n_init_samples is None:
        return n_init_samples

    if n_max_samples > n_init_samples:
        warnings.warn(
            f"Sequential design requested (n_init={n_init_samples}, "
            f"n_max={n_max_samples}), but sequential design is DISABLED in this "
            f"workflow: the surrogate box cannot call the OGS model box. "
            f"Training with the {n_init_samples} available points instead. "
            f"To use more points, generate a larger sample set with the sampling "
            f"and model boxes.",
            UserWarning,
            stacklevel=2,
        )
        return n_init_samples

    return n_init_samples


def ogs_forward_model(xx, **kwargs):
    """Forward-model hook BayesValidRox would call during sequential design.

    Never invoked while sequential design is disabled; defined because BVR's
    PyLinkForwardModel expects a target. Raises loudly rather than returning
    nonsense, so a future config that switches sequential design on fails fast
    instead of training on empty results.
    """
    raise NotImplementedError(
        "Sequential design is disabled: the surrogate box does not run OGS. "
        "Provide pre-computed training data from the model box, or re-enable "
        "sequential design via UM-Bridge (see the comment above "
        "warn_if_sequential_requested)."
    )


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


def _check_outputs_vary(outputs, min_varying_fraction=0.05):
    """Raise if a requested output is (near-)constant across the samples.

    Args:
        outputs: {label: array(n_samples, n_timesteps)}.
        min_varying_fraction: an output must vary in at least this fraction of
            its time steps to be trainable.

    Raises:
        ValueError naming the offending outputs, with the likely cause.
    """
    dead = []
    for label, arr in outputs.items():
        a = np.asarray(arr)
        if a.ndim == 1:
            a = a[:, None]
        varying = (a.var(axis=0) > 0).mean() if a.size else 0.0
        if varying <= min_varying_fraction:
            dead.append((label, varying))

    if not dead:
        return

    lines = [
        "These outputs barely vary across the training samples, so a surrogate "
        "cannot be fitted to them:",
    ]
    for label, frac in dead:
        lines.append(f"    {label}: only {frac:.1%} of time steps vary")
    lines += [
        "",
        "The usual cause is a depth pinned by a boundary condition - the source "
        "location is fixed by construction, so changing the parameters does not "
        "move it. Pick depths away from the source, where the response actually "
        "responds to the inputs.",
    ]
    raise ValueError("\n".join(lines))


def train_surrogate(
    meta_model_opts,
    exp_design_opts=None,
    parameters_path="sampling/input/sampling_config.yaml",
    case_dir=None,          # output/{Case}/ - holds rock_data/, geometry/, ...
    config_path=None,       # optional model config; kept for provenance only
    results_folder="output",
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
    results_folder = Path(results_folder)
    if case_dir is None:
        raise ValueError(
            "case_dir is required: pass output/{Case}/, the folder holding "
            "rock_data/, geometry/ and the nuclide_*_data/ folders."
        )
    case_dir = Path(case_dir)

    # 1. Load the sampling config (which parameters are uncertain)
    with open(parameters_path, "r") as f:
        uncertain_parameters = yaml.safe_load(f)
    base_config = None
    if config_path is not None and Path(config_path).exists():
        with open(config_path, "r") as f:
            base_config = yaml.safe_load(f)

    # The config defines the canonical parameter order. Everything downstream -
    # the columns of X and the marginals of the input space - follows it, so the
    # two can never pair a column with the wrong distribution.
    param_names = prepare_data.get_param_names_from_config(uncertain_parameters)

    # 2. Load training and validation datasets if paths are provided and files exist
    X_train, train_output_at_x, t_values_array = None, None, None
    if training_path is not None:
        if Path(training_path).exists():
            X_train, train_output_at_x, _, t_values_array = load_and_extract_data(
                training_path, output_qoi, z_interest, t_interest,
                param_names=param_names
            )
        else:
            sys.exit("Training path does not exist. Provide valid input training data or modify sampling_method in exp_design_opts.")

    # Refuse to train on an output that does not vary across the samples.
    # PCE cannot fit a constant: its leave-one-out error is inf, and BVR then
    # averages those infinities and dies with an opaque
    # "ZeroDivisionError: Weights sum to zero" from inside numpy. The usual cause
    # is a depth pinned by a boundary condition - e.g. the source location, where
    # concentration is fixed no matter what the parameters do - so say that
    # plainly instead.
    if train_output_at_x is not None:
        _check_outputs_vary(train_output_at_x)

    # Fit target scaling/transformation if scaling is requested
    scaling_config = None
    if transform is not None and transform != 'none':
        scaling_config = fit_scaling(train_output_at_x, scale_type=transform)
        if train_output_at_x is not None:
            train_output_at_x = scale_data(train_output_at_x, scaling_config)
        
    X_val, valid_y = None, None
    if validation_path is not None:
        if Path(validation_path).exists():
            X_val, valid_y, _, _ = load_and_extract_data(
                validation_path, output_qoi, z_interest, t_interest,
                param_names=param_names
            )
            if valid_y is not None and scaling_config is not None:
                valid_y = scale_data(valid_y, scaling_config)
        else:
            warnings.warn(
                f"Validation data path {validation_path} does not exist. Running with no validation.",
                UserWarning
            )

    # 3. Setup the Forward Model Link.
    # Sequential design is disabled in this workflow, so the model is never
    # actually called - running OGS belongs to the model box, and importing it
    # here would break box isolation. The link is still declared because BVR's
    # Engine expects one. See ogs_forward_model() / warn_if_sequential_requested()
    # above.
    model = PyLinkForwardModel()
    model.link_type = "Function"
    model.py_file = "runner"
    model.name = "OGSModel"

    # Identify output names dynamically
    if X_train is not None:
        output_names = list(train_output_at_x.keys())
    else:
        output_names = prepare_data.get_output_names(z_interest, t_interest, output_qoi)

    model.output.names = output_names
    model.func_args = {
        "uncertain_parameters": uncertain_parameters,
        "param_names": param_names,
        "z_interest": z_interest,
        "t_interest": t_interest,
        "default_qoi": output_qoi,
    }

    # 4. Create the Input parameter space (marginal distributions), read straight
    # from the case's data folders - no hard-coded layer names.
    inputs = prepare_data.create_input_space(uncertain_parameters, case_dir)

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

    # User message before training. Sequential design is disabled in this
    # workflow: if the config asks for extra points, warn and carry on with what
    # we have rather than silently pretending to do active learning.
    init_n_samples = getattr(exp_design, 'n_init_samples', n_init)
    n_max_samples = getattr(exp_design, 'n_max_samples', init_n_samples)
    if n_max_samples is None:
        n_max_samples = init_n_samples

    warn_if_sequential_requested(init_n_samples, n_max_samples)
    if n_max_samples > init_n_samples:
        exp_design.n_max_samples = init_n_samples   # stop BVR entering the loop

    print(f'Training surrogate with {init_n_samples} points.')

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
    # GP-SPECIFIC fallback: GP metamodels have no `pce_reg_method`; show the kernel.
    _reg_str     = (getattr(engine.meta_model, 'pce_reg_method', '')
                    or str(getattr(engine.meta_model, '_kernel_type', '') or ''))
    method_str   = f"{getattr(engine.meta_model, 'meta_model_type', 'PCE')} / {_reg_str}"
    n_tp         = engine.exp_design.x.shape[0]
    lines        = _build_summary_lines(method_str, n_tp, t_elapsed, val_metrics, engine.out_names, pooled_metrics)
    if verbose:
        print("\n".join(lines))
    summary_path = _get_unique_path(output_path / "training_summary.txt")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if verbose:
        print(f"Metamodel engine trained and saved to {engine_file}")
        
    return engine
