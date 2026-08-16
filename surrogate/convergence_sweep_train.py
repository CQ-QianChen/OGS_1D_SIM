"""
convergence_sweep_train.py -

Trains several surrogates for the SAME setup/QoI/PCE-options, varying only the
number of training points (TP), so convergence_sweep_plot.py can show how the
validation metrics change as TP grows. This is a standalone diagnostic tool,
deliberately outside the experiments/*.yaml + experiment.py pipeline: it does
not touch any yaml, does not register engines in engines.json, and does not
run any new OGS simulations.

How the TP values are obtained
-------------------------------
Running OGS for a new sample size is expensive, so this script never does
that. Instead it takes the LARGEST already-simulated samples_*.npz for the
chosen setup (the one stage 1 / run_sampling.py already produced) and takes
the first N rows for each requested TP — a straightforward sub-design of the
same sobol/random sequence. This is a size sweep on one fixed sample set, not
independent designs per size; that is enough to see whether/where the
surrogate has converged, at zero extra simulation cost.

Two ways to point this at a config
------------------------------------
Option A (USE_EXPERIMENT_YAML = True): reuse an experiments/*.yaml, same as
the normal pipeline — parameters_path, config_path, z_interest, output_qoi,
PCE options and sample-set paths are all read from it.

Option B (USE_EXPERIMENT_YAML = False): some engines (e.g. Setup1/engine_v3)
predate the yaml system and were trained by calling train_surrogate()
directly with hand-picked arguments. For those, fill in MANUAL_CONFIG with
the same settings (visible in the engine's training_summary.txt / the
per-setup engines.json registry) instead of pointing at a yaml.

Output layout
--------------
Each engine is trained via the normal src_surrogates.train_surrogate() API
(so it gets a training_summary.txt with both the macro and pooled validation
tables, same as any other engine) and saved under:

    <surrogate_setup_dir>/convergence_sweep/<run_name>/tp_<N>/engine.pkl

separate from the surrogate_results/engine_v{N}/ tree, so sweep runs never
collide with or bump the version numbers of "real" engines.

Usage
-----
Edit the USER CONFIGURATION block below, then run:

    python convergence_sweep_train.py
"""
# %% 1. Setup Environment Paths and Imports
import sys
from pathlib import Path

if '__file__' in globals():
    script_dir = Path(__file__).resolve().parent
else:
    script_dir = Path.cwd()

for path in [str(script_dir), str(script_dir.parent)]:
    if path not in sys.path:
        sys.path.append(path)

import numpy as np

from surrogate.src.runner import train_surrogate

# %% 2. USER CONFIGURATION ---------------------------------------------------
USE_EXPERIMENT_YAML = False               # True -> Option A, False -> Option B (see docstring)

EXPERIMENT = "setup4_n1000.yaml"          # only used if USE_EXPERIMENT_YAML is True

MANUAL_CONFIG = {
    # Same setup/QoI/PCE options as Setup1/surrogate_results/engine_v3
    # (engines.json version 3: aPCE_FastARDExtended_I-129_12N_2000TP_q05d4,
    # trained without a yaml), but narrowed to a single depth node so the
    # sweep tracks one output's convergence instead of averaging over 12.
    "setup": 1,
    "output_qoi": "I-129",
    "z_interest": [-225.0],
    "t_interest": None,
    "reg_method": "FastARDExtended",
    "q_norm": 0.5,
    "degree": [4],
    "transform": None,
    "training_npz": "Setup1/model_results/samples_2000_seed21_sobol.npz",
    "validation_npz": "Setup1/model_results/samples_500_seed21_random.npz",
}

TP_VALUES = [100, 300, 500, 700, 900, 1100, 1300, 1500, 1700, 1900, 2000]
                                           # training-point sizes to sweep over
PARALLEL = False                          # forwarded to train_surrogate() — sequential is
                                           # slower but avoids a joblib/loky hang observed
                                           # with parallel=True on larger TP steps

# -----------------------------------------------------------------------------


def _count_rows(npz_path):
    """Find the sample-size N by walking the 'inputs' dict for the first
    array/list leaf and taking its length — every leaf under 'inputs' has
    length N (one entry per sample), regardless of nesting depth/format."""
    data = np.load(npz_path, allow_pickle=True)
    inputs_dict = data['inputs'].item()

    def _first_len(node):
        if isinstance(node, dict):
            for v in node.values():
                n = _first_len(v)
                if n is not None:
                    return n
            return None
        if isinstance(node, (list, np.ndarray)):
            arr = np.asarray(node)
            return arr.shape[0] if arr.ndim >= 1 else None
        return None

    n = _first_len(inputs_dict)
    if n is None:
        raise ValueError(f"Could not determine sample count from {npz_path}")
    return n


def _subsample_npz(src_path, n, dst_path, expected_n):
    """Write a copy of src_path's 'inputs'/'outputs' dicts, keeping only the
    first n samples along the sample axis. Any leaf (list/ndarray) whose
    length equals expected_n is treated as "one value per sample" and sliced
    to its first n entries; everything else (scalars, per-layer sub-dicts,
    shorter axes such as per-time-step grids) is copied unchanged. This makes
    the slicer format-agnostic across setups without hardcoding key names."""

    def _slice(node):
        if isinstance(node, dict):
            return {k: _slice(v) for k, v in node.items()}
        if isinstance(node, (list, np.ndarray)):
            arr = np.asarray(node, dtype=object) if isinstance(node, list) and node and isinstance(node[0], (list, np.ndarray)) else np.asarray(node)
            if arr.ndim >= 1 and arr.shape[0] == expected_n:
                sliced = arr[:n]
                return sliced.tolist() if isinstance(node, list) else sliced
            return node
        return node

    data = np.load(src_path, allow_pickle=True)
    inputs_sliced = _slice(data['inputs'].item())
    outputs_sliced = _slice(data['outputs'].item())
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst_path, inputs=inputs_sliced, outputs=outputs_sliced)


# %% 3. Resolve config (yaml or manual) into one common set of variables -----
if USE_EXPERIMENT_YAML:
    from surrogate.src.experiment import Experiment
    exp = Experiment.load(EXPERIMENT)
    print(exp.describe())
    exp.require_training_data()

    source_path = exp.training_path
    validation_path = exp.validation_path
    parameters_path = exp.parameters_path
    config_path = exp.config_path
    output_qoi = exp.output_qoi
    z_interest = exp.z_interest
    t_interest = exp.t_interest
    transform = exp.transform
    surrogate_setup_dir = exp.surrogate_setup_dir
    run_name = exp.run_name

    def _meta_model_opts_factory():
        return exp.build_meta_model_opts()
else:
    setup = MANUAL_CONFIG["setup"]
    source_path = script_dir / MANUAL_CONFIG["training_npz"]
    validation_path = script_dir / MANUAL_CONFIG["validation_npz"] if MANUAL_CONFIG.get("validation_npz") else None
    parameters_path = script_dir / "inputs" / f"setup_{setup}_parameters.yaml"
    config_path = script_dir / "inputs" / "config_python_bc.yaml"
    output_qoi = MANUAL_CONFIG["output_qoi"]
    z_interest = MANUAL_CONFIG["z_interest"]
    t_interest = MANUAL_CONFIG.get("t_interest")
    transform = MANUAL_CONFIG.get("transform")
    surrogate_setup_dir = script_dir / f"Setup{setup}"
    reg_method = MANUAL_CONFIG["reg_method"]
    q_norm = MANUAL_CONFIG["q_norm"]
    degree = MANUAL_CONFIG["degree"]
    run_name = f"aPCE_{reg_method}_{output_qoi}_{len(z_interest)}N_q{str(q_norm).replace('.', '')}d{'-'.join(str(d) for d in degree)}"

    def _meta_model_opts_factory():
        from surrogate.src.bayesvalidrox import PCE
        return lambda inputs: PCE(
            input_obj=inputs,
            meta_model_type="aPCE",
            pce_reg_method=reg_method,
            pce_q_norm=q_norm,
            pce_deg=degree,
        )

    print(f"Manual config: setup={setup}  output_qoi={output_qoi}  "
          f"n_nodes={len(z_interest)}  reg_method={reg_method}  degree={degree}")

print(f"\nSource sample set (largest available design): {source_path}")

max_tp = _count_rows(source_path)
print(f"Source design has {max_tp} samples.")
bad = [n for n in TP_VALUES if n > max_tp]
if bad:
    raise ValueError(
        f"TP_VALUES {bad} exceed the source design size ({max_tp}). "
        f"Either lower them or point at a larger sample set."
    )

sweep_root = surrogate_setup_dir / "convergence_sweep" / run_name
sweep_root.mkdir(parents=True, exist_ok=True)
print(f"Sweep engines will be saved under: {sweep_root}")

results = []
for n in TP_VALUES:
    tp_dir = sweep_root / f"tp_{n}"
    tp_dir.mkdir(parents=True, exist_ok=True)
    npz_path = tp_dir / "train_subset.npz"
    if not npz_path.exists():
        _subsample_npz(source_path, n, npz_path, expected_n=max_tp)

    engine_path = tp_dir / "engine.pkl"
    if engine_path.exists() and (tp_dir / "training_summary.txt").exists():
        print(f"SKIP (already trained): TP={n}  ->  {engine_path}")
        results.append((n, engine_path))
        continue
    print(f"\n{'=' * 70}\nTraining TP = {n}  ->  {engine_path}\n{'=' * 70}")

    # NOTE: deliberately building ExpDesigns by hand here (not via
    # exp.build_exp_design_opts(), which always sets n_init_samples to the
    # yaml's fixed TP regardless of the training_path passed in). Since each
    # sweep step has its own (smaller) sample count n, n_init_samples must
    # match n exactly; otherwise the engine thinks the design is incomplete
    # and launches sequential/active-learning OGS runs to "fill in" the gap
    # (which is what happened on the first attempt of this script — it tried
    # to run real OGS simulations mid-sweep).
    from surrogate.src.bayesvalidrox import ExpDesigns
    exp_design_opts = lambda inputs, _n=n: ExpDesigns(
        input_object=inputs, sampling_method="user", n_init_samples=_n, n_max_samples=_n,
    )
    engine = train_surrogate(
        meta_model_opts=_meta_model_opts_factory(),
        exp_design_opts=exp_design_opts,
        parameters_path=parameters_path,
        config_path=config_path,
        results_folder=tp_dir,
        training_path=npz_path,
        validation_path=validation_path,
        output_qoi=output_qoi,
        z_interest=z_interest,
        t_interest=t_interest,
        parallel=PARALLEL,
        verbose=True,
        transform=transform,
        engine_path=engine_path,
    )
    results.append((n, engine_path))

print(f"\n{'=' * 70}")
print(f"Sweep complete — {len(results)} engines trained under {sweep_root}")
for n, p in results:
    print(f"  TP={n:>5}  ->  {p}")
print("\nNext: run convergence_sweep_plot.py with SWEEP_DIRS pointed at the folder above.")
