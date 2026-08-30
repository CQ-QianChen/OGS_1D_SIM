"""
train_surrogate.py - CLI entry point for the surrogate box.

Trains a surrogate on the model box's output and registers the trained
engine. Plotting/reporting is a separate box (decision_support_uq) - this
script only trains and saves engine.pkl; nothing here imports matplotlib or
any plotting code.

Usage (from inside surrogate/, same convention as the sampling and model
boxes' .sh scripts):

    python train_surrogate.py --config ./input/surrogate_config_Case1_....yaml \
        --train_size 100 --train_method random --train_seed 21 \
        --val_size 20 --val_method sobol --val_seed 21 \
        --n_init 80 --degree 2 --q_norm 0.5

--config is the only required flag. The split follows one rule, the same in
every box: the YAML says what the STUDY is (case, output_qoi, z_interest,
type, reg_method - change these and it is a different study), while the FLAGS
say what THIS RUN does - which model runs to read (--train_*/--val_*, mirroring
sampling_func's --sample_size/--sampling_method/--seed), how many of their
points to use (--n_init), and which PCE settings to try (--degree/--q_norm).
Any flag left out falls back to whatever the yaml already has.

Two surrogate families are supported, chosen by --type (or surrogate.type in
the yaml): aPCE (polynomial chaos, tuned with --degree/--q_norm) and GPE (a
Gaussian process, tuned with --kernel/--isotropy/--n_restarts/--auto_select).
Both produce an engine with the same interface, so the decision_support_uq box
reads either without changes.

There is ONE config per case holding the fallbacks for both families, since the
family is not what makes a study: the case, QoI and depths are. Training the
same case as PCE and as GP is therefore two runs of one config, and they land in
separate engine_v{N} dirs because type feeds the fingerprint.

Flags never write to the yaml: they are merged onto an in-memory copy of it.
Because the merged values are what get fingerprinted, a flag-driven run lands
in its own engine_v{N}/ and records what it actually ran in that engine's
manifest - the yaml on disk is untouched, and re-running with --config alone
reproduces the yaml's own configuration.
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from surrogate.src.experiment import Experiment
from surrogate.src.runner import train_surrogate


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a surrogate from a surrogate_config_{case}.yaml.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the surrogate_config_{case}.yaml file.",
    )
    parser.add_argument(
        "--training_data",
        type=str,
        default=None,
        help="Training dataset .h5 filename or path (under model_results/). Overrides training_data in the yaml.",
    )
    parser.add_argument(
        "--validation_data",
        type=str,
        default=None,
        help="Validation dataset .h5 filename or path (under model_results/). Overrides validation_data in the yaml.",
    )
    parser.add_argument(
        "--n_init",
        type=int,
        default=None,
        help="Training points actually used, capped from the training file "
             "(e.g. --n_init 400 fits on the first 400 samples). Overrides surrogate.n_init in the yaml.",
    )
    parser.add_argument(
        "--type",
        type=str,
        default=None,
        help="Surrogate family: 'pce', 'gpe', 'gpe_torch', 'pce_gpe'. "
             "Overrides surrogate.type in the yaml.",
    )
    # PCE options
    parser.add_argument(
        "--degree",
        type=int,
        nargs="+",
        default=None,
        help="PCE degree(s) to search, e.g. --degree 2 or --degree 2 3 4. "
             "Overrides surrogate.pce.degree in the yaml.",
    )
    parser.add_argument(
        "--q_norm",
        type=float,
        default=None,
        help="PCE q-norm truncation. Overrides surrogate.pce.q_norm in the yaml.",
    )
    parser.add_argument(
        "--reg_method",
        type=str,
        default=None,
        help="PCE regression method solver (e.g. FastARDExtended, FastARD, OLS).",
    )
    # GP options
    parser.add_argument(
        "--kernel",
        "--kernel_type",
        dest="kernel_type",
        choices=["Matern", "RBF", "RQ"],
        default=None,
        help="GP kernel: Matern | RBF | RQ. Overrides surrogate.gp.kernel_type in the yaml.",
    )
    parser.add_argument(
        "--isotropy",
        type=lambda v: str(v).lower() in ("1", "true", "yes"),
        default=None,
        metavar="BOOL",
        help="GP kernel isotropy: true = one shared length scale, "
             "false = one per parameter (anisotropic). Overrides surrogate.gp.isotropy.",
    )
    parser.add_argument(
        "--n_restarts",
        type=int,
        default=None,
        help="GP hyperparameter-optimiser restarts (higher = more reliable, "
             "linearly slower). Overrides surrogate.gp.n_restarts.",
    )
    parser.add_argument(
        "--auto_select",
        type=lambda v: str(v).lower() in ("1", "true", "yes"),
        default=None,
        metavar="BOOL",
        help="GP: train RBF, Matern AND RQ and keep the best by marginal "
             "likelihood (~3x the training time). Overrides surrogate.gp.auto_select.",
    )
    parser.add_argument(
        "--normalize_x_method",
        type=str,
        default=None,
        help="Input normalization method: 'norm', 'standard', 'none'.",
    )
    parser.add_argument(
        "--dim_red_method",
        type=str,
        default=None,
        help="Dimensionality reduction method: 'no', 'pca'.",
    )
    return parser.parse_args()


def train(exp):
    """Train and save the engine, then register it in the per-case index."""
    engine_dir = exp.resolve_engine_dir()
    print(f"\nEngine directory: {engine_dir.relative_to(exp.workflow_dir)}  "
          f"({exp.run_name})")

    engine = train_surrogate(
        meta_model_opts=exp.build_meta_model_opts(),
        exp_design_opts=None, #exp.build_exp_design_opts(exp.training_path),
        n_init=exp.n_init,
        parameters_path=exp.parameters_path,
        case_dir=exp.case_dir,
        config_path=exp.config_path,
        training_path=exp.training_path,
        validation_path=exp.validation_path,   # None if the experiment has no val set
        output_qoi=exp.output_qoi,
        z_interest=exp.z_interest,
        t_interest=exp.t_interest,
        parallel=exp.surrogate.get("parallel", False),
        transform=exp.surrogate.get("transform"),
        engine_path=exp.engine_path,
        verbose=True,
    )

    # Only now that engine.pkl exists do we record it
    exp.register_engine_dir()
    exp.write_manifest(exp.engine_path, stage="surrogate", extra={
        "kind": "engine",
        "case": exp.case,
        "run_name": exp.run_name,
        "output_qoi": exp.output_qoi,
        "type": exp.surrogate_type,
        "specs": exp.surrogate_specs(),
        "n_nodes": exp.n_nodes,
        "z_interest": exp.z_interest,
        "t_interest": exp.t_interest,
        "n_init": exp.n_init,
        "trained_on": str(exp.training_path),
        "validated_on": (str(exp.validation_path)
                         if exp.validation_path is not None else None),
    })
    exp.write_engine_index()
    print(f"\nSurrogate saved -> {exp.engine_path}")
    return engine


def main():
    args = parse_args()

    exp = Experiment.load(args.config)
    exp.apply_data_overrides(
        training_data=args.training_data,
        validation_data=args.validation_data,
    )
    exp.apply_surrogate_overrides(
        type=args.type,
        n_init=args.n_init,
        degree=args.degree,
        q_norm=args.q_norm,
        reg_method=args.reg_method,
        kernel_type=args.kernel_type,
        isotropy=args.isotropy,
        n_restarts=args.n_restarts,
        auto_select=args.auto_select,
        normalize_x_method=args.normalize_x_method,
        dim_red_method=args.dim_red_method,
    )
    print(exp.describe())

    # Stop early, with a clear message, if the model box has not produced
    # this experiment's training file yet.
    exp.require_training_data()

    train(exp)

    print(f"\nTo plot and validate this engine, point a decision_support_uq "
          f"uq_config's surrogate_file at:\n  {exp.engine_path}")


if __name__ == "__main__":
    main()
