"""
Trains a surrogate on the model box's output and saves it.

This is the script the .sh files in input/ run. Plotting and reporting happen
in decision_support_uq; nothing here imports matplotlib.

    python train_surrogate.py --config ./input/surrogate_config_Case1.yaml \
        --training_data train.h5 --validation_data val.h5 --n_init 400 --type pce

The yaml says what the study is: case, output_qoi, z_interest and the surrogate
options. Flags change those for one run only and never write back to the yaml.
Types are pce, gpe, gpe_torch and pce_gpe; all are saved the same way, so
decision_support_uq reads any of them. Settings feed the fingerprint, so each
different configuration gets its own engine_v{N}/ folder.
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src_surrogates.experiment import Experiment
from src_surrogates.runner import train_surrogate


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
        exp_design_opts=None,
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
        qoi_floor=exp.qoi_floor,
        z_range=exp.z_range,
        z_min_variance=exp.z_min_variance,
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
        # In range mode n_nodes is unknown until the data is read, so record
        # what the engine actually ended up with.
        "n_nodes": (exp.n_nodes if exp.n_nodes is not None
                    else len(engine.out_names)),
        "z_resolved": list(engine.out_names),
        "qoi_floor": exp.qoi_floor,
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
