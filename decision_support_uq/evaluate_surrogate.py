"""
CLI entry point for surrogate evaluation in decision_support_uq.

Loads a trained surrogate engine, evaluates it for a either a set of provided samples 
or pre-computed samples, for Forward UQ or Validation,
and saves the evaluated outputs (with coordinates and metadata) to HDF5.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from decision_support_uq.src.surrogate_evaluator import SurrogateEvaluator
from decision_support_uq.src.uq_config import UQConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained surrogate engine and save evaluations to HDF5.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the uq_config_<case>.yaml file.",
    )
    parser.add_argument(
        "--case",
        type=int,
        default=None,
        help="Case number as printed by list_engines.py (must be given with --engine).",
    )
    parser.add_argument(
        "--engine",
        type=int,
        default=None,
        help="Engine version within that case (the 'v' number from list_engines.py).",
    )
    parser.add_argument(
        "--output_folder",
        "--version",
        dest="output_folder",
        type=str,
        default=None,
        help="Output evaluation folder name under surrogate_results/<engine>/evaluations/.",
    )
    parser.add_argument(
        "--validation",
        action="store_true",
        default=None,
        help="Run validation evaluation against reference OGS runs.",
    )
    parser.add_argument(
        "--forward_uq",
        action="store_true",
        default=None,
        help="Run predictive forward UQ evaluation.",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=None,
        help="Number of prior samples for Forward UQ.",
    )
    parser.add_argument(
        "--sample_path",
        type=str,
        default=None,
        help="Path to an .h5 or .npy file containing input samples to evaluate.",
    )
    parser.add_argument(
        "--samples_path",
        type=str,
        default=None,
        help="Path to OGS simulation runs .h5 for validation.",
    )
    parser.add_argument(
        "--sobol",
        action="store_true",
        default=None,
        help="Compute Sobol sensitivity indices (PCE engines).",
    )
    parser.add_argument(
        "--no_sobol",
        action="store_true",
        default=None,
        help="Disable Sobol sensitivity computation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = UQConfig.load(args.config)
    try:
        cfg.select_engine(args.case, args.engine)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"error: {exc}")

    validation_override = None
    if args.validation:
        validation_override = True
    elif args.forward_uq:
        validation_override = False

    sobol_override = None
    if args.no_sobol:
        sobol_override = False
    elif args.sobol:
        sobol_override = True

    cfg.apply_overrides(
        output_folder=args.output_folder,
        validation=validation_override,
        n_samples=args.n_samples,
        sample_path=args.sample_path,
        sobol=sobol_override,
    )

    print(cfg.describe())

    evaluator = SurrogateEvaluator(cfg.surrogate_file)

    if cfg.is_validation:
        val_samples = args.samples_path or cfg.validation_samples_path
        source_name = evaluator.evaluate_validation(
            samples_path=val_samples,
            save_metrics=cfg.save_metrics,
        )
        mode_str = "validation"
    else:
        source_name = evaluator.evaluate_forward(
            n_samples=cfg.n_samples,
            sample_path=cfg.sample_path,
            compute_sobol=cfg.compute_sobol,
        )
        mode_str = "forward_uq"

    h5_path, eval_dir = evaluator.save_evaluations(
        mode=mode_str,
        source_name=source_name,
        version=cfg.output_version,
    )

    print("\n" + "=" * 60)
    print("  Evaluation Successfully Completed")
    print("=" * 60)
    print(f"  Evaluation file   : {h5_path}")
    print(f"  Evaluation folder : {eval_dir}")
    print("=" * 60)
    print("\nTo generate plots and HTML reports:")
    print(f"  cd ../decision_support_report")
    print(f"  python plot_report.py --samples {h5_path}")
    print()


if __name__ == "__main__":
    main()
