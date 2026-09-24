"""
plot_surrogate.py - CLI entry point for the decision_support_uq box.

Loads an already-trained surrogate (produced separately by the surrogate
box's train_surrogate.py) and produces diagnostic plots and HTML reports
for both Forward UQ (predictive uncertainty) and Validation (against OGS).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # no display on the compute nodes

sys.path.append(str(Path(__file__).resolve().parent.parent))

from decision_support_uq.src.reader import SurrogateReader
from decision_support_uq.src.plots import units_from_geometry
from decision_support_uq.src.uq_config import UQConfig, BOX_DIR

WORKFLOW_DIR = BOX_DIR.parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot and validate a trained surrogate from a uq_config_{case}.yaml.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the uq_config_{case}.yaml file.",
    )
    parser.add_argument(
        "--case",
        type=int,
        default=None,
        help="Case number to plot, as printed by list_engines.py. Must be given "
             "with --engine; together they override surrogate_file in the yaml.",
    )
    parser.add_argument(
        "--engine",
        type=int,
        default=None,
        help="Engine version within that case (the 'v' number from "
             "list_engines.py), e.g. --case 1 --engine 2.",
    )
    parser.add_argument(
        "--what_to_plot",
        nargs="+",
        default=None,
        help="Which plots to generate, e.g. --what_to_plot timeseries sobol, or "
             "--what_to_plot all for every plot.",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=None,
        help="Forward-UQ prior sample count. Overrides forward_uq.n_samples in the yaml.",
    )
    parser.add_argument(
        "--scatter_t",
        type=float,
        nargs="+",
        default=None,
        help="Time(s) in years to draw the scatter plot at.",
    )
    parser.add_argument(
        "--t_start",
        type=float,
        default=None,
        help="Skip time steps before this in metrics.",
    )
    parser.add_argument(
        "--z_interest",
        nargs="+",
        default=None,
        help="Depths or boundaries to plot (overrides general.z_interest).",
    )
    parser.add_argument(
        "--t_interest",
        type=float,
        nargs="+",
        default=None,
        help="Time snapshots in years to plot (overrides general.t_interest).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Regulatory threshold value for breakthrough plots (overrides general.threshold).",
    )
    parser.add_argument(
        "--no_validation",
        action="store_true",
        default=False,
        help="Disable validation mode even if configured in yaml.",
    )
    parser.add_argument(
        "--forward_uq_only",
        action="store_true",
        default=False,
        help="Run only forward UQ (predictive uncertainty).",
    )
    parser.add_argument(
        "--validation_only",
        action="store_true",
        default=False,
        help="Run only validation against reference OGS data.",
    )
    parser.add_argument(
        "--widescreen",
        action="store_true",
        default=False,
        help="Use widescreen layout instead of default paper size.",
    )
    return parser.parse_args()


def build_reader(cfg: UQConfig, widescreen: bool = False) -> SurrogateReader:
    """Load the engine and wire up metadata from the engine's manifest and uq_config."""
    paper_mode = False if widescreen else cfg.paper_mode
    reader = SurrogateReader(cfg.surrogate_file, unit_factor=cfg.conversion_factor, paper_mode=paper_mode)

    reader.qoi_unit = cfg.qoi_unit or (
        "mol/(m²·year)" if "flux" in reader.output_qoi.lower() else "mol/L"
    )

    case = reader.manifest.get("case")
    if case is None:
        raise ValueError(
            f"Engine manifest for {cfg.surrogate_file} has no 'case' field - "
            f"was it trained with the current train_surrogate.py?"
        )
    reader.case_dir = WORKFLOW_DIR / "output" / case
    reader.base_config = {"units": units_from_geometry(reader.case_dir)}

    reader.plots = {
        "z_interest": cfg.z_interest,
        "t_interest": cfg.t_interest,
        "threshold": cfg.threshold,
        "t_start": cfg.t_start,
        "gif": cfg.gif,
        "sobol": cfg.sobol_opts,
        "plot_format": cfg.plot_format,
        "dpi": cfg.dpi,
        "unit_factor": cfg.conversion_factor,
        "paper_mode": paper_mode,
    }

    return reader


def resolve_validation_file(cfg: UQConfig, reader: SurrogateReader) -> Path | None:
    """Find the validation dataset to use (config file, or engine manifest)."""
    validation_file = cfg.validation_file
    validated_on = reader.manifest.get("validated_on")

    if validated_on is None and validation_file is None:
        print("  note: this engine's manifest does not record a validation run.\n"
              "        Set validation.validation_file in the uq config to score it.")
        return None

    if validated_on is not None:
        manifest_val = Path(validated_on)
        if validation_file is None:
            if manifest_val.exists():
                validation_file = manifest_val
                print(f"  validation set (from the engine's manifest): {manifest_val.name}")
            else:
                print(f"  note: the engine was validated on {manifest_val.name}, which is missing.")
                return None
        elif validation_file.resolve() != manifest_val.resolve():
            print(f"  WARNING: this engine was validated on {manifest_val.name}, but "
                  f"the uq config names {validation_file.name}.\n"
                  f"           Using the config's file.")

    if validation_file is not None and validation_file.exists():
        return validation_file
    return None


def run_forward_uq_plots(reader: SurrogateReader, cfg: UQConfig, plots_to_run, out_dir: Path):
    """Generate predictive forward UQ plots."""
    if plots_to_run == "all" or plots_to_run == ["all"]:
        plots_to_run = [
            "timeseries",
            "timeseries_grid",
            "profile",
            "sobol_ranking",
            "sobol",
            "distribution",
            "surrogate_uncertainty",
        ]

    for p in plots_to_run:
        p_name = p.lower()
        if p_name in ("timeseries",):
            print(f"\nGenerating forwardUQ_{p_name}...")
            reader.plot_timeseries(output_dir=out_dir, mode="forwardUQ", threshold=cfg.threshold)
        elif p_name in ("timeseries_grid",):
            print(f"\nGenerating forwardUQ_{p_name}...")
            reader.plot_timeseries_grid(output_dir=out_dir, mode="forwardUQ", threshold=cfg.threshold)
        elif p_name in ("profile", "depth_profile"):
            print(f"\nGenerating forwardUQ_profile...")
            reader.plot_depth_profile(output_dir=out_dir, mode="forwardUQ")
        elif p_name in ("profile_grid", "depth_profile_grid", "profile_evolution"):
            print(f"\nGenerating forwardUQ_profile_evolution...")
            reader.plot_profile_evolution(output_dir=out_dir, mode="forwardUQ")
        elif p_name in ("sobol_ranking",):
            print(f"\nGenerating sensitivity_sobol_ranking...")
            reader.plot_sobol_ranking(
                output_dir=out_dir,
                mode="sensitivity",
                min_sensitivity=cfg.sobol_opts.get("min_sensitivity", 0.01),
                t_interest=cfg.t_interest,
            )
        elif p_name in ("sobol", "sobol_timeseries", "sobol_heatmap"):
            print(f"\nGenerating sensitivity_sobol...")
            reader.plot_sobol(
                output_dir=out_dir,
                mode="sensitivity",
                min_sensitivity=cfg.sobol_opts.get("min_sensitivity", 0.01),
                t_interest=cfg.t_interest,
            )
        elif p_name in ("distribution",):
            print(f"\nGenerating forwardUQ_distribution...")
            reader.plot_distribution(output_dir=out_dir, mode="forwardUQ")
        elif p_name in ("surrogate_uncertainty",):
            print(f"\nGenerating surrogate_uncertainty...")
            reader.plot_surrogate_uncertainty(output_dir=out_dir)
        elif p_name in ("depth_profile_gif", "gif"):
            print(f"\nGenerating depth_profile_gif...")
            reader.plot_depth_profile_gif(output_dir=out_dir)
        elif p_name in ("scatter",):
            print(f"  Note: scatter plot requires validation data — skipped in forward UQ.")
        else:
            print(f"  Unknown plot name in forward_uq: '{p}' — skipping.")


def run_validation_plots(reader: SurrogateReader, cfg: UQConfig, plots_to_run, out_dir: Path):
    """Generate validation plots with OGS reference overlay."""
    if plots_to_run == "all" or plots_to_run == ["all"]:
        plots_to_run = [
            "scatter",
            "timeseries",
            "timeseries_grid",
            "profile",
            "distribution",
        ]

    for p in plots_to_run:
        p_name = p.lower()
        if p_name in ("scatter",):
            print(f"\nGenerating validation_scatter...")
            reader.plot_scatter(output_dir=out_dir, mode="validation")
        elif p_name in ("timeseries",):
            print(f"\nGenerating validation_{p_name}...")
            reader.plot_timeseries(output_dir=out_dir, mode="validation", threshold=cfg.threshold)
        elif p_name in ("timeseries_grid",):
            print(f"\nGenerating validation_{p_name}...")
            reader.plot_timeseries_grid(output_dir=out_dir, mode="validation", threshold=cfg.threshold)
        elif p_name in ("profile", "depth_profile"):
            print(f"\nGenerating validation_profile...")
            reader.plot_depth_profile(output_dir=out_dir, mode="validation")
        elif p_name in ("profile_grid", "depth_profile_grid", "profile_evolution"):
            print(f"\nGenerating validation_profile_evolution...")
            reader.plot_profile_evolution(output_dir=out_dir, mode="validation")
        elif p_name in ("distribution",):
            print(f"\nGenerating validation_distribution...")
            reader.plot_distribution(output_dir=out_dir, mode="validation")
        elif p_name in ("sobol", "sobol_ranking", "sobol_timeseries", "surrogate_uncertainty"):
            print(f"  Note: '{p}' is a forward UQ / sensitivity plot — run under forward_uq.")
        else:
            print(f"  Unknown plot name in validation: '{p}' — skipping.")


def main():
    args = parse_args()

    cfg = UQConfig.load(args.config)
    try:
        cfg.select_engine(args.case, args.engine)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"error: {exc}")

    what_to_plot = args.what_to_plot
    if what_to_plot == ["all"]:
        what_to_plot = "all"

    scatter_t = args.scatter_t
    if isinstance(scatter_t, list) and len(scatter_t) == 1:
        scatter_t = scatter_t[0]

    cfg.apply_overrides(
        general={
            "z_interest": args.z_interest,
            "t_interest": args.t_interest,
            "threshold": args.threshold,
            "t_start": args.t_start,
        },
        forward_uq={
            "what_to_plot": what_to_plot if args.forward_uq_only else None,
            "n_samples": args.n_samples,
        },
        validation={
            "what_to_plot": what_to_plot if args.validation_only else None,
            "scatter_t": scatter_t,
            "t_start": args.t_start,
        },
    )
    print(cfg.describe())

    reader = build_reader(cfg, widescreen=args.widescreen)
    out_dir = cfg.surrogate_file.parent

    run_forward = cfg.forward_uq_enabled and not args.validation_only
    run_val = cfg.validation_enabled and not (args.no_validation or args.forward_uq_only)

    if not run_forward and not run_val:
        print("\nBoth forward UQ and validation are disabled. Nothing to plot.")
        return

    val_file = resolve_validation_file(cfg, reader) if run_val else None

    # 1. Forward UQ (predictive uncertainty)
    if run_forward:
        print("\n" + "=" * 60)
        print(f"  Executing Forward UQ ({cfg.n_samples} prior samples)")
        print("=" * 60)
        if val_file is not None:
            # Pre-load validation reference so forward UQ profile can display OGS reference
            reader.load_validation(str(val_file), t_start=cfg.t_start)

        if cfg.sample_path is not None and cfg.sample_path.exists():
            import numpy as np
            print(f"Loading pre-drawn samples from: {cfg.sample_path}")
            X_sample = np.load(cfg.sample_path)
            reader.y_pred, reader.y_std = reader.evaluate(X_sample)
            reader.X_val = X_sample
            if val_file is None:
                reader.valid_y = None
            reader.metrics = None
        else:
            reader.forward_uq(n=cfg.n_samples, preserve_validation=(val_file is not None))

        fwd_plots = what_to_plot or cfg.forward_uq_what_to_plot
        run_forward_uq_plots(reader, cfg, fwd_plots, out_dir)

    # 2. Validation (against reference OGS dataset)
    if run_val:
        if val_file is None:
            print("\nValidation is enabled, but no valid validation file could be found — skipping validation.")
        else:
            print("\n" + "=" * 60)
            print(f"  Executing Validation against: {val_file.name}")
            print("=" * 60)
            reader.load_validation(str(val_file), t_start=cfg.t_start)
            if cfg.save_metrics:
                reader.save_metrics(output_dir=out_dir)

            val_plots = what_to_plot or cfg.validation_what_to_plot
            run_validation_plots(reader, cfg, val_plots, out_dir)

    # 3. HTML Report
    print("\nBuilding HTML report...")
    report_path = reader.build_report(output_dir=out_dir)
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
