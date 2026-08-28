"""
plot_surrogate.py - CLI entry point for the decision_support_uq box.

Loads an already-trained surrogate (produced separately by the surrogate
box's train_surrogate.py) and produces every diagnostic plot plus an HTML
report. Never imports the surrogate box - everything it needs to know about
how the engine was trained (case, qoi, z_interest, training size) is read
back from the engine's own engine.pkl.manifest.json.

Usage (from inside decision_support_uq/, same convention as the sampling
and model boxes' .sh scripts):

    python plot_surrogate.py --config ./input/uq_config_case1_....yaml \
        --what_to_plot scatter sobol --scatter_t 100000

--config is the only required flag. Same rule as the other boxes: the YAML
says what the study is (which engine, which validation file), the FLAGS say
what this run does (which plots, at which times). Any flag left out falls
back to the yaml, and flags never write to the yaml - they are merged onto an
in-memory copy of it.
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
        help="Which plots to generate, e.g. --what_to_plot scatter sobol, or "
             "--what_to_plot all for every plot. Overrides uq.what_to_plot.",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=None,
        help="Forward-UQ prior sample count. Overrides uq.n_samples in the yaml.",
    )
    parser.add_argument(
        "--scatter_t",
        type=float,
        nargs="+",
        default=None,
        help="Time(s) in years to draw the scatter plot at, e.g. --scatter_t 50000 "
             "or --scatter_t 50000 100000 1000000 for one PNG per time. "
             "Overrides validation.scatter_t.",
    )
    parser.add_argument(
        "--t_start",
        type=float,
        default=None,
        help="Skip time steps before this in metrics. Overrides validation.t_start.",
    )
    return parser.parse_args()


def build_reader(cfg: UQConfig) -> SurrogateReader:
    """Load the engine and wire up everything from_experiment() used to do,
    reading only from the engine's own manifest plus this box's uq_config -
    never from a surrogate_config yaml."""
    reader = SurrogateReader(cfg.surrogate_file)

    # qoi_unit is only known once output_qoi is resolved from the manifest,
    # which __init__ already did - fix it up now rather than guess up front.
    reader.qoi_unit = ("mol/(m²·year)" if "flux" in reader.output_qoi.lower()
                        else "mol/L")

    # The stratigraphy for plot_timeseries comes from the case's own
    # geometry/rock_interface.yaml, resolved from the case name the engine's
    # manifest recorded at training time.
    case = reader.manifest.get("case")
    if case is None:
        raise ValueError(
            f"Engine manifest for {cfg.surrogate_file} has no 'case' field - "
            f"was it trained with the current train_surrogate.py?"
        )
    reader.case_dir = WORKFLOW_DIR / "output" / case
    reader.base_config = {"units": units_from_geometry(reader.case_dir)}

    # This box's plot options - reader.plots is what plot_scatter/plot_timeseries/
    # etc. fall back to when called with no explicit args (see run_all()).
    reader.plots = {
        "z_interest": None,   # None -> all trained depths
        "scatter_t": cfg.scatter_t,
        "dist_z": cfg.dist_z,
        "dist_t": cfg.dist_t,
        "t_start": cfg.t_start,
        "profile_t": cfg.profile_t,
        "gif": cfg.gif,
    }

    # Which model run to validate against is a property of the ENGINE, not of this
    # box: the surrogate box already chose it via --val_*, and records it in the
    # manifest. Prefer that, so an engine is always scored against the same data it
    # was trained to be checked on. The yaml still wins if it names a file, but a
    # disagreement is worth saying out loud - naming a different file here is how an
    # engine ends up scored on points it was trained on (a Sobol validation set is a
    # SUBSET of a larger Sobol training set with the same seed, which scores a
    # perfect R^2 that means nothing).
    # cfg.validation_file is a read-only property, so resolve into a local.
    validation_file = cfg.validation_file
    validated_on = reader.manifest.get("validated_on")
    if validated_on is None and validation_file is None:
        # Engine trained before the manifest recorded its validation run. Nothing
        # to fall back to, so say why rather than silently doing forward UQ.
        print("  note: this engine's manifest does not record a validation run "
              "(trained before that was added).\n"
              "        Set validation.validation_file in the uq config to score it, "
              "or retrain to have it recorded automatically.")
    if validated_on is not None:
        manifest_val = Path(validated_on)
        if validation_file is None:
            if manifest_val.exists():
                validation_file = manifest_val
                print(f"  validation set (from the engine's manifest): {manifest_val.name}")
            else:
                print(f"  note: the engine was validated on {manifest_val.name}, "
                      f"which is missing - falling back to forward UQ.")
        elif validation_file.resolve() != manifest_val.resolve():
            print(f"  WARNING: this engine was validated on {manifest_val.name}, but "
                  f"the uq config names {validation_file.name}.\n"
                  f"           Using the config's file. If it overlaps the training "
                  f"design the metrics will be optimistic.")

    if validation_file is not None and validation_file.exists():
        reader.load_validation(str(validation_file), t_start=cfg.t_start)
    elif cfg.sample_path is not None and cfg.sample_path.exists():
        import numpy as np
        X_sample = np.load(cfg.sample_path)
        reader.y_pred, reader.y_std = reader.evaluate(X_sample)
        reader.X_val, reader.valid_y = X_sample, None
        reader.metrics = reader.pooled_metrics = None
    else:
        reader.forward_uq(n=cfg.n_samples)

    return reader


def main():
    args = parse_args()

    cfg = UQConfig.load(args.config)
    # Resolve --case/--engine to a path BEFORE anything reads surrogate_file.
    # These are user-input errors with actionable messages, so report them
    # plainly rather than dumping a traceback.
    try:
        cfg.select_engine(args.case, args.engine)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"error: {exc}")
    # "all" is a valid what_to_plot, but nargs="+" always hands us a list -
    # unwrap the single-element ["all"] so cfg.what_to_plot keeps its contract.
    what_to_plot = args.what_to_plot
    if what_to_plot == ["all"]:
        what_to_plot = "all"
    # nargs="+" always yields a list; unwrap a single value so scatter_t keeps
    # the same scalar shape the yaml uses when only one time is asked for.
    scatter_t = args.scatter_t
    if isinstance(scatter_t, list) and len(scatter_t) == 1:
        scatter_t = scatter_t[0]
    cfg.apply_overrides(
        uq={"what_to_plot": what_to_plot, "n_samples": args.n_samples},
        validation={"scatter_t": scatter_t, "t_start": args.t_start},
    )
    print(cfg.describe())

    reader = build_reader(cfg)
    out_dir = cfg.surrogate_file.parent   # same engine_v{N}/ dir - plots live next to the engine

    if cfg.what_to_plot == "all":
        report_path = reader.run_all(output_dir=out_dir)
    else:
        plot_methods = {
            "scatter": reader.plot_scatter,
            "timeseries": reader.plot_timeseries,
            "timeseries_grid": reader.plot_timeseries_grid,
            "sobol": reader.plot_sobol,
            "distribution": reader.plot_distribution,
            "depth_profile": reader.plot_depth_profile,
            "depth_profile_gif": reader.plot_depth_profile_gif,
            "surrogate_uncertainty": reader.plot_surrogate_uncertainty,
        }
        if reader.valid_y is not None:
            reader.save_metrics(output_dir=out_dir)
        for name in cfg.what_to_plot:
            method = plot_methods.get(name)
            if method is None:
                print(f"  Unknown plot name in what_to_plot: '{name}' — skipping.")
                continue
            print(f"\nGenerating: {name}...")
            method(output_dir=out_dir)
        report_path = reader.build_report(output_dir=out_dir)

    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
