"""
plot_surrogate.py - CLI entry point for the decision_support_uq box.

Loads an already-trained surrogate (produced separately by the surrogate
box's train_surrogate.py) and produces every diagnostic plot plus an HTML
report. Never imports the surrogate box - everything it needs to know about
how the engine was trained (case, qoi, z_interest, training size) is read
back from the engine's own engine.pkl.manifest.json.

Usage (from inside decision_support_uq/, same convention as the sampling
and model boxes' .sh scripts):

    python plot_surrogate.py --config ./uq_configs/uq_config_Case1_....yaml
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

    validation_file = cfg.validation_file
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
