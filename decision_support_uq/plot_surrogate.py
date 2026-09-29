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
        "--yscale",
        type=str,
        default=None,
        choices=["linear", "log", "symlog"],
        help="Scale for breakthrough y-axis: 'linear', 'log', or 'symlog'.",
    )
    parser.add_argument(
        "--linthresh",
        type=float,
        default=None,
        help="Linear threshold near zero for symlog y-scale (smaller than min non-zero data).",
    )
    parser.add_argument(
        "--xscale",
        type=str,
        default=None,
        choices=["linear", "log", "symlog"],
        help="Scale for time (x-axis): 'linear', 'log', or 'symlog'.",
    )
    parser.add_argument(
        "--xlinthresh",
        type=float,
        default=None,
        help="Linear threshold near zero for time x-axis symlog scale.",
    )
    parser.add_argument(
        "--map_comparison",
        action="store_true",
        default=False,
        help="Draw the Germany map with one panel per site. Requires a "
             "'sites:' block in the yaml (see uq_config_Case3_comparison.yaml).",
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
    parser.add_argument(
        "--save_evaluations",
        action="store_true",
        default=False,
        help="Save surrogate evaluations (inputs, outputs, coordinates) as an .h5 file in a dedicated subfolder.",
    )
    parser.add_argument(
        "--sample_path",
        type=str,
        default=None,
        help="Path to an .h5 or .npy file containing input samples to evaluate, or pre-computed evaluations with outputs to plot directly.",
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
        "yscale": cfg.yscale,
        "linthresh": cfg.linthresh,
        "xscale": cfg.xscale,
        "xlinthresh": cfg.xlinthresh,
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


# ---- map comparison (several engines, one panel each) --------------------- #

# plot types allowed as map panels
MAP_PANEL_PLOTS = {
    "map_panel":             lambda r, c, d, m: r.plot_map_panel(
        output_dir=d, mode=m, threshold=c.threshold,
        show_stratigraphy=c.map_show_stratigraphy,
        dpi=c.map_panel_dpi, formats=c.plot_format,
        yscale=c.yscale, linthresh=c.linthresh,
        xscale=c.xscale, xlinthresh=c.xlinthresh),
    "timeseries":            lambda r, c, d, m: r.plot_timeseries(
        output_dir=d, mode=m, threshold=c.threshold,
        yscale=c.yscale, linthresh=c.linthresh,
        xscale=c.xscale, xlinthresh=c.xlinthresh),
    "timeseries_grid":       lambda r, c, d, m: r.plot_timeseries_grid(
        output_dir=d, mode=m, threshold=c.threshold,
        yscale=c.yscale, linthresh=c.linthresh,
        xscale=c.xscale, xlinthresh=c.xlinthresh),
    "distribution":          lambda r, c, d, m: r.plot_distribution(
        output_dir=d, mode=m),
    "depth_profile":         lambda r, c, d, m: r.plot_depth_profile(
        output_dir=d, mode=m),
    "profile":               lambda r, c, d, m: r.plot_depth_profile(
        output_dir=d, mode=m),
    "profile_evolution":     lambda r, c, d, m: r.plot_profile_evolution(
        output_dir=d, mode=m,
        xscale=c.xscale, xlinthresh=c.xlinthresh),
    "profile_grid":          lambda r, c, d, m: r.plot_profile_evolution(
        output_dir=d, mode=m,
        xscale=c.xscale, xlinthresh=c.xlinthresh),
    "surrogate_uncertainty": lambda r, c, d, m: r.plot_surrogate_uncertainty(
        output_dir=d,
        xscale=c.xscale, xlinthresh=c.xlinthresh),
    "sobol_ranking":         lambda r, c, d, m: r.plot_sobol_ranking(
        output_dir=d, mode="sensitivity",
        min_sensitivity=c.sobol_opts.get("min_sensitivity", 0.01)),
    "sobol":                 lambda r, c, d, m: r.plot_sobol(
        output_dir=d, mode="sensitivity",
        min_sensitivity=c.sobol_opts.get("min_sensitivity", 0.01)),
    "scatter":               lambda r, c, d, m: r.plot_scatter(
        output_dir=d, mode="validation"),
}


def _scale_reader(reader, factor):
    """Scale predictions and reference data by a site's unit factor."""
    for attr in ("y_pred", "y_std", "valid_y"):
        data = getattr(reader, attr, None)
        if isinstance(data, dict):
            setattr(reader, attr, {k: v * factor for k, v in data.items()})


def _site_config(cfg: UQConfig, site) -> UQConfig:
    """Copy of cfg pointing at one site's engine (other settings shared)."""
    import copy
    raw = copy.deepcopy(cfg.raw)
    raw.pop("sites", None)
    raw["surrogate_file"] = str(site["surrogate_file"])
    if "sample_path" in site:
        raw.setdefault("forward_uq", {})["sample_path"] = site["sample_path"]
    if "validation_file" in site:
        raw.setdefault("validation", {})["validation_file"] = site["validation_file"]
    return UQConfig(name=f"{cfg.name}:{site['label']}", path=cfg.path, raw=raw)


def render_site_panel(cfg: UQConfig, site, plot_name, mode, panel_dpi):
    """Run one site's engine and save its panel.

    Returns (panel path, drawer). drawer draws the panel into a SubFigure;
    None for plot types that can only be embedded as an image.
    """
    import matplotlib as mpl

    engine_path = site["surrogate_file"]
    if not Path(engine_path).exists():
        raise FileNotFoundError(
            f"Site '{site['label']}': engine not found at {engine_path}"
        )

    site_cfg = _site_config(cfg, site)
    # Plots that have direct vector drawers into SubFigure do not require PNG rasterization.
    # Only fallback raster plots that must be embedded via ax.imshow() need PNG.
    vector_plots = {
        "map_panel", "timeseries", "timeseries_grid", "depth_profile",
        "profile", "profile_evolution", "profile_grid", "sobol_ranking",
        "sobol", "surrogate_uncertainty", "scatter"
    }
    if plot_name.lower() not in vector_plots and "png" not in site_cfg.plot_format:
        site_cfg.raw.setdefault("general", {})["plot_format"] = list(site_cfg.plot_format) + ["png"]
    reader = build_reader(site_cfg)
    panel_dir = Path(engine_path).parent

    # per-site unit factor (area / inventory differs between sites)
    unit_factor = site.get("unit_factor", 1.0)
    site_unit = site.get("qoi_unit")
    if site_unit:
        reader.qoi_unit = site_unit

    draw = MAP_PANEL_PLOTS.get(plot_name.lower())
    if draw is None:
        raise ValueError(
            f"map_comparison.what_to_plot = '{plot_name}' is not a map panel "
            f"plot. Choose one of: {', '.join(sorted(MAP_PANEL_PLOTS))}"
        )

    needs_validation = plot_name.lower() == "scatter" or mode == "validation"
    if needs_validation:
        val_file = resolve_validation_file(site_cfg, reader)
        if val_file is None:
            raise RuntimeError(
                f"Site '{site['label']}': '{plot_name}' needs validation data, "
                f"but none could be found for this engine."
            )
        reader.load_validation(str(val_file), t_start=site_cfg.t_start)
    else:
        if site_cfg.sample_path is not None:
            if not site_cfg.sample_path.exists():
                raise FileNotFoundError(
                    f"Site '{site['label']}': sample_path not found at {site_cfg.sample_path}"
                )
            has_outputs = False
            if site_cfg.sample_path.suffix.lower() in (".h5", ".hdf5"):
                import h5py
                with h5py.File(site_cfg.sample_path, "r") as f:
                    has_outputs = "outputs/y_pred" in f or ("outputs" in f and "y_pred" in f["outputs"])

            if has_outputs:
                print(f"  Pre-computed evaluations loaded from: {site_cfg.sample_path.name}")
                reader.load_evaluations(site_cfg.sample_path)
            else:
                print(f"  Loading pre-drawn samples from: {site_cfg.sample_path.name}")
                if site_cfg.sample_path.suffix.lower() in (".h5", ".hdf5"):
                    import h5py
                    from src_surrogates.data_io import read_design
                    param_names = [m.name for m in reader.engine.exp_design.input_object.marginals]
                    with h5py.File(site_cfg.sample_path, "r") as f:
                        X_sample, _ = read_design(f, param_names=param_names)
                else:
                    import numpy as np
                    X_sample = np.load(site_cfg.sample_path)

                geometry_prefix = "geometry_rock_interface_"
                param_names = [m.name for m in reader.engine.exp_design.input_object.marginals]
                reader.sampled_units = {
                    name[len(geometry_prefix):]: X_sample[:, i]
                    for i, name in enumerate(param_names)
                    if name.startswith(geometry_prefix)
                } or None

                reader.y_pred, reader.y_std = reader.evaluate(X_sample)
                reader.X_val = X_sample
                reader.valid_y = None
                reader.metrics = None
        else:
            reader.forward_uq(n=site_cfg.n_samples)

    if unit_factor != 1.0:
        _scale_reader(reader, unit_factor)
        print(f"  units : x{unit_factor:g}"
              + (f"  ->  {site_unit}" if site_unit else ""))

    with mpl.rc_context({"savefig.dpi": panel_dpi}):
        produced = draw(reader, site_cfg, panel_dir, mode)

    paths = [Path(p) for p in (produced or []) if p is not None]
    if not paths:
        raise RuntimeError(
            f"Site '{site['label']}': '{plot_name}' produced no figure."
        )
    if len(paths) > 1:
        print(f"    note: '{plot_name}' produced {len(paths)} figures; "
              f"the map shows the first ({paths[0].name}).")

    # Native vector drawer dispatch into the map comparison SubFigure
    drawer = None
    p_name = plot_name.lower()
    from decision_support_uq.src import plots as _plots

    if p_name in ("map_panel", "timeseries", "timeseries_grid"):
        def drawer(target, r=reader, c=site_cfg, m=mode):
            return _plots._draw_map_panel(
                target, r.valid_y, r.y_pred, r.t_values, r.base_config,
                r._z_for_plot(None), r.output_qoi, t_start=r.t_start,
                qoi_unit=r.qoi_unit, sampled_units=r.sampled_units, mode=m,
                threshold=c.threshold, show_stratigraphy=c.map_show_stratigraphy,
                yscale=c.yscale, linthresh=c.linthresh,
                xscale=c.xscale, xlinthresh=c.xlinthresh, share_ylabel=True)
    elif p_name in ("depth_profile", "profile"):
        def drawer(target, r=reader, c=site_cfg, m=mode):
            ax = target.add_subplot(1, 1, 1)
            target.subplots_adjust(left=0.12, right=0.96, top=0.92, bottom=0.18)
            return r.plot_depth_profile(ax=ax, mode=m)
    elif p_name in ("sobol_ranking", "sobol"):
        def drawer(target, r=reader, c=site_cfg):
            ax = target.add_subplot(1, 1, 1)
            target.subplots_adjust(left=0.25, right=0.96, top=0.92, bottom=0.18)
            return r.plot_sobol_ranking(ax=ax, mode="sensitivity",
                                        min_sensitivity=c.sobol_opts.get("min_sensitivity", 0.01))
    elif p_name in ("surrogate_uncertainty",):
        def drawer(target, r=reader, c=site_cfg):
            ax = target.add_subplot(1, 1, 1)
            target.subplots_adjust(left=0.12, right=0.96, top=0.92, bottom=0.18)
            return r.plot_surrogate_uncertainty(ax=ax, xscale=c.xscale, xlinthresh=c.xlinthresh)
    elif p_name in ("scatter",):
        def drawer(target, r=reader, c=site_cfg, m=mode):
            ax = target.add_subplot(1, 1, 1)
            target.subplots_adjust(left=0.12, right=0.96, top=0.92, bottom=0.18)
            return r.plot_scatter(ax=ax, mode=m)

    # Prefer raster image (png/jpg) for embedding if drawer is None (PIL cannot read svg)
    panel_path = paths[0]
    if drawer is None:
        raster_paths = [p for p in paths if p.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        if raster_paths:
            panel_path = raster_paths[0]

    return panel_path, drawer


def run_map_comparison(cfg: UQConfig, what_to_plot=None, n_samples=None):
    """Render each site's panel and build the map. CLI values override the yaml."""
    from decision_support_uq.src.plot_map_comparison import (
        plot_map_comparison, load_states, resolve_state,
    )

    sites = cfg.sites
    if not sites:
        sys.exit(
            "error: --map_comparison needs a 'sites:' block in the yaml.\n"
            "       See input/uq_config_Case3_comparison.yaml for the shape."
        )

    if n_samples is not None:
        node = cfg.raw.get("forward_uq") or {}
        node["n_samples"] = n_samples
        cfg.raw["forward_uq"] = node

    states = load_states()
    if what_to_plot:
        # the map draws one plot type for every site
        if len(what_to_plot) != 1:
            sys.exit(
                f"error: --what_to_plot takes exactly one plot type with "
                f"--map_comparison (the same one is drawn for every site), "
                f"but got: {' '.join(what_to_plot)}"
            )
        plot_name = what_to_plot[0]
    else:
        plot_name = cfg.map_what_to_plot
    mode = cfg.map_mode

    print("\n" + "=" * 60)
    print(f"  Map comparison - {len(sites)} sites, panel plot: {plot_name}")
    print("=" * 60)

    resolved = []
    for site in sites:
        entry = dict(site)
        if entry.get("state") is not None:
            entry["state"] = resolve_state(entry["state"], states)
        print(f"\n[{entry['label']}]  {entry.get('state', 'explicit lon/lat')}")
        print(f"  engine: {entry['surrogate_file']}")
        entry["panel"], entry["draw"] = render_site_panel(
            cfg, entry, plot_name, mode, cfg.map_panel_dpi)
        print(f"  panel : {entry['panel'].name}")
        resolved.append(entry)

    mc = cfg.map_comparison
    default_dir = WORKFLOW_DIR / "output" / cfg.name.replace("uq_config_", "")
    out_dir = cfg._resolved_or_none(mc.get("output_dir")) or default_dir

    saved = plot_map_comparison(
        resolved,
        output_dir=out_dir,
        title=mc.get("title"),
        caption=mc.get("caption"),
        figsize=tuple(mc.get("figsize", (15.5, 9.0))),
        dpi=int(mc.get("dpi", 300)),
        filename=mc.get("filename") or f"map_comparison_{plot_name}",
        label_states=bool(mc.get("label_states", True)),
        english_labels=cfg.map_english_labels,
        formats=mc.get("plot_format") or cfg.plot_format,
    )

    print("\nMap comparison written:")
    for p in saved:
        print(f"  {p}")
    return saved


def main():
    args = parse_args()

    cfg = UQConfig.load(args.config)
    try:
        cfg.select_engine(args.case, args.engine)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"error: {exc}")

    if args.threshold is not None:
        cfg.raw.setdefault("general", {})["threshold"] = args.threshold
    if args.yscale is not None:
        cfg.raw.setdefault("general", {})["yscale"] = args.yscale
        cfg.raw.setdefault("map_comparison", {})["yscale"] = args.yscale
    if args.linthresh is not None:
        cfg.raw.setdefault("general", {})["linthresh"] = args.linthresh
        cfg.raw.setdefault("map_comparison", {})["linthresh"] = args.linthresh
    if args.xscale is not None:
        cfg.raw.setdefault("general", {})["xscale"] = args.xscale
        cfg.raw.setdefault("map_comparison", {})["xscale"] = args.xscale
    if args.xlinthresh is not None:
        cfg.raw.setdefault("general", {})["xlinthresh"] = args.xlinthresh
        cfg.raw.setdefault("map_comparison", {})["xlinthresh"] = args.xlinthresh

    if args.map_comparison or cfg.sites:
        run_map_comparison(cfg, args.what_to_plot, args.n_samples)
        return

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
            "yscale": args.yscale,
            "linthresh": args.linthresh,
            "xscale": args.xscale,
            "xlinthresh": args.xlinthresh,
        },
        forward_uq={
            "what_to_plot": what_to_plot if args.forward_uq_only else None,
            "n_samples": args.n_samples,
            "sample_path": args.sample_path,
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

    save_eval = args.save_evaluations or cfg.save_evaluations

    # If sample_path points to pre-computed evaluations (has outputs), load directly and bypass evaluation
    if cfg.sample_path is not None and cfg.sample_path.suffix.lower() in (".h5", ".hdf5"):
        if not cfg.sample_path.exists():
            sys.exit(f"error: sample_path file not found: {cfg.sample_path}")
        import h5py
        with h5py.File(cfg.sample_path, "r") as f:
            has_outputs = "outputs/y_pred" in f or ("outputs" in f and "y_pred" in f["outputs"])
        if has_outputs:
            print(f"Pre-computed surrogate evaluations detected in: {cfg.sample_path.name}")
            print("  Bypassing surrogate evaluation and re-plotting directly from saved outputs.")
            mode_loaded = reader.load_evaluations(cfg.sample_path)
            eval_out_dir = cfg.sample_path.parent

            if (mode_loaded in ("val", "validation") and reader.valid_y is not None):
                if run_val and not args.forward_uq_only:
                    if cfg.save_metrics:
                        reader.save_metrics(output_dir=eval_out_dir)
                    val_plots = what_to_plot or cfg.validation_what_to_plot
                    run_validation_plots(reader, cfg, val_plots, eval_out_dir)
            if mode_loaded in ("fwd", "forward_uq") or reader.valid_y is None or not args.validation_only:
                if run_forward:
                    fwd_plots = what_to_plot or cfg.forward_uq_what_to_plot
                    run_forward_uq_plots(reader, cfg, fwd_plots, eval_out_dir)

            print("\nBuilding HTML report...")
            report_path = reader.build_report(output_dir=eval_out_dir)
            print(f"\nReport: {report_path}")
            return

    # 1. Forward UQ (predictive uncertainty)
    if run_forward:
        if val_file is not None:
            # Pre-load validation reference so forward UQ profile can display OGS reference
            reader.load_validation(str(val_file), t_start=cfg.t_start)

        if cfg.sample_path is not None:
            if not cfg.sample_path.exists():
                sys.exit(f"error: sample_path file not found: {cfg.sample_path}")

            print(f"Loading pre-drawn samples from: {cfg.sample_path}")
            if cfg.sample_path.suffix.lower() in (".h5", ".hdf5"):
                import h5py
                from src_surrogates.data_io import read_design
                param_names = [m.name for m in reader.engine.exp_design.input_object.marginals]
                with h5py.File(cfg.sample_path, "r") as f:
                    X_sample, _ = read_design(f, param_names=param_names)
            else:
                import numpy as np
                X_sample = np.load(cfg.sample_path)

            geometry_prefix = "geometry_rock_interface_"
            param_names = [m.name for m in reader.engine.exp_design.input_object.marginals]
            reader.sampled_units = {
                name[len(geometry_prefix):]: X_sample[:, i]
                for i, name in enumerate(param_names)
                if name.startswith(geometry_prefix)
            } or None

            n_samples_loaded = X_sample.shape[0]
            print("\n" + "=" * 60)
            print(f"  Executing Forward UQ ({n_samples_loaded} samples from {cfg.sample_path.name})")
            print("=" * 60)
            reader.y_pred, reader.y_std = reader.evaluate(X_sample)
            reader.X_val = X_sample
            if val_file is None:
                reader.valid_y = None
            reader.metrics = None
            source_name = cfg.sample_path.stem

            if save_eval:
                h5_path, eval_dir = reader.save_evaluations(mode="forward_uq", source_name=source_name)
                fwd_out_dir = eval_dir
            else:
                fwd_out_dir = out_dir

            fwd_plots = what_to_plot or cfg.forward_uq_what_to_plot
            run_forward_uq_plots(reader, cfg, fwd_plots, fwd_out_dir)
            if save_eval:
                reader.build_report(output_dir=fwd_out_dir)
        else:
            if cfg.n_samples is None:
                sys.exit("error: forward_uq.n_samples must be specified when forward_uq.sample_path is not provided.")
            print("\n" + "=" * 60)
            print(f"  Executing Forward UQ ({cfg.n_samples} prior samples)")
            print("=" * 60)
            reader.forward_uq(n=cfg.n_samples, preserve_validation=(val_file is not None))
            source_name = "prior"

            if save_eval:
                h5_path, eval_dir = reader.save_evaluations(mode="forward_uq", source_name=source_name)
                fwd_out_dir = eval_dir
            else:
                fwd_out_dir = out_dir

            fwd_plots = what_to_plot or cfg.forward_uq_what_to_plot
            run_forward_uq_plots(reader, cfg, fwd_plots, fwd_out_dir)
            if save_eval:
                reader.build_report(output_dir=fwd_out_dir)

    # 2. Validation (against reference OGS dataset)
    if run_val:
        if val_file is None:
            print("\nValidation is enabled, but no valid validation file could be found — skipping validation.")
        else:
            print("\n" + "=" * 60)
            print(f"  Executing Validation against: {val_file.name}")
            print("=" * 60)
            reader.load_validation(str(val_file), t_start=cfg.t_start)

            if save_eval:
                h5_path, eval_dir = reader.save_evaluations(mode="validation", source_name=val_file.stem)
                val_out_dir = eval_dir
            else:
                val_out_dir = out_dir

            if cfg.save_metrics:
                reader.save_metrics(output_dir=val_out_dir)

            val_plots = what_to_plot or cfg.validation_what_to_plot
            run_validation_plots(reader, cfg, val_plots, val_out_dir)
            if save_eval:
                reader.build_report(output_dir=val_out_dir)

    # 3. HTML Report for main folder if not saved into dedicated evaluations subfolder
    if not save_eval:
        print("\nBuilding HTML report...")
        report_path = reader.build_report(output_dir=out_dir)
        print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
