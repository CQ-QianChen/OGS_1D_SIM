"""
plot_report.py - CLI entry point for decision_support_report.

Loads pre-computed surrogate evaluations from an .h5 file and generates
publication figures and HTML reports.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering for cluster nodes

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from decision_support_report.src.evaluation_reader import EvaluationReader
from decision_support_report.src.report_config import ReportConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate publication figures and HTML reports from evaluated surrogate samples.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to report_config_<case>.yaml.",
    )
    parser.add_argument(
        "--samples",
        type=str,
        default=None,
        help="Path to the evaluated .h5 file (overrides config).",
    )
    parser.add_argument(
        "--validation_file",
        type=str,
        default=None,
        help="Path to OGS simulation reference .h5 file to overlay on samples.",
    )
    parser.add_argument(
        "--what_to_plot",
        nargs="+",
        default=None,
        help="Plot types to generate, e.g. timeseries sobol_ranking scatter, or 'all'.",
    )
    parser.add_argument(
        "--z_interest",
        nargs="+",
        default=None,
        help="Depths or boundaries to plot.",
    )
    parser.add_argument(
        "--t_interest",
        type=float,
        nargs="+",
        default=None,
        help="Time snapshots in years to plot.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Regulatory milestone threshold value.",
    )
    parser.add_argument(
        "--yscale",
        type=str,
        default=None,
        choices=["linear", "log", "symlog"],
        help="Scale for concentration/flux y-axis.",
    )
    parser.add_argument(
        "--xscale",
        type=str,
        default=None,
        choices=["linear", "log", "symlog"],
        help="Scale for time x-axis.",
    )
    parser.add_argument(
        "--widescreen",
        action="store_true",
        default=False,
        help="Use widescreen layout instead of default paper mode.",
    )
    parser.add_argument(
        "--map_comparison",
        action="store_true",
        default=False,
        help="Generate multi-site Germany map comparison.",
    )
    return parser.parse_args()


def run_map_comparison(cfg: ReportConfig, what_to_plot=None):
    """Render multi-site Germany comparison map using evaluated samples."""
    from decision_support_report.src.plot_map_comparison import (
        plot_map_comparison, load_states, resolve_state,
    )

    sites = cfg.sites
    if not sites:
        sys.exit("error: map_comparison requires a 'sites:' list in the yaml.")

    plot_name = (what_to_plot[0] if what_to_plot else None) or cfg.map_comparison.get("what_to_plot", "map_panel")
    states = load_states()

    print("\n" + "=" * 60)
    print(f"  Map Comparison - {len(sites)} sites, panel: {plot_name}")
    print("=" * 60)

    resolved = []
    for site in sites:
        entry = dict(site)
        if entry.get("state") is not None:
            entry["state"] = resolve_state(entry["state"], states)
        print(f"\n[{entry.get('label')}] {entry.get('state', 'explicit location')}")
        samples_path = entry.get("samples")
        if not samples_path or not Path(samples_path).exists():
            raise FileNotFoundError(f"Site '{entry.get('label')}': evaluation file not found: {samples_path}")

        print(f"  evaluations: {samples_path.name}")
        site_units = entry.get("units", {})
        factor = float(site_units.get("factor", 1.0))
        target_unit = site_units.get("target")

        reader = EvaluationReader(samples_path, unit_factor=factor, qoi_unit=target_unit, paper_mode=cfg.paper_mode)
        reader.plots = {
            "z_interest": cfg.z_interest,
            "threshold": cfg.threshold,
            "plot_format": cfg.plot_format,
            "dpi": cfg.dpi,
            "yscale": cfg.yscale,
            "linthresh": cfg.linthresh,
            "xscale": cfg.xscale,
            "xlinthresh": cfg.xlinthresh,
        }

        # Vector drawer dispatch into map SubFigure
        drawer = None
        p_lower = plot_name.lower()
        from decision_support_report.src import plots as _plots

        if p_lower in ("map_panel", "timeseries", "timeseries_grid"):
            def drawer(target, r=reader, c=cfg):
                return _plots._draw_map_panel(
                    target, r.valid_y, r.y_pred, r.t_values, r.base_config,
                    r._z_for_plot(None), r.output_qoi, t_start=r.t_start,
                    qoi_unit=r.qoi_unit, sampled_units=r.sampled_units, mode=r.mode,
                    threshold=c.threshold, show_stratigraphy=True,
                    yscale=c.yscale, linthresh=c.linthresh,
                    xscale=c.xscale, xlinthresh=c.xlinthresh, share_ylabel=True
                )
        elif p_lower in ("depth_profile", "profile"):
            def drawer(target, r=reader):
                ax = target.add_subplot(1, 1, 1)
                target.subplots_adjust(left=0.12, right=0.96, top=0.92, bottom=0.18)
                return r.plot_depth_profile(ax=ax)
        elif p_lower in ("sobol_ranking", "sobol"):
            def drawer(target, r=reader, c=cfg):
                ax = target.add_subplot(1, 1, 1)
                target.subplots_adjust(left=0.25, right=0.96, top=0.92, bottom=0.18)
                return r.plot_sobol_ranking(ax=ax, min_sensitivity=c.sobol_opts.get("min_sensitivity", 0.01))

        # Save individual panel
        draw_func = getattr(reader, f"plot_{p_lower}", None) or reader.plot_map_panel
        panel_paths = draw_func(output_dir=reader.output_dir)
        panel_path = Path(panel_paths[0]) if panel_paths else None

        entry["panel"] = panel_path
        entry["draw"] = drawer
        resolved.append(entry)

    mc = cfg.map_comparison
    workflow_dir = Path(__file__).resolve().parents[1]
    out_dir = Path(mc.get("output_dir", workflow_dir / "output" / "Case3_comparison"))
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = plot_map_comparison(
        resolved,
        output_dir=out_dir,
        title=mc.get("title"),
        caption=mc.get("caption"),
        figsize=tuple(mc.get("figsize", (15.5, 9.0))),
        dpi=int(mc.get("dpi", 300)),
        filename=mc.get("filename") or f"map_comparison_{plot_name}",
        label_states=bool(mc.get("label_states", True)),
        english_labels=bool(mc.get("english_labels", True)),
        formats=cfg.plot_format,
    )
    print("\nMap comparison written:")
    for p in saved:
        print(f"  {p}")
    return saved


def main():
    args = parse_args()
    cfg = ReportConfig.load(args.config)

    cfg.apply_overrides(
        samples=args.samples,
        validation_file=args.validation_file,
        what_to_plot=args.what_to_plot,
        z_interest=args.z_interest,
        t_interest=args.t_interest,
        threshold=args.threshold,
        yscale=args.yscale,
        xscale=args.xscale,
        widescreen=args.widescreen,
    )

    if args.map_comparison or (cfg.sites and "samples" not in cfg.raw):
        run_map_comparison(cfg, args.what_to_plot)
        return

    if not cfg.samples_path:
        sys.exit(
            "error: No evaluated samples file specified.\n"
            "Set 'samples:' in your report config or pass '--samples <path_to_eval.h5>'."
        )

    reader = EvaluationReader(
        samples_path=cfg.samples_path,
        unit_factor=cfg.unit_factor,
        qoi_unit=cfg.qoi_unit,
        paper_mode=cfg.paper_mode,
    )

    # Configure plot properties on reader
    reader.plots = {
        "z_interest": cfg.z_interest,
        "t_interest": cfg.t_interest,
        "t_start": cfg.t_start,
        "threshold": cfg.threshold,
        "plot_format": cfg.plot_format,
        "dpi": cfg.dpi,
        "yscale": cfg.yscale,
        "linthresh": cfg.linthresh,
        "xscale": cfg.xscale,
        "xlinthresh": cfg.xlinthresh,
    }

    # Load validation reference if enabled or requested
    if cfg.validation_enabled or cfg.validation_file:
        reader.load_validation_reference(validation_file=cfg.validation_file, t_start=cfg.t_start)

    out_dir = reader.output_dir
    print(f"Saving figures to: {out_dir}")

    plots_to_run = cfg.what_to_plot
    for p in plots_to_run:
        p_name = p.lower()
        print(f"\nGenerating {p_name}...")
        try:
            if p_name in ("timeseries",):
                reader.plot_timeseries(output_dir=out_dir)
            elif p_name in ("timeseries_grid",):
                reader.plot_timeseries_grid(output_dir=out_dir)
            elif p_name in ("scatter",):
                reader.plot_scatter(output_dir=out_dir)
            elif p_name in ("profile", "depth_profile"):
                reader.plot_depth_profile(output_dir=out_dir)
            elif p_name in ("profile_evolution", "profile_grid", "depth_profile_grid"):
                reader.plot_profile_evolution(output_dir=out_dir)
            elif p_name in ("distribution",):
                reader.plot_distribution(output_dir=out_dir)
            elif p_name in ("surrogate_uncertainty",):
                reader.plot_surrogate_uncertainty(output_dir=out_dir)
            elif p_name in ("sobol_ranking",):
                reader.plot_sobol_ranking(
                    output_dir=out_dir,
                    min_sensitivity=cfg.sobol_opts.get("min_sensitivity", 0.01),
                )
            elif p_name in ("sobol", "sobol_heatmap"):
                reader.plot_sobol(
                    output_dir=out_dir,
                    min_sensitivity=cfg.sobol_opts.get("min_sensitivity", 0.01),
                )
            elif p_name in ("gif", "depth_profile_gif"):
                reader.plot_depth_profile_gif(output_dir=out_dir)
            else:
                print(f"  Unknown plot name '{p}' — skipping.")
        except Exception as exc:
            print(f"  ERROR generating {p_name}: {exc}")
            # If sobol was explicitly missing, re-raise error per requirement
            if "sobol" in p_name and "sensitivity indices were not computed" in str(exc):
                raise

    print("\nBuilding HTML report...")
    report_path = reader.build_report(output_dir=out_dir)
    print(f"\nReport written to: {report_path}")


if __name__ == "__main__":
    main()
