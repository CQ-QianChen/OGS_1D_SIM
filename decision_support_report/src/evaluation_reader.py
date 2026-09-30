"""
evaluation_reader.py - Reader for surrogate evaluation HDF5 files.

Loads pre-computed evaluation files from decision_support_uq, handles unit conversions,
spatial/temporal filtering, validation data overlay, and figure rendering.
This module calls the plotting function(s) set in the config file
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np

from decision_support_report.src import plots as _plots
from decision_support_report.src import report as _report
from src_surrogates import validation as _validation
from src_surrogates.data_io import load_and_extract_data as _load_data


class EvaluationReader:
    """Read pre-computed surrogate evaluations from an .h5 file and produce figures/reports."""

    def __init__(
        self,
        samples_path: str | Path,
        unit_factor: float = 1.0,
        qoi_unit: Optional[str] = None,
        paper_mode: bool = True,
    ):
        self.eval_path = Path(samples_path).resolve()
        if not self.eval_path.exists():
            raise FileNotFoundError(f"Evaluations file not found: {self.eval_path}")

        self.eval_dir = self.eval_path.parent
        self.output_dir = self.eval_dir  # Save plots into the folder associated with the samples
        self.paper_mode = bool(paper_mode)
        self.unit_factor = float(unit_factor) if unit_factor is not None else 1.0

        print(f"Loading surrogate evaluations from: {self.eval_path.name}")
        with h5py.File(self.eval_path, "r") as f:
            # Metadata
            self.case = str(f.attrs.get("case", ""))
            self.engine_name = str(f.attrs.get("engine_name", ""))
            self.meta_model_type = str(f.attrs.get("meta_model_type", "PCE"))
            self.output_qoi = str(f.attrs.get("output_qoi", "I-129Flux"))
            self.mode = str(f.attrs.get("mode", "forward_uq"))
            self.source_name = str(f.attrs.get("source_name", "prior"))
            self.n_samples = int(f.attrs.get("n_samples", 0))
            self.version = str(f.attrs.get("version", ""))

            stored_unit = f.attrs.get("qoi_unit")
            if qoi_unit is not None:
                self.qoi_unit = qoi_unit
            elif stored_unit:
                self.qoi_unit = str(stored_unit)
            elif "flux" in self.output_qoi.lower():
                self.qoi_unit = "mol/(m²·year)"
            else:
                self.qoi_unit = "mol/L"

            # Inputs
            if "inputs/X" in f:
                self.X_val = f["inputs/X"][:]
            else:
                self.X_val = None

            if "inputs/parameter_names" in f:
                self.param_names = [
                    n.decode("utf-8") if isinstance(n, bytes) else str(n)
                    for n in f["inputs/parameter_names"][:]
                ]
            else:
                self.param_names = []

            if "inputs/sampled_units" in f:
                self.sampled_units = {
                    k: f["inputs/sampled_units"][k][:]
                    for k in f["inputs/sampled_units"]
                }
            else:
                self.sampled_units = None

            # Coordinates
            if "coordinates/time" in f:
                self.t_values = f["coordinates/time"][:]
            else:
                self.t_values = None

            if "coordinates/depths" in f:
                raw_z = [
                    n.decode("utf-8") if isinstance(n, bytes) else str(n)
                    for n in f["coordinates/depths"][:]
                ]
                self.out_names = []
                for z in raw_z:
                    try:
                        self.out_names.append(float(z))
                    except ValueError:
                        self.out_names.append(z)
            else:
                self.out_names = []

            # Outputs
            self.y_pred: Dict[str, np.ndarray] = {}
            if "outputs/y_pred" in f:
                for k in f["outputs/y_pred"]:
                    self.y_pred[k] = f["outputs/y_pred"][k][:]

            self.y_std: Optional[Dict[str, np.ndarray]] = None
            if "outputs/y_std" in f:
                self.y_std = {}
                for k in f["outputs/y_std"]:
                    self.y_std[k] = f["outputs/y_std"][k][:]

            self.valid_y: Optional[Dict[str, np.ndarray]] = None
            if "outputs/valid_y" in f:
                self.valid_y = {}
                for k in f["outputs/valid_y"]:
                    self.valid_y[k] = f["outputs/valid_y"][k][:]

            # Pre-computed validation metrics
            self.metrics: Optional[Dict[str, Any]] = None
            if "metrics" in f:
                self.metrics = {}
                for m_name in f["metrics"]:
                    self.metrics[m_name] = {}
                    for k in f[f"metrics/{m_name}"]:
                        self.metrics[m_name][k] = f[f"metrics/{m_name}/{k}"][:]

            # Sobol sensitivity indices
            self.sobol_indices: Optional[Dict[str, Any]] = None
            if "sensitivity" in f:
                self.sobol_indices = {}
                for order in ("ST", "S1"):
                    if order in f["sensitivity"]:
                        for k in f[f"sensitivity/{order}"]:
                            if k not in self.sobol_indices:
                                self.sobol_indices[k] = {}
                            if order not in self.sobol_indices[k]:
                                self.sobol_indices[k][order] = {}
                            for p in f[f"sensitivity/{order}/{k}"]:
                                self.sobol_indices[k][order][p] = f[f"sensitivity/{order}/{k}/{p}"][:]

        # Resolve stratigraphy / base_config from case output folder
        self.workflow_dir = Path(__file__).resolve().parents[2]
        self.case_dir = self.workflow_dir / "output" / self.case
        try:
            self.base_config = {"units": _plots.units_from_geometry(self.case_dir)}
        except Exception:
            self.base_config = None

        self.t_start = None
        self.plots: Dict[str, Any] = {}

        # Apply initial unit factor scaling if specified
        if self.unit_factor != 1.0:
            self._scale_data(self.unit_factor)

        self._print_summary()

    def _scale_data(self, factor: float):
        for attr in ("y_pred", "y_std", "valid_y"):
            data = getattr(self, attr, None)
            if isinstance(data, dict):
                setattr(self, attr, {k: v * factor for k, v in data.items()})

    def apply_unit_conversion(self, factor: float = 1.0, unit_name: Optional[str] = None):
        """Scale predictions and display labels."""
        if unit_name is not None:
            self.qoi_unit = unit_name
        current_factor = getattr(self, "unit_factor", 1.0)
        if factor != current_factor:
            scale = factor / current_factor
            self.unit_factor = factor
            self._scale_data(scale)

    def load_validation_reference(self, validation_file: Optional[str | Path] = None, t_start: Optional[float] = None):
        """Load external reference OGS dataset to overlay on forward UQ samples."""
        self.t_start = t_start
        val_path = validation_file
        if val_path is None and self.valid_y is not None:
            print("  Using validation reference already stored in evaluation file.")
            return

        if val_path is None:
            # Check engine manifest
            engine_manifest = self.case_dir / "surrogate_results" / self.engine_name / "engine.pkl.manifest.json"
            if engine_manifest.exists():
                import json
                try:
                    m = json.loads(engine_manifest.read_text(encoding="utf-8"))
                    val_opt = m.get("validated_on")
                    if val_opt and Path(val_opt).exists():
                        val_path = Path(val_opt)
                except Exception:
                    pass

        if val_path is None:
            warnings.warn("No validation reference file provided or found; validation overlay skipped.")
            return

        p = Path(val_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Validation reference file not found: {p}")

        t_interest = list(self.t_values) if self.t_values is not None else None
        _, self.valid_y, _, _ = _load_data(
            p,
            output_qoi=self.output_qoi,
            z_interest=self.out_names,
            t_interest=t_interest,
            param_names=self.param_names,
        )
        if self.unit_factor != 1.0:
            self.valid_y = {k: v * self.unit_factor for k, v in self.valid_y.items()}

        # Compute validation error metrics if sample sizes match
        first_k = next(iter(self.y_pred)) if self.y_pred else None
        if first_k and first_k in self.valid_y and len(self.valid_y[first_k]) == len(self.y_pred[first_k]):
            print("Computing validation error metrics for loaded reference...")
            self.metrics = _validation.validation_error(
                true_y=self.valid_y, sim_y=self.y_pred, sim_std=self.y_std, std_metrics=True
            )

    def _print_summary(self):
        depths_str = ', '.join(str(z) for z in self.out_names)
        n_t = len(self.t_values) if self.t_values is not None else '?'
        t_range = (f"{self.t_values[0]:.3g} – {self.t_values[-1]:.3g} yr"
                   if self.t_values is not None else 'unknown')

        print("\n" + "=" * 60)
        print(f"  Surrogate Evaluations: {self.eval_path.name}")
        print("=" * 60)
        print(f"  Case            : {self.case}")
        print(f"  Engine          : {self.engine_name} ({self.meta_model_type})")
        print(f"  Mode            : {self.mode}")
        print(f"  Samples         : {self.n_samples} ({self.source_name})")
        print(f"  Output QOI      : {self.output_qoi} [{self.qoi_unit}]")
        print(f"  Output depths   : {depths_str}")
        print(f"  Time steps      : {n_t}  ({t_range})")
        print(f"  Has Validation  : {'Yes' if self.valid_y is not None else 'No'}")
        print(f"  Has Sobol ST/S1 : {'Yes' if self.sobol_indices is not None else 'No'}")
        print("=" * 60 + "\n")

    def _z_for_plot(self, z_interest: Optional[List[Any]]) -> List[Any]:
        z = z_interest if z_interest is not None else (self.plots.get("z_interest") or self.out_names)
        if isinstance(z, (str, int, float, np.number)):
            return [z]
        return list(z)

    # ---------------------------------------------------------------------- #
    #  Plotting Dispatchers                                                   #
    # ---------------------------------------------------------------------- #

    def plot_timeseries(self, z_interest=None, output_dir=None, mode=None, threshold=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        z_list = self._z_for_plot(z_interest)
        return _plots.plot_timeseries(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            t_values_array=self.t_values,
            base_config=self.base_config,
            z_interest=z_list,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            t_start=self.plots.get("t_start") or self.t_start,
            qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units,
            mode=mode or self.mode,
            threshold=threshold if threshold is not None else self.plots.get("threshold"),
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            paper_mode=self.paper_mode,
            yscale=self.plots.get("yscale", "linear"),
            linthresh=self.plots.get("linthresh"),
            xscale=self.plots.get("xscale", "linear"),
            xlinthresh=self.plots.get("xlinthresh"),
        )

    def plot_timeseries_grid(self, z_interest=None, output_dir=None, mode=None, threshold=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        z_list = self._z_for_plot(z_interest)
        return _plots.plot_timeseries_grid(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            t_values_array=self.t_values,
            base_config=self.base_config,
            z_interest=z_list,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            t_start=self.plots.get("t_start") or self.t_start,
            qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units,
            mode=mode or self.mode,
            threshold=threshold if threshold is not None else self.plots.get("threshold"),
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            paper_mode=self.paper_mode,
            yscale=self.plots.get("yscale", "linear"),
            linthresh=self.plots.get("linthresh"),
            xscale=self.plots.get("xscale", "linear"),
            xlinthresh=self.plots.get("xlinthresh"),
        )

    def plot_scatter(self, output_dir=None, mode="validation", t=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        raw_t = t if t is not None else self.plots.get("t_interest")
        if isinstance(raw_t, (list, tuple)):
            if len(raw_t) == 1:
                scatter_t = raw_t[0]
            elif len(raw_t) > 1:
                produced = []
                for s_t in raw_t:
                    produced.extend(self.plot_scatter(output_dir=d, mode=mode, t=s_t))
                return produced
            else:
                scatter_t = None
        else:
            scatter_t = raw_t
        return _plots.plot_scatter(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            val_metrics=self.metrics,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            scatter_t=scatter_t,
            t_values_array=self.t_values,
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            paper_mode=self.paper_mode,
        )

    def plot_depth_profile(self, t=None, z_interest=None, output_dir=None, mode=None, ax=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        # Depth profiles naturally evaluate across all spatial depths unless explicitly overridden
        z_list = z_interest if z_interest is not None else self.out_names
        t_interest = t or self.plots.get("t_interest")
        return _plots.plot_depth_profile(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            t_values_array=self.t_values,
            base_config=self.base_config,
            z_interest=z_list,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            t=t_interest,
            qoi_unit=self.qoi_unit,
            mode=mode or self.mode,
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            paper_mode=self.paper_mode,
            ax=ax,
        )

    def plot_profile_evolution(self, t=None, z_interest=None, output_dir=None, mode=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        # Depth profile evolution evaluates across all spatial depths
        z_list = z_interest if z_interest is not None else self.out_names
        t_interest = t or self.plots.get("t_interest")
        return _plots.plot_profile_evolution(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            t_values_array=self.t_values,
            base_config=self.base_config,
            z_interest=z_list,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            t=t_interest,
            qoi_unit=self.qoi_unit,
            mode=mode or self.mode,
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            paper_mode=self.paper_mode,
            xscale=self.plots.get("xscale", "linear"),
            xlinthresh=self.plots.get("xlinthresh"),
        )

    def plot_depth_profile_gif(self, t=None, z_interest=None, output_dir=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        z_list = z_interest if z_interest is not None else self.out_names
        return _plots.plot_depth_profile_gif(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            t_values_array=self.t_values,
            base_config=self.base_config,
            z_interest=z_list,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            qoi_unit=self.qoi_unit,
            fps=self.plots.get("gif", {}).get("fps", 10),
        )

    def plot_distribution(self, z=None, t=None, output_dir=None, mode=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        z_list = self._z_for_plot(z)
        z_target = z_list[0] if z_list else self.out_names[0]
        t_target = t or (self.plots.get("t_interest")[0] if self.plots.get("t_interest") else self.t_values[-1])
        return _plots.plot_distribution(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            t_values_array=self.t_values,
            z=z_target,
            t=t_target,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            qoi_unit=self.qoi_unit,
            mode=mode or self.mode,
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            paper_mode=self.paper_mode,
        )

    def plot_surrogate_uncertainty(self, z_interest=None, output_dir=None, ax=None, **kwargs):
        if self.y_std is None:
            print("  Surrogate uncertainty plot requires y_std (epistemic uncertainty). Skipped.")
            return []
        d = Path(output_dir or self.output_dir)
        z_list = self._z_for_plot(z_interest)
        return _plots.plot_surrogate_uncertainty(
            y_mean=self.y_pred,
            y_std=self.y_std,
            t_values_array=self.t_values,
            z_interest=z_list,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            base_config=self.base_config,
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            paper_mode=self.paper_mode,
            xscale=self.plots.get("xscale", "linear"),
            xlinthresh=self.plots.get("xlinthresh"),
            ax=ax,
        )

    def plot_sobol(self, z_interest=None, output_dir=None, min_sensitivity=0.01, **kwargs):
        if self.sobol_indices is None:
            raise RuntimeError(
                f"Plot 'sobol' requested, but sensitivity indices were not computed in "
                f"'{self.eval_path.name}'. Re-run evaluate_surrogate.py with compute_sobol: true."
            )
        d = Path(output_dir or self.output_dir)
        z_list = self._z_for_plot(z_interest)
        produced = []
        for z in z_list:
            paths = _plots.plot_sobol_heatmap(
                indices=self.sobol_indices,
                z_interest=z,
                output_qoi=self.output_qoi,
                n_init=self.n_samples,
                output_dir=d,
                min_sensitivity=min_sensitivity,
                t_values=self.t_values,
                base_config=self.base_config,
                formats=self.plots.get("plot_format", ("svg",)),
                dpi=self.plots.get("dpi", 300),
                paper_mode=self.paper_mode,
            )
            produced.extend(paths)
        return produced

    def plot_sobol_ranking(self, output_dir=None, min_sensitivity=0.01, t_interest=None, ax=None, **kwargs):
        if self.sobol_indices is None:
            raise RuntimeError(
                f"Plot 'sobol_ranking' requested, but sensitivity indices were not computed in "
                f"'{self.eval_path.name}'. Re-run evaluate_surrogate.py with compute_sobol: true."
            )
        d = Path(output_dir or self.output_dir)
        t_interest_val = t_interest or self.plots.get("t_interest")
        return _plots.plot_sobol_ranking(
            indices=self.sobol_indices,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            mode="sensitivity",
            min_sensitivity=min_sensitivity,
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            t_interest=t_interest_val,
            t_values=self.t_values,
            paper_mode=self.paper_mode,
            ax=ax,
        )

    def plot_map_panel(self, z_interest=None, output_dir=None, mode=None, threshold=None, **kwargs):
        d = Path(output_dir or self.output_dir)
        z_list = self._z_for_plot(z_interest)
        return _plots.plot_map_panel(
            valid_y=self.valid_y,
            y_pred=self.y_pred,
            t_values_array=self.t_values,
            base_config=self.base_config,
            z_interest=z_list,
            output_qoi=self.output_qoi,
            n_init=self.n_samples,
            output_dir=d,
            t_start=self.plots.get("t_start") or self.t_start,
            qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units,
            mode=mode or self.mode,
            threshold=threshold if threshold is not None else self.plots.get("threshold"),
            formats=self.plots.get("plot_format", ("svg",)),
            dpi=self.plots.get("dpi", 300),
            yscale=self.plots.get("yscale", "linear"),
            linthresh=self.plots.get("linthresh"),
            xscale=self.plots.get("xscale", "linear"),
            xlinthresh=self.plots.get("xlinthresh"),
        )

    def build_report(self, output_dir: Optional[str | Path] = None, title: Optional[str] = None) -> Path:
        """Build HTML report embedding all figures, metrics, and metadata."""
        d = Path(output_dir or self.output_dir)
        images = _report.collect_images(d)

        meta = [
            ("Case", self.case),
            ("Engine", f"{self.engine_name} ({self.meta_model_type})"),
            ("Output QOI", f"{self.output_qoi} ({self.qoi_unit})"),
            ("Samples", f"{self.n_samples} ({self.source_name})"),
            ("Evaluations File", self.eval_path.name),
        ]

        metrics_table = None
        headline = []
        if self.metrics and self.y_pred:
            rows = []
            for key in self.y_pred:
                r2 = float(np.nanmean(self.metrics['r2'][key]))
                rmse = float(np.nanmean(self.metrics['rmse'][key]))
                nse = float(np.nanmean(self.metrics['nse'][key]))
                pearson_r = float(np.nanmean(self.metrics['pearson_r'][key]))
                rows.append([key, f"{r2:.4f}", f"{rmse:.4e}", f"{nse:.4f}", f"{pearson_r:.4f}"])

            metrics_table = {
                "caption": "Validation Error Metrics",
                "header": ["Output", "R²", "RMSE", "NSE", "Pearson-R"],
                "rows": rows,
            }
            if rows:
                mean_r2 = float(np.nanmean([float(r[1]) for r in rows]))
                headline.append(("Mean R² Score", f"{mean_r2:.4f}", mean_r2 >= 0.90))

        context = {
            "title": title or f"Decision Support Report: {self.case}",
            "subtitle": f"{self.engine_name} — {self.output_qoi}",
            "meta": meta,
            "headline": headline,
            "metrics_table": metrics_table,
            "provenance": {"engine": self.engine_name, "eval_file": str(self.eval_path)},
        }

        report_path = d / "report.html"
        return _report.build_html(context, images, report_path)
