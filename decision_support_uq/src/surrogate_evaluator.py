"""
surrogate_evaluator.py - Surrogate evaluation and HDF5 saving without visualization dependencies.

Loads an already-trained surrogate engine, runs Forward UQ or Validation evaluations,
computes metrics or Sobol sensitivity indices, and saves evaluations to HDF5.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import joblib
import numpy as np

from src_surrogates import validation as _validation
from src_surrogates.data_io import load_and_extract_data as _load_data, read_design
from src_surrogates.manifest import read_manifest, REGISTRY_FILENAME
from src_surrogates.scaling import descale_data, descale_std


class SurrogateEvaluator:
    """Load a trained surrogate engine and evaluate it for Forward UQ or Validation."""

    def __init__(self, engine_path: str | Path, qoi_unit: Optional[str] = None, unit_factor: float = 1.0):
        self.engine_path = Path(engine_path).resolve()
        if not self.engine_path.exists():
            raise FileNotFoundError(f"Engine file not found: {self.engine_path}")

        self.unit_factor = float(unit_factor) if unit_factor is not None else 1.0

        print(f"Loading engine from: {self.engine_path}")
        self.engine = joblib.load(self.engine_path)
        print("Engine loaded.")

        # Metadata from engine
        self.meta_model_type = getattr(self.engine.meta_model, 'meta_model_type', 'PCE')
        self.reg_method = (getattr(self.engine.meta_model, 'pce_reg_method', '')
                           or str(getattr(self.engine.meta_model, '_kernel_type', '') or ''))
        self.n_train = self.engine.exp_design.x.shape[0]

        _xv = getattr(self.engine.exp_design, 'x_values', None)
        if _xv is None and isinstance(getattr(self.engine.exp_design, 'y', None), dict):
            _xv = self.engine.exp_design.y.get('x_values')
        self.t_values = _xv

        self.out_names = list(self.engine.out_names)
        self.manifest = self._read_manifest()
        self.output_qoi = self._resolve_output_qoi()

        if qoi_unit is not None:
            self.qoi_unit = qoi_unit
        elif "flux" in self.output_qoi.lower():
            self.qoi_unit = "mol/(m²·year)"
        else:
            self.qoi_unit = "mol/L"

        self.scaling_config = getattr(self.engine, 'scaling_config', None)
        if self.scaling_config is not None and self.scaling_config.get('type') == 'none':
            self.scaling_config = None

        try:
            self.param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
        except Exception:
            self.param_names = []

        self.X_val: Optional[np.ndarray] = None
        self.y_pred: Optional[Dict[str, np.ndarray]] = None
        self.y_std: Optional[Dict[str, np.ndarray]] = None
        self.valid_y: Optional[Dict[str, np.ndarray]] = None
        self.metrics: Optional[Dict[str, Any]] = None
        self.sobol_indices: Optional[Dict[str, Any]] = None
        self.sampled_units: Optional[Dict[str, np.ndarray]] = None

        self._print_summary()

    def _read_manifest(self) -> Dict[str, Any]:
        """Read engine manifest or fallback to engines.json registry."""
        try:
            m = read_manifest(self.engine_path)
            if m:
                return m
            registry_path = self.engine_path.parent.parent / REGISTRY_FILENAME
            if registry_path.exists():
                registry = json.loads(registry_path.read_text(encoding="utf-8"))
                engine_dir = self.engine_path.parent.name
                for entry in registry.get("engines", {}).values():
                    if entry.get("dir") == engine_dir:
                        return entry.get("specs", {}) | {k: entry[k] for k in ("run_name", "version") if k in entry}
        except Exception:
            pass
        return {}

    def _resolve_output_qoi(self) -> str:
        qoi = self.manifest.get("output_qoi")
        return str(qoi) if qoi else "I-129"

    def _print_summary(self):
        depths_str = ', '.join(str(z) for z in self.out_names)
        n_t = len(self.t_values) if self.t_values is not None else '?'
        t_range = (f"{self.t_values[0]:.3g} – {self.t_values[-1]:.3g} yr"
                   if self.t_values is not None else 'unknown')

        print("\n" + "=" * 60)
        print("  Surrogate Engine Summary")
        print("=" * 60)
        print(f"  Method          : {self.meta_model_type} / {self.reg_method}")
        print(f"  Output QOI      : {self.output_qoi}")
        print(f"  Training points : {self.n_train}")
        print(f"  Output depths   : {depths_str}")
        print(f"  Time steps      : {n_t}  ({t_range})")
        print("=" * 60 + "\n")

    def evaluate(self, X: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Actual evaluation of the surrogate at input matrix X. Returns (y_pred, y_std) in physical units."""
        y_pred, y_std = self.engine.eval_metamodel(X)
        if self.scaling_config is not None:
            y_pred = descale_data(y_pred, self.scaling_config)
            y_std = descale_std(y_std, self.scaling_config)
        return y_pred, y_std

    def evaluate_forward(
        self,
        n_samples: int = 10000,
        sample_path: Optional[str | Path] = None,
        compute_sobol: bool = False,
    ) -> str:
        """Run Forward UQ evaluation. Returns source_name identifier."""
        if sample_path is not None:
            p = Path(sample_path).resolve()
            if not p.exists():
                raise FileNotFoundError(f"sample_path file not found: {p}")

            print(f"Loading pre-drawn samples from: {p.name}")
            if p.suffix.lower() in (".h5", ".hdf5"):
                param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
                with h5py.File(p, "r") as f:
                    X_sample, _ = read_design(f, param_names=param_names)
            else:
                X_sample = np.load(p)

            geometry_prefix = "geometry_rock_interface_"
            param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
            self.sampled_units = {
                name[len(geometry_prefix):]: X_sample[:, i]
                for i, name in enumerate(param_names)
                if name.startswith(geometry_prefix)
            } or None

            source_name = p.stem
            if n_samples is not None and n_samples != X_sample.shape[0]:
                print(f"  Note: Using {X_sample.shape[0]} samples loaded from '{p.name}' (overriding n_samples={n_samples}).")
        else:
            print(f"Drawing {n_samples} samples from prior distribution marginals...")
            X_sample = self.engine.exp_design.generate_samples(n_samples=n_samples)
            self.sampled_units = None
            source_name = "prior"

        n_loaded = X_sample.shape[0]
        print("\n" + "=" * 60)
        print(f"  Evaluating Forward UQ ({n_loaded} samples, source: {source_name})")
        print("=" * 60)

        self.X_val = X_sample
        self.y_pred, self.y_std = self.evaluate(X_sample)
        self.valid_y = None
        self.metrics = None

        if compute_sobol:
            if "pce" in self.meta_model_type.lower():
                print("\nComputing Sobol sensitivity indices (PCE analytical)...")
                try:
                    from src_surrogates.bayesvalidrox import Sobol
                    sobol = Sobol(self.engine)
                    self.sobol_indices = sobol.calc_indices(plot_type='line', save=False, plot=False)
                    print("  Sobol indices computed successfully.")
                except Exception as exc:
                    print(f"  WARNING: Failed to compute Sobol indices: {exc}")
                    self.sobol_indices = None
            else:
                print(f"  Note: Sobol indices calculation skipped (engine is {self.meta_model_type}, not PCE).")
                self.sobol_indices = None
        else:
            self.sobol_indices = None

        return source_name

    def evaluate_validation(
        self,
        samples_path: Optional[str | Path] = None,
        save_metrics: bool = True,
    ) -> str:
        """Run Validation evaluation against reference OGS model runs. Returns source_name."""
        val_path = samples_path
        if val_path is None:
            validated_on = self.manifest.get("validated_on")
            if validated_on:
                val_path = Path(validated_on)
                if not val_path.exists():
                    val_path = None
            if val_path is None:
                raise ValueError("No validation file specified and none found in engine manifest.")

        p = Path(val_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Validation file not found: {p}")

        print("\n" + "=" * 60)
        print(f"  Evaluating Validation against: {p.name}")
        print("=" * 60)

        param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
        specs = self.manifest.get("specs") or {}
        qoi_floor = self.manifest.get("qoi_floor")
        if qoi_floor is None:
            qoi_floor = specs.get("qoi_floor")
        t_interest = list(self.t_values) if self.t_values is not None else None

        self.X_val, self.valid_y, _, _ = _load_data(
            p,
            output_qoi=self.output_qoi,
            z_interest=self.out_names,
            t_interest=t_interest,
            param_names=param_names,
            qoi_floor=qoi_floor,
        )

        geometry_prefix = "geometry_rock_interface_"
        self.sampled_units = {
            name[len(geometry_prefix):]: self.X_val[:, i]
            for i, name in enumerate(param_names)
            if name.startswith(geometry_prefix)
        } or None

        # Evaluate surrogate on validation inputs
        self.y_pred, self.y_std = self.evaluate(self.X_val)

        print("Computing validation error metrics (RMSE, R2, NSE, Pearson-R, quantile errors, P95 coverage)...")
        self.metrics = _validation.validation_error(
            true_y=self.valid_y, sim_y=self.y_pred, sim_std=self.y_std,
            std_metrics=True
        )

        return p.stem

    def save_evaluations(
        self,
        mode: str = "forward_uq",
        source_name: Optional[str] = None,
        version: Optional[str] = None,
        output_dir: Optional[str | Path] = None,
    ) -> Tuple[Path, Path]:
        """Save evaluations to HDF5. Creates dedicated evaluation folder.

        Returns (h5_path, eval_dir).
        """
        if self.X_val is None or self.y_pred is None:
            raise ValueError("No evaluations available to save. Call evaluate_forward() or evaluate_validation() first.")

        n_samples, n_params = self.X_val.shape
        engine_dir = self.engine_path.parent
        engine_v = engine_dir.name

        mode_tag = "val" if (mode and "val" in str(mode).lower()) else "fwd"
        if source_name is None:
            source_tag = "validation" if mode_tag == "val" else "prior"
        else:
            raw_tag = Path(source_name).stem
            # Strip verbose redundant substrings like 'results_with_sample_'
            clean_tag = re.sub(r"results_with_sample_?", "", raw_tag)
            # Remove redundant 'size<N>' since '_n<N>' is appended at the end
            clean_tag = re.sub(r"_?size\d+_?", "_", clean_tag)
            clean_tag = re.sub(r"_+", "_", clean_tag).strip("_")
            source_tag = clean_tag or raw_tag

        eval_tag = f"eval_{mode_tag}_{source_tag}_n{n_samples}"

        if output_dir is not None:
            eval_dir = Path(output_dir)
        elif version is not None and str(version).strip():
            eval_dir = engine_dir / "evaluations" / str(version).strip()
        else:
            # Auto-generated metadata tag
            eval_dir = engine_dir / "evaluations" / eval_tag

        eval_dir.mkdir(parents=True, exist_ok=True)
        h5_path = eval_dir / f"{eval_tag}.h5"

        print(f"Saving surrogate evaluations to: {h5_path}")
        with h5py.File(h5_path, "w") as f:
            # Root metadata
            f.attrs["case"] = str(self.manifest.get("case", ""))
            f.attrs["engine_name"] = str(engine_v)
            f.attrs["meta_model_type"] = str(self.meta_model_type)
            f.attrs["output_qoi"] = str(self.output_qoi)
            f.attrs["qoi_unit"] = str(self.qoi_unit)
            f.attrs["unit_factor"] = float(self.unit_factor)
            f.attrs["mode"] = "validation" if mode_tag == "val" else "forward_uq"
            f.attrs["source_name"] = str(source_tag)
            f.attrs["n_samples"] = int(n_samples)
            f.attrs["n_params"] = int(n_params)
            f.attrs["version"] = str(version) if version else eval_tag
            f.attrs["timestamp"] = datetime.now().isoformat()

            # Inputs
            grp_in = f.create_group("inputs")
            grp_in.create_dataset("X", data=self.X_val, compression="gzip", compression_opts=4)

            param_names = self.param_names or [f"param_{i}" for i in range(n_params)]
            str_dtype = h5py.string_dtype(encoding='utf-8')
            grp_in.create_dataset("parameter_names", data=np.array(param_names, dtype=object), dtype=str_dtype)

            if self.sampled_units:
                grp_su = grp_in.create_group("sampled_units")
                for u_name, u_arr in self.sampled_units.items():
                    grp_su.create_dataset(str(u_name), data=np.asarray(u_arr), compression="gzip", compression_opts=4)

            # Coordinates
            grp_coord = f.create_group("coordinates")
            if self.t_values is not None:
                grp_coord.create_dataset("time", data=np.asarray(self.t_values))
            out_strs = [str(z) for z in self.out_names]
            grp_coord.create_dataset("depths", data=np.array(out_strs, dtype=object), dtype=str_dtype)

            # Outputs
            grp_out = f.create_group("outputs")
            grp_pred = grp_out.create_group("y_pred")
            for k, arr in self.y_pred.items():
                grp_pred.create_dataset(str(k), data=np.asarray(arr), compression="gzip", compression_opts=4)

            if self.y_std is not None:
                grp_std = grp_out.create_group("y_std")
                for k, arr in self.y_std.items():
                    grp_std.create_dataset(str(k), data=np.asarray(arr), compression="gzip", compression_opts=4)

            # If validation: save reference runs and pre-computed criteria
            if mode_tag == "val" and self.valid_y is not None:
                grp_val = grp_out.create_group("valid_y")
                for k, arr in self.valid_y.items():
                    grp_val.create_dataset(str(k), data=np.asarray(arr), compression="gzip", compression_opts=4)

                if self.metrics is not None:
                    grp_met = f.create_group("metrics")
                    for m_name, m_dict in self.metrics.items():
                        if isinstance(m_dict, dict):
                            grp_sub = grp_met.create_group(str(m_name))
                            for k, v in m_dict.items():
                                grp_sub.create_dataset(str(k), data=np.asarray(v))

            # If sensitivity was computed: save Sobol indices
            if self.sobol_indices is not None:
                grp_sens = f.create_group("sensitivity")
                for order in ("ST", "S1"):
                    grp_order = grp_sens.create_group(order)
                    for k in self.sobol_indices:
                        if isinstance(self.sobol_indices[k], dict) and order in self.sobol_indices[k]:
                            grp_k = grp_order.create_group(str(k))
                            for p_name, vals in self.sobol_indices[k][order].items():
                                grp_k.create_dataset(str(p_name), data=np.asarray(vals))

        # Save external metrics files for quick inspection
        if mode_tag == "val" and self.metrics is not None:
            self._save_metrics_files(eval_dir)

        print(f"Evaluations successfully saved to: {h5_path}")
        return h5_path, eval_dir

    # Metrics written to the metrics files, in column order. "P95" is the
    # fraction of reference values inside the surrogate's own 95% interval; it
    # is only available when the surrogate returns a predictive std.
    _METRIC_COLUMNS = ("r2", "rmse", "pearson_r", "nse", "mean_error", "std_error",
                       "q05_error", "q50_error", "q95_error", "P95")

    def _metric_values(self, name: str, key: str) -> np.ndarray:
        """Per-time-step values of one metric for one output, NaN if not computed."""
        values = (self.metrics.get(name) or {}).get(key)
        if values is None:
            return np.full(len(np.asarray(self.metrics['r2'][key])), np.nan)
        return np.asarray(values, dtype=float)

    def _save_metrics_files(self, eval_dir: Path):
        """Save validation_metrics.txt, .csv and .json (averaged over output
        times), and validation_metrics_per_time.csv (one row per output and time)."""
        if self.metrics is None or self.y_pred is None:
            return

        json_dict = {}
        csv_lines = ["output," + ",".join(self._METRIC_COLUMNS)]
        header = (f"{'Output':<20} {'R2':>8} {'RMSE':>12} {'Pearson-R':>12} {'NSE':>8} {'Mean Err':>12} {'Std Err':>10}"
                  f" {'Q05 Err':>10} {'Q50 Err':>10} {'Q95 Err':>10} {'P95 cov':>8}")
        txt_lines = [
            "=" * 60,
            "  Validation Error Metrics (averaged over output times)",
            "=" * 60,
            header,
            "-" * len(header),
        ]

        def _mean_over_times(values: np.ndarray) -> float:
            finite = values[~np.isnan(values)]
            return float(finite.mean()) if finite.size else float("nan")

        for key in self.y_pred:
            means = {m: _mean_over_times(self._metric_values(m, key)) for m in self._METRIC_COLUMNS}

            json_dict[key] = means
            csv_lines.append(f"{key},{means['r2']:.6f},{means['rmse']:.6e},{means['pearson_r']:.6f},{means['nse']:.6f},"
                             f"{means['mean_error']:.6e},{means['std_error']:.6e},{means['q05_error']:.6e},"
                             f"{means['q50_error']:.6e},{means['q95_error']:.6e},{means['P95']:.6f}")
            txt_lines.append(f"{key:<20} {means['r2']:>8.4f} {means['rmse']:>12.4e} {means['pearson_r']:>12.4f} "
                             f"{means['nse']:>8.4f} {means['mean_error']:>12.4e} {means['std_error']:>10.4e} "
                             f"{means['q05_error']:>10.4e} {means['q50_error']:>10.4e} {means['q95_error']:>10.4e} "
                             f"{means['P95']:>8.4f}")

        # The averages above hide the time at which a threshold is approached, so
        # the metrics are also written for every output time.
        per_time_lines = ["output,time," + ",".join(self._METRIC_COLUMNS)]
        for key in self.y_pred:
            columns = [self._metric_values(m, key) for m in self._METRIC_COLUMNS]
            n_obs = len(columns[0])
            times = (np.asarray(self.t_values) if self.t_values is not None and len(self.t_values) == n_obs
                     else np.arange(n_obs))
            for j in range(n_obs):
                per_time_lines.append(f"{key},{times[j]:.6e}," + ",".join(f"{col[j]:.6e}" for col in columns))

        (eval_dir / "validation_metrics.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
        (eval_dir / "validation_metrics.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
        (eval_dir / "validation_metrics.json").write_text(json.dumps(json_dict, indent=2) + "\n", encoding="utf-8")
        (eval_dir / "validation_metrics_per_time.csv").write_text("\n".join(per_time_lines) + "\n", encoding="utf-8")
