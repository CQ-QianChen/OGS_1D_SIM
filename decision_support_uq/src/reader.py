"""
reader.py - SurrogateReader: load a trained engine, validate it and make the plots.
Training settings (method, size, times, depths) are read from the engine and
its manifest.

    reader = SurrogateReader("output/<Case>/surrogate_results/engine_v1/engine.pkl")
    reader.load_validation("output/<Case>/model_results/<validation>.h5")
    reader.plot_scatter()
    reader.plot_timeseries(z_interest=['Host_rock_top'])
    reader.plot_sobol()
"""

import re
import sys
import joblib
import yaml
import numpy as np
from pathlib import Path

# needs the repo root on sys.path
from src_surrogates import validation as _validation
from src_surrogates.scaling import descale_data, descale_std

try:
    from . import plots as _plots
except ImportError:
    _plots = None

try:
    from . import report as _report
except ImportError:
    _report = None

from src_surrogates.data_io import load_and_extract_data as _load_data


class SurrogateReader:
    """Load a trained engine and give access to its metrics and plots."""


    @staticmethod
    def validate_subset(requested, available, label="depth", tol=1.0):
        """Raise if a requested depth/time is not in `available`.

        Numbers match within tol (1 m by default), because depths are snapped to
        the nearest mesh node when the data is read. Names must match exactly.
        """
        if requested is None:
            return

        def _num(v):
            try:
                return float(v)
            except (ValueError, TypeError):
                return None

        def _matches(r, a):
            rn, an = _num(r), _num(a)
            if rn is not None and an is not None:
                return abs(rn - an) <= tol
            return str(r) == str(a)

        missing = [r for r in requested
                   if not any(_matches(r, a) for a in available)]
        if missing:
            raise ValueError(
                f"Requested {label}(s) {missing} were not in the trained set "
                f"(within {tol}).\n"
                f"Available {label}s: {sorted(str(a) for a in available)}\n"
                f"Depths are snapped to the nearest mesh node, so ask for a "
                f"depth close to one of the above."
            )

    def __init__(self, engine_path, config_path=None, qoi_unit=None, unit_factor=1.0, paper_mode=True):
        """Load the engine and read its metadata.

        config_path is only needed for the stratigraphy plots.
        qoi_unit: None -> auto-detect (mol/(m²·year) for flux, mol/L for concentration).
        unit_factor: multiplier applied to simulation and surrogate outputs (e.g. area/inventory).
        paper_mode: True -> normal paper size (Overleaf publication-ready, ~6.8 in textwidth); False -> widescreen dashboard.
        """
        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"Engine file not found: {self.engine_path}")

        self.unit_factor = float(unit_factor) if unit_factor is not None else 1.0
        self.paper_mode = bool(paper_mode)

        print(f"Loading engine from: {self.engine_path}")
        self.engine = joblib.load(self.engine_path)
        print("Engine loaded.")

        # --- metadata stored on the engine ---
        self.meta_model_type = getattr(self.engine.meta_model, 'meta_model_type', 'PCE')
        # GPs have no pce_reg_method, so show the kernel
        self.reg_method      = (getattr(self.engine.meta_model, 'pce_reg_method', '')
                                or str(getattr(self.engine.meta_model,
                                               '_kernel_type', '') or ''))
        self.n_train         = self.engine.exp_design.x.shape[0]
        # x_values is in exp_design.y or exp_design.x_values; old pkls may have neither
        _xv = getattr(self.engine.exp_design, 'x_values', None)
        if _xv is None:
            _xv = self.engine.exp_design.y.get('x_values') if isinstance(self.engine.exp_design.y, dict) else None
        if _xv is None:
            import warnings
            warnings.warn(
                "t_values (x_values) not found in engine — time-series plots will fail. "
                "Re-train the surrogate with the current runner.py to fix this.",
                UserWarning
            )
        self.t_values = _xv
        # output keys, e.g. ['-225.0', '-250.0']
        self.out_names       = self.engine.out_names
        self.z_interest      = []
        for k in self.out_names:
            try:
                self.z_interest.append(float(k))
            except ValueError:
                self.z_interest.append(k)

        # output_qoi is not on the engine: read it from the manifest
        self.manifest   = self._read_manifest()
        self.output_qoi = self._resolve_output_qoi()

        # default output folder: the engine's folder
        self.output_dir = self.engine_path.parent

        # only needed for the stratigraphy column
        self.base_config = None
        if config_path is not None:
            with open(config_path) as f:
                self.base_config = yaml.safe_load(f)

        if qoi_unit is not None:
            self.qoi_unit = qoi_unit
        elif "flux" in self.output_qoi.lower():
            self.qoi_unit = "mol/(m²·year)"
        else:
            self.qoi_unit = "mol/L"

        # plot options, set by plot_surrogate.py; empty = defaults
        self.plots = {}

        # output scaling saved on the engine
        self.scaling_config = getattr(self.engine, 'scaling_config', None)
        if self.scaling_config is not None and self.scaling_config.get('type') == 'none':
            self.scaling_config = None

        # set by load_validation() or forward_uq()
        self.X_val        = None   # input samples
        self.valid_y      = None   # OGS outputs (None after forward_uq)
        self.y_pred       = None   # surrogate mean
        self.y_std        = None   # surrogate std
        self.metrics      = None   # validation metrics (None after forward_uq)
        self.t_mask       = None   # time steps kept (t_start)
        self.t_start      = None
        self.sampled_units = None  # per-sample boundary depths (moving boundary)
        # marginal parameter names from input object
        try:
            self.param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
        except Exception:
            self.param_names = []

        self._print_summary()

    def evaluate(self, X):
        """Evaluate the surrogate at X. Returns (y_pred, y_std) in physical/display units."""
        y_pred, y_std = self.engine.eval_metamodel(X)
        if self.scaling_config is not None:
            y_pred = descale_data(y_pred, self.scaling_config)
            y_std = descale_std(y_std, self.scaling_config)
        if getattr(self, "unit_factor", 1.0) != 1.0:
            factor = self.unit_factor
            y_pred = {k: v * factor for k, v in y_pred.items()}
            y_std = {k: v * factor for k, v in y_std.items()}
        return y_pred, y_std

    def apply_unit_conversion(self, factor=1.0, unit_name=None):
        """Apply unit conversion or scaling to loaded data and display units."""
        if unit_name is not None:
            self.qoi_unit = unit_name
        current_factor = getattr(self, "unit_factor", 1.0)
        if factor != current_factor:
            scale = factor / current_factor
            self.unit_factor = factor
            if self.y_pred is not None:
                self.y_pred = {k: v * scale for k, v in self.y_pred.items()}
            if self.y_std is not None:
                self.y_std = {k: v * scale for k, v in self.y_std.items()}
            if self.valid_y is not None:
                self.valid_y = {k: v * scale for k, v in self.valid_y.items()}
            if self.metrics is not None and self.valid_y is not None and self.y_pred is not None and _validation is not None:
                self.metrics = _validation.validation_error(
                    true_y=self.valid_y, sim_y=self.y_pred, sim_std=self.y_std,
                    std_metrics=True
                )

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _read_manifest(self):
        """Manifest of this engine, or {}.

        Reads engine.pkl.manifest.json, or else the entry in engines.json (for a
        run that stopped before the manifest was written).
        """
        try:
            from src_surrogates.manifest import read_manifest, REGISTRY_FILENAME
            m = read_manifest(self.engine_path)
            if m:
                return m
            # fall back to engines.json
            registry_path = self.engine_path.parent.parent / REGISTRY_FILENAME
            if registry_path.exists():
                import json as _json
                registry = _json.loads(registry_path.read_text())
                engine_dir = self.engine_path.parent.name
                for entry in registry.get("engines", {}).values():
                    if entry.get("dir") == engine_dir:
                        return entry.get("specs", {}) | {k: entry[k] for k in ("run_name", "version") if k in entry}
        except Exception:
            pass
        return {}

    def _resolve_output_qoi(self):
        """output_qoi from the manifest, or default to 'I-129'."""
        qoi = self.manifest.get("output_qoi")
        if qoi:
            return qoi
        return "I-129"

    def _print_summary(self):
        """Print a short summary of the loaded engine."""
        depths_str = ', '.join(f"{z:.1f} m" if isinstance(z, (int, float)) else str(z) for z in self.z_interest)
        n_t     = len(self.t_values) if self.t_values is not None else '?'
        t_range = (f"{self.t_values[0]:.3g} – {self.t_values[-1]:.3g} yr"
                   if self.t_values is not None else 'unknown')

        print("\n" + "=" * 60)
        print("  Surrogate summary")
        print("=" * 60)
        print(f"  Method          : {self.meta_model_type} / {self.reg_method}")
        print(f"  Output QOI      : {self.output_qoi}")
        print(f"  Training points : {self.n_train}")
        print(f"  Output depths   : {depths_str}")
        print(f"  Time steps      : {n_t}  ({t_range})")
        print("=" * 60 + "\n")

    def _require_prediction(self):
        """Raise if the surrogate has not been evaluated yet."""
        if self.y_pred is None:
            raise RuntimeError(
                "Surrogate has not been evaluated yet.\n"
                "Call load_validation() or forward_uq() first."
            )

    def _require_validation(self):
        """Raise if load_validation() has not been called."""
        self._require_prediction()
        if self.valid_y is None:
            raise RuntimeError(
                "This plot needs reference OGS data.\n"
                "Call load_validation() instead of forward_uq()."
            )

    def _resolve_output_dir(self, output_dir):
        """output_dir as a Path; the engine folder by default."""
        d = Path(output_dir) if output_dir is not None else self.output_dir
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _check_plots_available(self):
        if _plots is None:
            raise ImportError(
                "plots module could not be imported. "
                "Make sure the workflow_ogs directory is on sys.path."
            )

    def _require_base_config(self):
        """Raise if config_path was not given (needed for the stratigraphy)."""
        if self.base_config is None:
            raise RuntimeError(
                "base_config is not loaded. "
                "Pass config_path when creating SurrogateReader."
            )

    def _z_for_plot(self, z_interest):
        """Depths to plot: the argument, else plots.z_interest, else all."""
        z = z_interest if z_interest is not None else (self.plots.get("z_interest") or self.z_interest)
        if isinstance(z, (str, int, float, np.number)):
            return [z]
        return z

    def _check_plot_volume(self, plot_name, count, threshold=50):
        """Warn if a configuration would generate a massive number of figures."""
        if count > threshold:
            import warnings
            warnings.warn(
                f"Plot '{plot_name}' will generate {count} PNG files. "
                f"Consider narrowing z_interest or t_interest in config.",
                UserWarning,
                stacklevel=2,
            )

    def _emit(self, paths, show=None):
        """Print each saved path, show it if `show` is given, return the paths."""
        flat_paths = []
        if paths is not None:
            raw_list = paths if isinstance(paths, (list, tuple)) else [paths]
            for item in raw_list:
                if isinstance(item, (list, tuple)):
                    flat_paths.extend([p for p in item if p is not None])
                elif item is not None:
                    flat_paths.append(item)
        for path in flat_paths:
            print(f"  Saved: {path}")
            if callable(show):
                show(path)
        return flat_paths

    @property
    def plot_format(self):
        val = self.plots.get("plot_format")
        if val is None:
            val = getattr(self, "_plot_format", ["png"])
        if isinstance(val, str):
            val = [val]
        return [str(f).lower().lstrip(".") for f in val]

    @plot_format.setter
    def plot_format(self, val):
        self._plot_format = val

    @property
    def dpi(self):
        val = self.plots.get("dpi")
        if val is None:
            val = getattr(self, "_dpi", 300)
        return int(val) if val is not None else 300

    @dpi.setter
    def dpi(self, val):
        self._dpi = val

    # ------------------------------------------------------------------ #
    #  Validation                                                          #
    # ------------------------------------------------------------------ #

    def load_validation(self, validation_path=None, t_start=None):
        """Load validation data, evaluate the surrogate on it and print the metrics.

        Uses validation_path if given, else the validation data saved in the
        engine at training time, else raises.
        t_start: time steps before this are left out of metrics and plots
        (early steps with zero concentration blow up the metrics).
        """
        if _load_data is None:
            raise ImportError(
                "ogs_bvr_adapter could not be imported. "
                "Make sure the workflow_ogs directory is on sys.path."
            )

        if validation_path is not None:
            vpath = Path(validation_path)
            if not vpath.exists():
                raise FileNotFoundError(f"Validation file not found: {vpath}")
            if vpath.suffix.lower() in (".h5", ".hdf5"):
                import h5py
                with h5py.File(vpath, "r") as f:
                    if "outputs/y_pred" in f or ("outputs" in f and "y_pred" in f["outputs"]):
                        return self.load_evaluations(vpath)
            print(f"Loading validation data from: {vpath}")
            # column order must match the engine's input space
            param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
            # same qoi_floor as in training
            specs = self.manifest.get("specs") or {}
            qoi_floor = self.manifest.get("qoi_floor")
            if qoi_floor is None:
                qoi_floor = specs.get("qoi_floor")
            # use the engine's time steps, so the shapes match
            t_interest = (list(self.t_values) if self.t_values is not None
                          else None)
            self.X_val, self.valid_y, _, _ = _load_data(
                vpath, self.output_qoi, z_interest=self.z_interest,
                t_interest=t_interest,
                param_names=param_names, qoi_floor=qoi_floor
            )
            # per-sample boundary depths {name: array(n_samples)}, for the hatched
            # bands in moving-boundary cases. Empty for fixed geometry.
            geometry_prefix = "geometry_rock_interface_"
            self.sampled_units = {
                name[len(geometry_prefix):]: self.X_val[:, i]
                for i, name in enumerate(param_names)
                if name.startswith(geometry_prefix)
            } or None
            print(f"  {self.X_val.shape[0]} validation samples loaded.")

        elif (hasattr(self.engine.exp_design, 'x_valid') and
              self.engine.exp_design.x_valid is not None):
            # validation data saved in the engine at training time
            print("No validation path given — using validation data stored in the engine.")
            self.X_val   = self.engine.exp_design.x_valid
            # back to physical units
            if self.scaling_config is not None:
                self.valid_y = descale_data(self.engine.exp_design.y_valid, self.scaling_config)
            else:
                self.valid_y = self.engine.exp_design.y_valid
            print(f"  {self.X_val.shape[0]} validation samples loaded from engine.")

        else:
            raise ValueError(
                "No validation data available.\n"
                "Options:\n"
                "  • Pass a .npz path to load_validation(validation_path=...)\n"
                "  • Include validation_path in train_surrogate() so it is saved "
                "inside the engine\n"
                "  • Use forward_uq() for plots that don't need reference data"
            )

        # Scale valid_y to display units if unit_factor is set
        if getattr(self, "unit_factor", 1.0) != 1.0 and self.valid_y is not None:
            factor = self.unit_factor
            self.valid_y = {k: v * factor for k, v in self.valid_y.items()}

        # time mask; keeps all steps if t_start is None
        self.t_start = t_start
        if t_start is not None and self.t_values is not None:
            self.t_mask = self.t_values >= t_start
            n_kept  = int(self.t_mask.sum())
            n_total = len(self.t_values)
            t_kept_max = self.t_values[self.t_mask][-1]
            print(f"  t_start={t_start:.3g} yr — keeping {n_kept}/{n_total} time steps "
                  f"(dropping {n_total - n_kept} early steps from metrics and plots).")
            print(f"  Active time range : {t_start:.3g} – {t_kept_max:.3g} yr")
        else:
            self.t_mask = None

        print("Evaluating surrogate on validation data...")
        self.y_pred, self.y_std = self.evaluate(self.X_val)

        print("Computing validation metrics...")
        self.metrics = _validation.validation_error(
            true_y=self.valid_y, sim_y=self.y_pred, sim_std=self.y_std,
            std_metrics=True
        )
        self._print_metrics()

    def _print_metrics(self):
        """Print the metrics table (nanmean over the kept time steps)."""
        mask_label = (f"t >= {self.t_start:.3g} yr" if self.t_start is not None
                      else "all time steps")
        print(f"\nValidation metrics (nanmean over {mask_label}):")
        header = (f"{'Output':<20} {'R2':>8} {'RMSE':>12} "
                  f"{'Pearson-R':>12} {'NSE':>8} {'Mean Err':>12} {'Std Err':>10}")
        print(header)
        print("-" * len(header))
        for key in self.y_pred:
            r2        = self._masked_mean(self.metrics['r2'][key])
            rmse      = self._masked_mean(self.metrics['rmse'][key])
            nse       = self._masked_mean(self.metrics['nse'][key])
            pearson_r = self._masked_mean(self.metrics['pearson_r'][key])
            mean_err  = self._masked_mean(self.metrics['mean_error'][key])
            std_err   = self._masked_mean(self.metrics['std_error'][key])
            print(f"{key:<20} {r2:>8.4f} {rmse:>12.4e} {pearson_r:>12.4f} "
                  f"{nse:>8.4f} {mean_err:>12.4e} {std_err:>10.4e}")
        print()

    # ------------------------------------------------------------------ #
    #  Forward UQ (no validation data needed)                             #
    # ------------------------------------------------------------------ #

    def forward_uq(self, n=10000, preserve_validation=False):
        """Draw n samples from the prior and evaluate the surrogate on them.

        For when there is no validation set. Scatter and distribution plots need
        OGS data, so they are skipped afterwards.
        """
        if not preserve_validation or self.valid_y is None:
            print("No validation data provided — scatter and distribution plots will be skipped.")
        print(f"Running forward UQ: generating {n} prior samples from the prior and evaluating the surrogate...")
        X_sample = self.engine.exp_design.generate_samples(n_samples=n)
        self.y_pred, self.y_std = self.evaluate(X_sample)
        self.X_val   = X_sample
        if not preserve_validation:
            self.valid_y = None
            self.metrics = None
        print("Forward UQ complete. Available plots: timeseries, Sobol heatmap, surrogate uncertainty.")

    # ------------------------------------------------------------------ #
    #  Evaluations I/O (HDF5)                                             #
    # ------------------------------------------------------------------ #

    def save_evaluations(self, output_dir=None, mode="forward_uq", source_name=None, filepath=None):
        """Save input samples, surrogate predictions (mean and std), and coordinates to an HDF5 (.h5) file.

        Creates an isolated evaluation subfolder and returns (h5_path, eval_dir).
        """
        import h5py
        from datetime import datetime

        if self.X_val is None or self.y_pred is None:
            raise ValueError("No evaluations available to save. Run evaluate(), load_validation(), or forward_uq() first.")

        n_samples, n_params = self.X_val.shape
        engine_dir = self.engine_path.parent
        engine_v = engine_dir.name  # e.g. "engine_v1"
        eval_v = engine_v.replace("engine_", "evaluations_") if "engine_" in engine_v else f"evaluations_{engine_v}"

        mode_tag = "val" if (mode and "val" in str(mode).lower()) else "fwd"
        if source_name is None:
            source_tag = "validation" if mode_tag == "val" else "prior"
        else:
            source_tag = Path(source_name).stem

        eval_tag = f"eval_{mode_tag}_{source_tag}_n{n_samples}"

        if filepath is not None:
            h5_path = Path(filepath)
            eval_dir = h5_path.parent
        elif output_dir is not None:
            eval_dir = Path(output_dir)
            h5_path = eval_dir / f"{eval_tag}.h5"
        else:
            # Place in evaluations_v{version} / {eval_tag}
            eval_dir = engine_dir / eval_v / eval_tag
            h5_path = eval_dir / f"{eval_tag}.h5"

        eval_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving surrogate evaluations to: {h5_path}")
        with h5py.File(h5_path, "w") as f:
            # Root metadata (metrics are NOT saved to h5 per design)
            f.attrs["case"] = str(self.manifest.get("case", ""))
            f.attrs["engine_name"] = str(engine_v)
            f.attrs["meta_model_type"] = str(self.meta_model_type)
            f.attrs["output_qoi"] = str(self.output_qoi)
            f.attrs["qoi_unit"] = str(self.qoi_unit)
            f.attrs["unit_factor"] = float(self.unit_factor)
            f.attrs["mode"] = str(mode_tag)
            f.attrs["source_name"] = str(source_tag)
            f.attrs["n_samples"] = int(n_samples)
            f.attrs["n_params"] = int(n_params)
            f.attrs["timestamp"] = datetime.now().isoformat()

            # Inputs
            grp_in = f.create_group("inputs")
            grp_in.create_dataset("X", data=self.X_val, compression="gzip", compression_opts=4)
            param_names = getattr(self, "param_names", None)
            if not param_names:
                try:
                    param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
                except Exception:
                    param_names = [f"param_{i}" for i in range(n_params)]
            str_dtype = h5py.string_dtype(encoding='utf-8')
            grp_in.create_dataset("parameter_names", data=np.array(param_names, dtype=object), dtype=str_dtype)

            if getattr(self, "sampled_units", None):
                grp_su = grp_in.create_group("sampled_units")
                for u_name, u_arr in self.sampled_units.items():
                    grp_su.create_dataset(str(u_name), data=np.asarray(u_arr), compression="gzip", compression_opts=4)

            # Coordinates
            grp_coord = f.create_group("coordinates")
            if self.t_values is not None:
                grp_coord.create_dataset("time", data=np.asarray(self.t_values))
            if self.z_interest is not None:
                z_strs = [str(z) for z in self.z_interest]
                grp_coord.create_dataset("depths", data=np.array(z_strs, dtype=object), dtype=str_dtype)

            # Outputs
            grp_out = f.create_group("outputs")
            grp_pred = grp_out.create_group("y_pred")
            for k, arr in self.y_pred.items():
                grp_pred.create_dataset(str(k), data=np.asarray(arr), compression="gzip", compression_opts=4)

            if self.y_std is not None:
                grp_std = grp_out.create_group("y_std")
                for k, arr in self.y_std.items():
                    grp_std.create_dataset(str(k), data=np.asarray(arr), compression="gzip", compression_opts=4)

            first_k = next(iter(self.y_pred)) if self.y_pred else None
            has_matching_val = (
                self.valid_y is not None
                and first_k is not None
                and first_k in self.valid_y
                and len(self.valid_y[first_k]) == len(self.y_pred[first_k])
            )
            if mode_tag == "val" and has_matching_val:
                grp_val = grp_out.create_group("valid_y")
                for k, arr in self.valid_y.items():
                    grp_val.create_dataset(str(k), data=np.asarray(arr), compression="gzip", compression_opts=4)

        print(f"Evaluations successfully saved to: {h5_path}")
        return h5_path, eval_dir

    def load_evaluations(self, filepath):
        """Load input samples, surrogate predictions (mean and std), and coordinates
        from a pre-saved HDF5 (.h5) evaluation file, bypassing surrogate evaluation.

        If valid_y is present in the file, metrics are recomputed automatically.
        """
        import h5py
        h5_path = Path(filepath)
        if not h5_path.exists():
            raise FileNotFoundError(f"Evaluation file not found: {h5_path}")

        print(f"Loading surrogate evaluations from: {h5_path}")
        with h5py.File(h5_path, "r") as f:
            # Inputs
            self.X_val = f["inputs/X"][:]
            if "inputs/parameter_names" in f:
                self.param_names = [
                    n.decode('utf-8') if isinstance(n, bytes) else str(n)
                    for n in f["inputs/parameter_names"][:]
                ]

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
            if "coordinates/depths" in f:
                raw_z = [
                    n.decode('utf-8') if isinstance(n, bytes) else str(n)
                    for n in f["coordinates/depths"][:]
                ]
                self.z_interest = []
                for z in raw_z:
                    try:
                        self.z_interest.append(float(z))
                    except ValueError:
                        self.z_interest.append(z)

            # Outputs
            self.y_pred = {
                k: f["outputs/y_pred"][k][:]
                for k in f["outputs/y_pred"]
            }

            if "outputs/y_std" in f:
                self.y_std = {
                    k: f["outputs/y_std"][k][:]
                    for k in f["outputs/y_std"]
                }
            else:
                self.y_std = None

            if "outputs/valid_y" in f:
                self.valid_y = {
                    k: f["outputs/valid_y"][k][:]
                    for k in f["outputs/valid_y"]
                }
            else:
                self.valid_y = None

            # Attributes
            mode = f.attrs.get("mode", "fwd")
            if "output_qoi" in f.attrs and not getattr(self, "output_qoi", None):
                self.output_qoi = str(f.attrs["output_qoi"])
            if "qoi_unit" in f.attrs and not getattr(self, "qoi_unit", None):
                self.qoi_unit = str(f.attrs["qoi_unit"])

        n_samples = self.X_val.shape[0]
        n_depths = len(self.y_pred)
        print(f"  Loaded {n_samples} samples across {n_depths} depths (mode: {mode}).")

        # If reference validation data is present and sample counts match, compute validation metrics
        first_k = next(iter(self.y_pred)) if self.y_pred else None
        has_matching_val = (
            self.valid_y is not None
            and first_k is not None
            and first_k in self.valid_y
            and len(self.valid_y[first_k]) == len(self.y_pred[first_k])
        )
        if has_matching_val:
            print("Computing validation metrics from loaded evaluation data...")
            self.metrics = _validation.validation_error(
                true_y=self.valid_y, sim_y=self.y_pred, sim_std=self.y_std,
                std_metrics=True
            )
            self._print_metrics()
        else:
            if self.valid_y is not None and first_k is not None and first_k in self.valid_y:
                print(f"  Note: valid_y has {len(self.valid_y[first_k])} reference samples, "
                      f"while y_pred has {len(self.y_pred[first_k])} samples (validation metrics skipped).")
                self.valid_y = None
            self.metrics = None

        self._from_saved_eval = True
        return mode

    # ------------------------------------------------------------------ #
    #  Metric helpers                                                      #
    # ------------------------------------------------------------------ #

    def _masked_mean(self, arr):
        """nanmean over the kept time steps."""
        v = np.asarray(arr)
        if self.t_mask is not None:
            v = v[self.t_mask]
        return np.nanmean(v)

    def _metric_rows(self):
        """(rows, mask_label). One row per depth:
        (key, r2, rmse, pearson_r, nse, mean_err, std_err)."""
        self._require_validation()
        mask_label = (f"t >= {self.t_start:.3g} yr" if self.t_start is not None
                      else "all time steps")
        rows = []
        for key in self.y_pred:
            rows.append((
                key,
                self._masked_mean(self.metrics['r2'][key]),
                self._masked_mean(self.metrics['rmse'][key]),
                self._masked_mean(self.metrics['pearson_r'][key]),
                self._masked_mean(self.metrics['nse'][key]),
                self._masked_mean(self.metrics['mean_error'][key]),
                self._masked_mean(self.metrics['std_error'][key]),
            ))
        return rows, mask_label

    def _key_depth_label(self):
        """First output depth / boundary label."""
        return self.out_names[0] if self.out_names else "depth"

    # ------------------------------------------------------------------ #
    #  Plotting wrappers                                                   #
    # ------------------------------------------------------------------ #

    def save_metrics(self, output_dir=None):
        """Write validation_metrics.txt and validation_metrics.csv (t_start
        applied). Returns (txt_path, csv_path).
        """
        self._require_validation()
        d = self._resolve_output_dir(output_dir)

        rows, mask_label = self._metric_rows()

        header = (f"{'Output':<20} {'R2':>8} {'RMSE':>12} "
                  f"{'Pearson-R':>12} {'NSE':>8} {'Mean Err':>12} {'Std Err':>10}")
        separator = "-" * len(header)

        # --- txt ---
        depths_str = ', '.join(f"{z:.1f} m" if isinstance(z, (int, float)) else str(z) for z in self.z_interest)
        n_t     = len(self.t_values) if self.t_values is not None else '?'
        t_range = (f"{self.t_values[0]:.3g} – {self.t_values[-1]:.3g} yr"
                   if self.t_values is not None else 'unknown')
        txt_lines = [
            "=" * 60,
            "  Surrogate summary",
            "=" * 60,
            f"  Method          : {self.meta_model_type} / {self.reg_method}",
            f"  Output QOI      : {self.output_qoi}",
            f"  Training points : {self.n_train}",
            f"  Output depths   : {depths_str}",
            f"  Time steps      : {n_t}  ({t_range})",
            "=" * 60,
            "",
            f"Time filter    : {mask_label}",
            "",
            f"Validation metrics (nanmean over {mask_label}):",
            header,
            separator,
        ]
        for key, r2, rmse, pearson_r, nse, mean_err, std_err in rows:
            txt_lines.append(
                f"{key:<20} {r2:>8.4f} {rmse:>12.4e} {pearson_r:>12.4f} "
                f"{nse:>8.4f} {mean_err:>12.4e} {std_err:>10.4e}"
            )

        txt_path = d / "validation_metrics.txt"
        txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

        # --- csv ---
        csv_lines = ["output,r2,rmse,pearson_r,nse,mean_error,std_error"]
        for key, r2, rmse, pearson_r, nse, mean_err, std_err in rows:
            csv_lines.append(f"{key},{r2:.6f},{rmse:.6e},{pearson_r:.6f},"
                             f"{nse:.6f},{mean_err:.6e},{std_err:.6e}")

        csv_path = d / "validation_metrics.csv"
        csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

        print(f"Metrics saved to:\n  {txt_path}\n  {csv_path}")
        return txt_path, csv_path

    def plot_scatter(self, output_dir=None, t=None, z_interest=None, mode="validation", show=None,
                     formats=None, dpi=None, paper_mode=None, ax=None):
        """Scatter of surrogate vs OGS. Needs load_validation(); returns [] otherwise.

        t: time or list of times (one PNG each); None = plots.t_interest / plots.scatter_t, else
        the last time step.
        show: function called with each saved path, to display it.
        """
        self._check_plots_available()
        if self.valid_y is None:
            print("Plot 1 (scatter): skipped — no validation data.")
            return []
        t = t if t is not None else (self.plots.get("t_interest") or self.plots.get("scatter_t"))
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir) if ax is None else None
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))

        if ax is not None:
            one_t = t[0] if isinstance(t, (list, tuple)) else t
            return _plots.plot_scatter(
                self.valid_y, self.y_pred, self.metrics,
                self.output_qoi, self.n_train, d,
                t_values_array=self.t_values, scatter_t=one_t,
                z_interest=z, mode=mode, base_config=self.base_config,
                paper_mode=pm, qoi_unit=self.qoi_unit, ax=ax
            )

        # one PNG per time
        times = [float(x) for x in t] if isinstance(t, (list, tuple)) else ([float(t)] if t is not None else [None])
        z_len = len(z) if isinstance(z, (list, tuple)) else 1
        self._check_plot_volume("scatter", len(times) * z_len)
        saved = []
        for one_t in times:
            saved += _plots.plot_scatter(
                self.valid_y, self.y_pred, self.metrics,
                self.output_qoi, self.n_train, d,
                t_values_array=self.t_values, scatter_t=one_t,
                z_interest=z, mode=mode, base_config=self.base_config,
                formats=formats or self.plot_format, dpi=dpi or self.dpi,
                paper_mode=pm, qoi_unit=self.qoi_unit
            )
        return self._emit(saved, show=show)

    def plot_timeseries(self, z_interest=None, output_dir=None, mode=None, threshold=None, show=None,
                        formats=None, dpi=None, paper_mode=None, yscale=None, linthresh=None,
                        xscale=None, xlinthresh=None):
        """Stratigraphic column + time series with bands (OGS and surrogate, or
        surrogate only after forward_uq). Needs config_path.

        z_interest: None = plots.z_interest, else all trained depths.
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        z_len = len(z) if isinstance(z, (list, tuple)) else 1
        self._check_plot_volume("timeseries", z_len)
        thresh = threshold if threshold is not None else self.plots.get("threshold")
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        ys = yscale if yscale is not None else self.plots.get("yscale", getattr(self, "yscale", "linear"))
        lt = linthresh if linthresh is not None else self.plots.get("linthresh", getattr(self, "linthresh", None))
        xs = xscale if xscale is not None else self.plots.get("xscale", getattr(self, "xscale", "linear"))
        xlt = xlinthresh if xlinthresh is not None else self.plots.get("xlinthresh", getattr(self, "xlinthresh", None))
        # valid_y is None after forward_uq: surrogate band only
        return self._emit(_plots.plot_timeseries(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units, mode=mode, threshold=thresh,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm, yscale=ys, linthresh=lt,
            xscale=xs, xlinthresh=xlt
        ), show=show)

    def plot_timeseries_grid(self, z_interest=None, output_dir=None, mode=None, threshold=None, show=None,
                             formats=None, dpi=None, paper_mode=None, yscale=None, linthresh=None,
                             xscale=None, xlinthresh=None):
        """All depths in one figure: shared column on the left, one panel per
        depth on the right.
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        thresh = threshold if threshold is not None else self.plots.get("threshold")
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        ys = yscale if yscale is not None else self.plots.get("yscale", getattr(self, "yscale", "linear"))
        lt = linthresh if linthresh is not None else self.plots.get("linthresh", getattr(self, "linthresh", None))
        xs = xscale if xscale is not None else self.plots.get("xscale", getattr(self, "xscale", "linear"))
        xlt = xlinthresh if xlinthresh is not None else self.plots.get("xlinthresh", getattr(self, "xlinthresh", None))
        return self._emit(_plots.plot_timeseries_grid(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units, mode=mode, threshold=thresh,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm, yscale=ys, linthresh=lt,
            xscale=xs, xlinthresh=xlt
        ), show=show)

    def plot_map_panel(self, z_interest=None, output_dir=None, mode=None,
                       threshold=None, show=None, title=None,
                       show_stratigraphy=True, dpi=150, formats=None,
                       yscale=None, linthresh=None, xscale=None, xlinthresh=None):
        """Panel for the map comparison figure (column + time series)."""
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        thresh = threshold if threshold is not None else self.plots.get("threshold")
        ysc = yscale if yscale is not None else self.plots.get("yscale", getattr(self, "yscale", "linear"))
        lt = linthresh if linthresh is not None else self.plots.get("linthresh", getattr(self, "linthresh", None))
        xs = xscale if xscale is not None else self.plots.get("xscale", getattr(self, "xscale", "linear"))
        xlt = xlinthresh if xlinthresh is not None else self.plots.get("xlinthresh", getattr(self, "xlinthresh", None))
        return self._emit(_plots.plot_map_panel(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units, mode=mode, threshold=thresh,
            show_stratigraphy=show_stratigraphy, title=title, dpi=dpi,
            formats=formats or self.plots.get("plot_format", ["png"]),
            yscale=ysc, linthresh=lt,
            xscale=xs, xlinthresh=xlt,
        ), show=show)

    def plot_sobol(self, z_interest=None, output_dir=None, mode="sensitivity", min_sensitivity=0.01,
                   t_interest=None, show=None, formats=None, dpi=None, paper_mode=None):
        """Sobol ST and S1 heatmaps over time."""
        self._check_plots_available()
        from src_surrogates.bayesvalidrox import Sobol
        print("Computing Sobol indices (may take a moment)...")
        sobol   = Sobol(self.engine)
        indices = sobol.calc_indices(plot_type='line', save=False, plot=False)
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        z_len = len(z) if isinstance(z, (list, tuple)) else 1
        self._check_plot_volume("sobol", z_len * 2)
        t_int = t_interest if t_interest is not None else self.plots.get("t_interest")
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        return self._emit(
            _plots.plot_sobol_heatmap(indices, z, self.output_qoi, self.n_train, d,
                                      t_start=self.t_start, min_sensitivity=min_sensitivity, mode=mode,
                                      base_config=self.base_config, t_values=self.t_values,
                                      t_interest=t_int, formats=formats or self.plot_format, dpi=dpi or self.dpi,
                                      paper_mode=pm),
            show=show)

    def plot_sobol_ranking(self, output_dir=None, mode="sensitivity", min_sensitivity=0.01,
                           t_interest=None, show=None, ax=None, formats=None, dpi=None, paper_mode=None):
        """Global parameter sensitivity ranking horizontal bar chart."""
        self._check_plots_available()
        from src_surrogates.bayesvalidrox import Sobol
        print("Computing Sobol ranking indices...")
        sobol   = Sobol(self.engine)
        indices = sobol.calc_indices(plot_type='line', save=False, plot=False)
        d = self._resolve_output_dir(output_dir) if ax is None else None
        t_int = t_interest if t_interest is not None else self.plots.get("t_interest")
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        res = _plots.plot_sobol_ranking(indices, self.output_qoi, self.n_train, d,
                                        mode=mode, min_sensitivity=min_sensitivity, ax=ax,
                                        t_interest=t_int, t_values=self.t_values,
                                        formats=formats or self.plot_format, dpi=dpi or self.dpi,
                                        paper_mode=pm)
        if ax is not None:
            return res
        return self._emit(res, show=show)

    def plot_distribution(self, z=None, t=None, output_dir=None, mode=None, show=None,
                          formats=None, dpi=None, paper_mode=None):
        """Histograms of OGS vs surrogate (rows = depths, columns = times).

        z: None = plots.dist_z / plots.z_interest / all depths.
        t: None = plots.dist_t / plots.t_interest, else 4 evenly spaced steps.
        """
        self._check_plots_available()
        if z is None:
            z = self.plots.get("z_interest") or self.plots.get("dist_z")
        if z is None:
            avail = self.z_interest
            if len(avail) > 4:
                step = len(avail) // 4
                z = [avail[i * step] for i in range(4)]
            else:
                z = avail
        if t is None:
            t = self.plots.get("t_interest") or self.plots.get("dist_t") or self.plots.get("profile_t")
        if t is None:
            n_steps = len(self.t_values)
            indices = [int(round(i)) for i in np.linspace(0, n_steps - 1, min(4, n_steps))]
            t = [self.t_values[i] for i in indices]
        d = self._resolve_output_dir(output_dir)
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        return self._emit([_plots.plot_distribution(
            self.valid_y, self.y_pred, self.t_values,
            z=z, t=t,
            output_qoi=self.output_qoi, n_init=self.n_train, output_dir=d,
            qoi_unit=self.qoi_unit, mode=mode, base_config=self.base_config,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm
        )], show=show)

    def plot_depth_profile(self, t=None, z_interest=None, output_dir=None, mode=None, show=None, ax=None,
                           formats=None, dpi=None, paper_mode=None):
        """Concentration vs depth at fixed times, with OGS bands if available.

        t: None = plots.t_interest / plots.profile_t, else the last time step.
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        t = t if t is not None else (self.plots.get("t_interest") or self.plots.get("profile_t"))
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir) if ax is None else None
        if ax is None:
            t_len = len(t) if isinstance(t, (list, tuple)) else 1
            self._check_plot_volume("depth_profile", t_len)
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        res = _plots.plot_depth_profile(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, t_start=self.t_start, qoi_unit=self.qoi_unit, mode=mode, ax=ax,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm
        )
        if ax is not None:
            return res
        return self._emit(res, show=show)

    def plot_profile(self, *args, **kwargs):
        """Alias for plot_depth_profile."""
        return self.plot_depth_profile(*args, **kwargs)

    def plot_profile_evolution(self, t=None, z_interest=None, output_dir=None,
                               mode=None, scale="linear", sharex=True, show=None,
                               formats=None, dpi=None, paper_mode=None,
                               xscale=None, xlinthresh=None):
        """Multi-timestep depth profiles in a single figure:
        Stratigraphy column on the left (Panel 1), and clean depth profiles (no background
        shading) across timesteps on the right.

        t: None = plots.t_interest / plots.profile_t, else all/representative timesteps.
        scale / xscale: 'linear' (default) or 'log' (can be toggled in code/config).
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        t = t if t is not None else (self.plots.get("t_interest") or self.plots.get("profile_t"))
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        xs = xscale if xscale is not None else self.plots.get("xscale", getattr(self, "xscale", scale))
        xlt = xlinthresh if xlinthresh is not None else self.plots.get("xlinthresh", getattr(self, "xlinthresh", None))
        return self._emit(_plots.plot_profile_evolution(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, qoi_unit=self.qoi_unit, mode=mode, scale=xs, sharex=sharex,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm, xscale=xs, xlinthresh=xlt
        ), show=show)

    def plot_depth_profile_grid(self, *args, **kwargs):
        """Alias for plot_profile_evolution."""
        return self.plot_profile_evolution(*args, **kwargs)

    def plot_profile_grid(self, *args, **kwargs):
        """Alias for plot_profile_evolution."""
        return self.plot_profile_evolution(*args, **kwargs)

    def plot_depth_profile_gif(self, t=None, z_interest=None, output_dir=None,
                               n_interp=None, fps=None, mode=None, show=None):
        """Animated depth profile (GIF).

        t: times to animate, increasing; None = plots.gif.t, else plots.t_interest,
        else all steps.
        n_interp: blended frames between steps (default plots.gif.n_interp, else 10).
        fps: frames per second (default plots.gif.fps, else 6).
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        gif = self.plots.get("gif") or {}
        if t is None:
            t = gif.get("t", self.plots.get("t_interest") or self.plots.get("profile_t"))
        n_interp = n_interp if n_interp is not None else gif.get("n_interp", 10)
        fps      = fps      if fps      is not None else gif.get("fps", 6)
        z = z_interest if z_interest is not None else (self.plots.get("z_interest") or self.z_interest)
        d = self._resolve_output_dir(output_dir)
        return self._emit(_plots.plot_depth_profile_gif(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, t_start=self.t_start, qoi_unit=self.qoi_unit,
            n_interp=n_interp, fps=fps, mode=mode
        ), show=show)

    def plot_surrogate_uncertainty(self, x_sample=None, z_interest=None,
                                   output_dir=None, show=None, formats=None, dpi=None, paper_mode=None,
                                   xscale=None, xlinthresh=None, ax=None):
        """Surrogate mean ± std over time for one input sample.

        x_sample: shape (n_params,) or (1, n_params). None = row
        plots.uq_sample_index (default 0) of the evaluation set.
        """
        self._check_plots_available()
        self._require_prediction()
        if x_sample is None:
            idx = self.plots.get("uq_sample_index", 0)
            x_sample = self.X_val[idx]
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir) if ax is None else None
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        xs = xscale if xscale is not None else self.plots.get("xscale", getattr(self, "xscale", "linear"))
        xlt = xlinthresh if xlinthresh is not None else self.plots.get("xlinthresh", getattr(self, "xlinthresh", None))

        x_2d = np.atleast_2d(x_sample)
        y_mean, y_std = self.evaluate(x_2d)
        res = _plots.plot_surrogate_uncertainty(
            y_mean, y_std, self.t_values,
            z, self.output_qoi, self.n_train, d,
            qoi_unit=self.qoi_unit, base_config=self.base_config,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm, xscale=xs, xlinthresh=xlt, ax=ax
        )
        if ax is not None:
            return res
        return self._emit(res, show=show)

    # ------------------------------------------------------------------ #
    #  Run-all orchestration                                               #
    # ------------------------------------------------------------------ #

    def run_all(self, output_dir=None, show=None):
        """Make all plots, save the metrics and build the report. Returns the
        report path. Plot options come from self.plots.
        """
        d = self._resolve_output_dir(output_dir)

        if self.valid_y is not None:
            self.save_metrics(output_dir=d)

        print("\nGenerating Plot 1: scatter...")
        self.plot_scatter(output_dir=d, show=show)
        print("\nGenerating Plot 2: stratigraphy + time series...")
        self.plot_timeseries(output_dir=d, show=show)
        print("\nGenerating Plot 2b: timeseries grid (all depths)...")
        self.plot_timeseries_grid(output_dir=d, show=show)
        print("\nGenerating Plot 3: Sobol heatmap...")
        self.plot_sobol(output_dir=d, show=show)
        print("\nGenerating Plot 4: distribution subplots...")
        self.plot_distribution(output_dir=d, show=show)
        print("\nGenerating Plot 5: depth profile...")
        self.plot_depth_profile(output_dir=d, show=show)
        # print("\nGenerating Plot 5b: animated depth profile (GIF)...")
        # self.plot_depth_profile_gif(output_dir=d, show=show)
        print("\nGenerating Plot 6: surrogate uncertainty for one sample...")
        self.plot_surrogate_uncertainty(output_dir=d, show=show)

        print("\nBuilding HTML report...")
        report_path = self.build_report(output_dir=d)
        print(f"  Open in a browser: {report_path}")
        return report_path

    # ------------------------------------------------------------------ #
    #  Report                                                              #
    # ------------------------------------------------------------------ #

    def build_report(self, output_dir=None, title=None):
        """Build report.html from the plots in output_dir and the manifest.
        Run it after the plots. Returns the report path.
        """
        if _report is None:
            raise ImportError(
                "report.py is not importable — make sure workflow_ogs/ is on sys.path."
            )
        d = self._resolve_output_dir(output_dir)

        # --- run info ---
        n_t = len(self.t_values) if self.t_values is not None else '?'
        t_range = (f"{self.t_values[0]:.3g} – {self.t_values[-1]:.3g} yr"
                   if self.t_values is not None else 'unknown')
        meta = [
            ("Method",          f"{self.meta_model_type} / {self.reg_method}"),
            ("Output QoI",      f"{self.output_qoi}  [{self.qoi_unit}]"),
            ("Training points", str(self.n_train)),
            ("Depths",          ', '.join(
                f"{z:.1f} m" if isinstance(z, (int, float)) else str(z).replace('_', ' ')
                for z in self.z_interest
            )),
            ("Time steps",      f"{n_t}  ({t_range})"),
        ]
        if getattr(self, "unit_factor", 1.0) != 1.0:
            meta.insert(2, ("Display Unit", f"{self.qoi_unit} (scale factor: {self.unit_factor:.3e})"))

        # --- headline + metrics table (validation only) ---
        headline, metrics_table = [], None
        if self.metrics is not None:
            rows, mask_label = self._metric_rows()
            metrics_table = {
                "caption": f"Validation metrics (nanmean over {mask_label})",
                "header": ["Depth", "R²", "RMSE", "Pearson-R", "NSE", "Mean Err", "Std Err"],
                "rows": [[k, f"{r2:.4f}", f"{rmse:.3e}", f"{pr:.4f}",
                          f"{nse:.4f}", f"{me:.3e}", f"{se:.3e}"]
                         for (k, r2, rmse, pr, nse, me, se) in rows],
            }
            r2_by_key = {r[0]: r[1] for r in rows}
            key = self._key_depth_label()
            r2_all = float(np.nanmean([r[1] for r in rows]))
            if key in r2_by_key:
                clean_lbl = f"{key} m" if not any(c.isalpha() for c in str(key)) else str(key).replace('_', ' ')
                headline.append((f"R² @ {clean_lbl}", f"{r2_by_key[key]:.3f}",
                                 r2_by_key[key] >= 0.9))
            headline.append(("mean R² (all depths)", f"{r2_all:.3f}", r2_all >= 0.9))
            if 'P95' in self.metrics:
                cov = float(np.nanmean([self._masked_mean(self.metrics['P95'][k])
                                        for k in self.y_pred]))
                headline.append(("95% CI coverage", f"{cov:.0f}%", cov >= 90))
        else:
            headline.append(("Mode", "forward UQ", None))
            headline.append(("Validation data", "none", None))

        # --- manifest ---
        provenance = self.manifest or None

        # subtitle: engine_v1 — <label from manifest>, or the file name for old engines
        descriptive = (self.manifest.get("descriptive_name")
                       or self.manifest.get("run_name"))
        version_dir = self.engine_path.parent.name
        subtitle = f"{version_dir} — {descriptive}" if descriptive else self.engine_path.stem

        context = {
            "title": title or f"Surrogate report — {self.output_qoi}",
            "subtitle": subtitle,
            "meta": meta,
            "headline": headline,
            "metrics_table": metrics_table,
            "provenance": provenance,
        }
        images = _report.collect_images(d)
        out_path = _report.build_html(context, images, d / "report.html")
        print(f"Report written to: {out_path}")
        return out_path
