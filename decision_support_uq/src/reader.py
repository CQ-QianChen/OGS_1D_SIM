"""
reader.py - SurrogateReader: load a trained engine, validate it and make the plots.
Training settings (method, size, times, depths) are read from the engine and
its manifest.

    reader = SurrogateReader("output/<Case>/surrogate_results/engine_v1/engine.pkl")
    reader.load_validation("output/<Case>/model_results/<validation>.h5")
    reader.plot_scatter()
    reader.plot_timeseries(z_interest=[-225.0])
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
    def find_engines(search_dir):
        """Print a numbered table of the engines under search_dir, grouped by
        their first subfolder.

        Specs come from each engine.pkl.manifest.json. Old engine_*.pkl files
        without a manifest are still listed, with specs read from the filename.
        """
        from collections import defaultdict

        search_path = Path(search_dir)
        # engine.pkl and old engine_<desc>.pkl, no duplicates, no manifests
        pkls = sorted({p for p in search_path.rglob("engine*.pkl")
                       if p.suffix == ".pkl"})

        if not pkls:
            print(f"No engines found under {search_path}")
            return []

        def _specs_from_manifest(man):
            return (man.get("type", "?"), man.get("reg_method", ""),
                    man.get("output_qoi", "?"), man.get("n_nodes"),
                    (man.get("train") or {}).get("size", "?"),
                    man.get("version"))

        def _specs_from_stem(stem):
            parts = stem.split("_")
            try:
                assert parts[-1].endswith("TP")
                n_tp = int(parts[-1][:-2])
                if re.match(r'^\d+N$', parts[-2]):
                    n_nodes, qoi = int(parts[-2][:-1]), parts[-3]
                    reg = "_".join(parts[2:-3]) if len(parts) > 5 else ""
                else:
                    n_nodes, qoi = None, parts[-2]
                    reg = "_".join(parts[2:-2]) if len(parts) > 4 else ""
                method = parts[1]
            except Exception:
                method, reg, qoi, n_tp, n_nodes = stem, "", "?", "?", None
            return method, reg, qoi, n_nodes, n_tp, None

        def _specs(p):
            from src_surrogates.manifest import read_manifest
            man = read_manifest(p)
            return _specs_from_manifest(man) if man else _specs_from_stem(p.stem)

        # group by first subfolder
        groups = defaultdict(list)
        for p in pkls:
            try:
                group_key = p.relative_to(search_path).parts[0]
            except ValueError:
                group_key = "(other)"
            groups[group_key].append((_specs(p), p))

        print(f"\nAvailable surrogates under {search_path}:\n")
        all_paths = []
        counter = 1
        for group_name in sorted(groups):
            bar = "─" * max(1, 52 - len(group_name))
            print(f"  {group_name} {bar}")
            # show engine_v1 instead of the file name
            for (method, reg, qoi, n_nodes, n_tp, version), p in groups[group_name]:
                label_method = f"{method}/{reg}" if reg else method
                nodes_str    = f"{n_nodes}N" if n_nodes is not None else "?N"
                ver_str      = f"v{version}" if version is not None else p.parent.name
                label = f"[{label_method} | {qoi} | {nodes_str} | {n_tp} TP]"
                print(f"    {counter}. {ver_str:<10} {p.parent.name:<14} {label}")
                all_paths.append(p)
                counter += 1
            print()

        return all_paths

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
            
        if self.scaling_config is None:
            # older engines stored y_scaling_factor instead
            y_scaling_factor = getattr(self.engine, 'y_scaling_factor', 1.0)
            if y_scaling_factor != 1.0:
                self.scaling_config = {
                    'type': 'div_by_max',
                    'max_val': 1.0 / y_scaling_factor
                }

        # set by load_validation() or forward_uq()
        self.X_val        = None   # input samples
        self.valid_y      = None   # OGS outputs (None after forward_uq)
        self.y_pred       = None   # surrogate mean
        self.y_std        = None   # surrogate std
        self.metrics      = None   # validation metrics (None after forward_uq)
        self.t_mask       = None   # time steps kept (t_start)
        self.t_start      = None
        self.sampled_units = None  # per-sample boundary depths (moving boundary)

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
        """output_qoi from the manifest, or from the filename for old engines."""
        qoi = self.manifest.get("output_qoi")
        if qoi:
            return qoi
        return self._parse_qoi_from_filename()

    def _parse_qoi_from_filename(self):
        """Old engines only: read the QoI from a name like
        engine_aPCE_FastARDExtended_I-129_2000TP.pkl -> 'I-129'.
        """
        stem = self.engine_path.stem

        if self.reg_method:
            prefix = f"engine_{self.meta_model_type}_{self.reg_method}_"
        else:
            prefix = f"engine_{self.meta_model_type}_"

        # optional tag at the end, e.g. '_q05d5'
        qtag = r"(?:_q\d+d[\d-]+)?"

        # ..._{qoi}_{N}N_{n}TP[_q..d..]
        pattern_new = rf"^{re.escape(prefix)}(.+?)_\d+N_\d+TP{qtag}$"
        m = re.match(pattern_new, stem)
        if m:
            return m.group(1)

        # older: ..._{qoi}_{n}TP[_q..d..]
        pattern = rf"^{re.escape(prefix)}(.+?)_\d+TP{qtag}$"
        m = re.match(pattern, stem)
        if m:
            return m.group(1)

        fallback = re.sub(r'^engine_', '', stem)
        fallback = re.sub(r'_q\d+d[\d-]+$', '', fallback)
        fallback = re.sub(r'_\d+N_\d+TP$', '', fallback)
        fallback = re.sub(r'_\d+TP$', '', fallback)
        print(f"  Warning: could not parse QOI reliably from '{stem}'. "
              f"Using '{fallback}' — set self.output_qoi manually if wrong.")
        return fallback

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
            def _masked_mean(arr):
                v = np.asarray(arr)
                if self.t_mask is not None:
                    v = v[self.t_mask]
                return np.nanmean(v)

            r2        = _masked_mean(self.metrics['r2'][key])
            rmse      = _masked_mean(self.metrics['rmse'][key])
            nse       = _masked_mean(self.metrics['nse'][key])
            pearson_r = _masked_mean(self.metrics['pearson_r'][key])
            mean_err  = _masked_mean(self.metrics['mean_error'][key])
            std_err   = _masked_mean(self.metrics['std_error'][key])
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
        """-225 m if the surrogate has it, else the first output."""
        for k in self.out_names:
            try:
                if abs(float(k) - (-225.0)) < 1e-6:
                    return k
            except (ValueError, TypeError):
                pass
        return self.out_names[0]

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
                     formats=None, dpi=None, paper_mode=None):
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
        d = self._resolve_output_dir(output_dir)
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))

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
                        formats=None, dpi=None, paper_mode=None):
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
        # valid_y is None after forward_uq: surrogate band only
        return self._emit(_plots.plot_timeseries(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units, mode=mode, threshold=thresh,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm
        ), show=show)

    def plot_timeseries_grid(self, z_interest=None, output_dir=None, mode=None, threshold=None, show=None,
                             formats=None, dpi=None, paper_mode=None):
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
        return self._emit(_plots.plot_timeseries_grid(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units, mode=mode, threshold=thresh,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm
        ), show=show)

    def plot_map_panel(self, z_interest=None, output_dir=None, mode=None,
                       threshold=None, show=None, title=None,
                       show_stratigraphy=True, dpi=150, formats=None):
        """Panel for the map comparison figure (column + time series)."""
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        thresh = threshold if threshold is not None else self.plots.get("threshold")
        return self._emit(_plots.plot_map_panel(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units, mode=mode, threshold=thresh,
            show_stratigraphy=show_stratigraphy, title=title, dpi=dpi,
            formats=formats or self.plots.get("plot_format", ["png"]),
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
                               formats=None, dpi=None, paper_mode=None):
        """Multi-timestep depth profiles in a single figure:
        Stratigraphy column on the left (Panel 1), and clean depth profiles (no background
        shading) across timesteps on the right.

        t: None = plots.t_interest / plots.profile_t, else all/representative timesteps.
        scale: 'linear' (default) or 'log' (can be toggled in code).
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        t = t if t is not None else (self.plots.get("t_interest") or self.plots.get("profile_t"))
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))
        return self._emit(_plots.plot_profile_evolution(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, qoi_unit=self.qoi_unit, mode=mode, scale=scale, sharex=sharex,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm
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
                                   output_dir=None, show=None, formats=None, dpi=None, paper_mode=None):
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
        d = self._resolve_output_dir(output_dir)
        pm = paper_mode if paper_mode is not None else self.plots.get("paper_mode", getattr(self, "paper_mode", True))

        x_2d = np.atleast_2d(x_sample)
        y_mean, y_std = self.evaluate(x_2d)
        return self._emit(_plots.plot_surrogate_uncertainty(
            y_mean, y_std, self.t_values,
            z, self.output_qoi, self.n_train, d,
            qoi_unit=self.qoi_unit, base_config=self.base_config,
            formats=formats or self.plot_format, dpi=dpi or self.dpi,
            paper_mode=pm
        ), show=show)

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
                headline.append((f"R² @ {key} m", f"{r2_by_key[key]:.3f}",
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
