"""
reader.py - SurrogateReader: single entry point for loading, validating, and
visualising a trained BVR surrogate. The user provides only the engine path;
all metadata (method, training size, time grid, output depths) is read directly
from the engine object so the user never has to remember training settings.

Typical usage:
    reader = SurrogateReader("Setup1/surrogate_results/engine_aPCE_..._2000TP.pkl",
                              config_path="inputs/config_python_bc.yaml")
    reader.load_validation("Setup1/model_results/samples_500_seed21_random.npz")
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

from src_surrogates import validation as _validation
from src_surrogates.scaling import descale_data, descale_std

# plots and ogs_bvr_adapter live in workflow_ogs/ — the calling script is expected
# to add that directory to sys.path before importing this module.
try:
    import plots as _plots
except ImportError:
    _plots = None

try:
    import report as _report
except ImportError:
    _report = None

try:
    from ogs_bvr_adapter import load_and_extract_data as _load_data
except ImportError:
    _load_data = None


class SurrogateReader:
    """
    Loads a saved BVR surrogate and exposes validation metrics and plots through
    a minimal interface. Everything that can be read from the engine is read
    automatically; the user only declares intent (which depths, which time steps,
    where to save).
    """

    @staticmethod
    def find_engines(search_dir):
        """
        Scan search_dir recursively for engine_*.pkl files, group by the first
        subdirectory (e.g. Setup1, Setup1_12_nodes, Setup2), and print a numbered
        table showing method, QOI, node count, and training points.

        Pass the workflow_ogs root to see every setup at once:
            SurrogateReader.find_engines(script_dir)

        Or point at a single Setup folder to filter:
            SurrogateReader.find_engines(script_dir / 'Setup1')

        Filename convention (new):  engine_{method}_{reg}_{qoi}_{N}N_{n}TP.pkl
        Filename convention (old):  engine_{method}_{reg}_{qoi}_{n}TP.pkl
        Both are parsed; old-format engines show '?N' for the node count.
        """
        from collections import defaultdict

        search_path = Path(search_dir)
        pkls = sorted(search_path.rglob("engine_*.pkl"))

        if not pkls:
            print(f"No engine_*.pkl files found under {search_path}")
            return []

        def _parse_stem(stem):
            parts = stem.split("_")
            try:
                assert parts[-1].endswith("TP")
                n_tp = int(parts[-1][:-2])
                # New convention: second-to-last part is '<digits>N'
                if re.match(r'^\d+N$', parts[-2]):
                    n_nodes = int(parts[-2][:-1])
                    qoi = parts[-3]
                    reg = "_".join(parts[2:-3]) if len(parts) > 5 else ""
                else:
                    n_nodes = None
                    qoi = parts[-2]
                    reg = "_".join(parts[2:-2]) if len(parts) > 4 else ""
                method = parts[1]
            except Exception:
                method, reg, qoi, n_tp, n_nodes = stem, "", "", "?", None
            return method, reg, qoi, n_tp, n_nodes

        # Group by the first path component below search_path (e.g. "Setup1")
        groups = defaultdict(list)
        for p in pkls:
            try:
                rel = p.relative_to(search_path)
                group_key = rel.parts[0]
            except ValueError:
                group_key = "(other)"
            groups[group_key].append((_parse_stem(p.stem), p))

        print(f"\nAvailable surrogates under {search_path}:\n")
        all_paths = []
        counter = 1
        for group_name in sorted(groups):
            bar = "─" * max(1, 52 - len(group_name))
            print(f"  {group_name} {bar}")
            for (method, reg, qoi, n_tp, n_nodes), p in groups[group_name]:
                label_method = f"{method}/{reg}" if reg else method
                nodes_str    = f"{n_nodes}N" if n_nodes is not None else "?N"
                label = f"[{label_method} | {qoi} | {nodes_str} | {n_tp} TP]"
                print(f"    {counter}. {p.name:<58} {label}")
                all_paths.append(p)
                counter += 1
            print()

        return all_paths

    def __init__(self, engine_path, config_path=None, qoi_unit="mol/L"):
        """
        Load the engine and read all metadata from it.

        Args:
            engine_path : str or Path — path to the saved .pkl engine file.
            config_path : str or Path or None — path to config_python_bc.yaml;
                          required only for the stratigraphy / time-series plot.
        """
        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"Engine file not found: {self.engine_path}")

        print(f"Loading engine from: {self.engine_path}")
        self.engine = joblib.load(self.engine_path)
        print("Engine loaded.")

        # --- read everything that is stored on the engine object ---
        self.meta_model_type = getattr(self.engine.meta_model, 'meta_model_type', 'PCE')
        self.reg_method      = getattr(self.engine.meta_model, 'pce_reg_method', '')
        self.n_train         = self.engine.exp_design.x.shape[0]
        # After engine.fit(), x_values is moved from exp_design.y to exp_design.x_values.
        # Try both locations; warn if neither has it (old engine pkl may lack x_values).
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
        # out_names is the list of output keys — for z-based surrogates these are
        # string representations of the depth, e.g. ['-225.0', '-250.0']
        self.out_names       = self.engine.out_names
        self.z_interest      = []
        for k in self.out_names:
            try:
                self.z_interest.append(float(k))
            except ValueError:
                self.z_interest.append(k)

        # output_qoi (e.g. 'I-129') is not stored on the engine; parse from filename
        self.output_qoi = self._parse_qoi_from_filename()

        # default output directory: same folder as the engine file
        self.output_dir = self.engine_path.parent

        # optional config for the stratigraphic column in plot_timeseries
        self.base_config = None
        if config_path is not None:
            with open(config_path) as f:
                self.base_config = yaml.safe_load(f)

        self.qoi_unit = qoi_unit

        # Target scaling configuration stored on the engine
        self.scaling_config = getattr(self.engine, 'scaling_config', None)
        if self.scaling_config is not None and self.scaling_config.get('type') == 'none':
            self.scaling_config = None
            
        if self.scaling_config is None:
            # Fallback for backward compatibility if y_scaling_factor was used
            y_scaling_factor = getattr(self.engine, 'y_scaling_factor', 1.0)
            if y_scaling_factor != 1.0:
                self.scaling_config = {
                    'type': 'div_by_max',
                    'max_val': 1.0 / y_scaling_factor
                }

        # validation state — populated by load_validation() or forward_uq()
        self.X_val   = None   # input samples used for evaluation
        self.valid_y = None   # reference OGS outputs (None after forward_uq)
        self.y_pred  = None   # surrogate mean predictions
        self.y_std   = None   # surrogate predictive std
        self.metrics = None   # validation metrics dict (None after forward_uq)
        self.t_mask  = None   # boolean mask over time axis (set by load_validation t_start)
        self.t_start = None   # stored so plot methods can forward it

        self._print_summary()

    def evaluate(self, X):
        """
        Evaluate surrogate and return un-scaled/de-scaled mean and std predictions in original physical units.
        
        Args:
            X (np.ndarray): 2D input samples array.
            
        Returns:
            tuple: (y_pred, y_std)
                - y_pred (dict): Dictionary of descaled mean predictions.
                - y_std (dict): Dictionary of descaled prediction standard deviations.
        """
        y_pred, y_std = self.engine.eval_metamodel(X)
        if self.scaling_config is not None:
            y_pred = descale_data(y_pred, self.scaling_config)
            y_std = descale_std(y_std, self.scaling_config)
        return y_pred, y_std

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _parse_qoi_from_filename(self):
        """
        Extract the output QOI from the engine filename.

        Expected naming convention (set in runner.py):
            engine_{meta_model_type}_{reg_method}_{qoi}_{n_init}TP.pkl
        e.g. engine_aPCE_FastARDExtended_I-129_2000TP.pkl  →  'I-129'
        """
        stem = self.engine_path.stem   # without .pkl extension

        if self.reg_method:
            prefix = f"engine_{self.meta_model_type}_{self.reg_method}_"
        else:
            prefix = f"engine_{self.meta_model_type}_"

        # Optional hyperparameter tag at the very end, e.g. '_q05d5' or '_q05d4-5-6'.
        qtag = r"(?:_q\d+d[\d-]+)?"

        # Newest convention: ..._{qoi}_{N}N_{n}TP[_q..d..]
        pattern_new = rf"^{re.escape(prefix)}(.+?)_\d+N_\d+TP{qtag}$"
        m = re.match(pattern_new, stem)
        if m:
            return m.group(1)

        # Old convention: ..._{qoi}_{n}TP[_q..d..]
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
        """Print a concise summary of the loaded surrogate so the user can verify."""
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
        """Raise a clear error if the surrogate has not been evaluated yet."""
        if self.y_pred is None:
            raise RuntimeError(
                "Surrogate has not been evaluated yet.\n"
                "Call load_validation() or forward_uq() first."
            )

    def _require_validation(self):
        """Raise if load_validation() has not been called (valid_y is needed)."""
        self._require_prediction()
        if self.valid_y is None:
            raise RuntimeError(
                "This plot needs reference OGS data.\n"
                "Call load_validation() instead of forward_uq()."
            )

    def _resolve_output_dir(self, output_dir):
        """Return output_dir as a Path (defaults to the engine directory)."""
        d = Path(output_dir) if output_dir is not None else self.output_dir
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _check_plots_available(self):
        if _plots is None:
            raise ImportError(
                "plots module could not be imported. "
                "Make sure the workflow_ogs directory is on sys.path."
            )

    # ------------------------------------------------------------------ #
    #  Validation                                                          #
    # ------------------------------------------------------------------ #

    def load_validation(self, validation_path=None, t_start=None):
        """
        Load validation data and evaluate the surrogate on it.

        Fallback chain (first that works wins):
          1. validation_path argument — load from the given .npz file.
          2. engine.exp_design.x_valid — validation data saved inside the engine
             during training (only present if validation_path was passed to
             train_surrogate() at training time).
          3. Raises ValueError with a helpful message.

        After loading, validation metrics are computed and printed automatically.

        Args:
            validation_path : str or Path or None
            t_start         : float or None — if given, time steps before this value
                              are excluded from metrics and plots. Useful for skipping
                              early zero-concentration steps that cause metric explosion.
                              Example: t_start=10000 skips the first ~10k years.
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
            self.X_val, self.valid_y, _, _ = _load_data(
                vpath, self.output_qoi, z_interest=self.z_interest
            )
            print(f"  {self.X_val.shape[0]} validation samples loaded.")

        elif (hasattr(self.engine.exp_design, 'x_valid') and
              self.engine.exp_design.x_valid is not None):
            # Validation data was passed at training time and saved in the engine
            print("No validation path given — using validation data stored in the engine.")
            self.X_val   = self.engine.exp_design.x_valid
            # Descale validation data stored in the engine to original physical units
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

        # build time mask — all steps kept if t_start is None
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
        """Print a formatted metrics table (nanmean over kept time steps)."""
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

    def forward_uq(self, n=10000):
        """
        Generate n samples from the prior and evaluate the surrogate on them.
        Useful when no OGS validation dataset is available: the user can still
        get time-series uncertainty bands and distribution plots.

        Note: scatter and distribution plots (which require OGS reference data)
        will not be available after calling this method.

        Args:
            n : int — number of prior samples to draw (default 10 000)
        """
        print("No validation data provided — scatter and distribution plots will be skipped.")
        print(f"Running forward UQ: generating {n} prior samples from the prior and evaluating the surrogate...")
        X_sample = self.engine.exp_design.generate_samples(n_samples=n)
        self.y_pred, self.y_std = self.evaluate(X_sample)
        self.X_val   = X_sample
        self.valid_y = None   # no OGS reference data
        self.metrics = None
        print("Forward UQ complete. Available plots: timeseries, Sobol heatmap, surrogate uncertainty.")

    # ------------------------------------------------------------------ #
    #  Metric helpers                                                      #
    # ------------------------------------------------------------------ #

    def _masked_mean(self, arr):
        """nanmean over the active time mask (t_start), if any."""
        v = np.asarray(arr)
        if self.t_mask is not None:
            v = v[self.t_mask]
        return np.nanmean(v)

    def _metric_rows(self):
        """Return (rows, mask_label). One row per output depth:
        (key, r2, rmse, pearson_r, nse, mean_err, std_err), nanmean over t_mask."""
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
        """The Opalinus Clay key depth (-225 m) if the surrogate covers it,
        otherwise the first trained output."""
        for k in self.out_names:
            if abs(float(k) - (-225.0)) < 1e-6:
                return k
        return self.out_names[0]

    # ------------------------------------------------------------------ #
    #  Plotting wrappers                                                   #
    # ------------------------------------------------------------------ #

    def save_metrics(self, output_dir=None):
        """
        Save the current validation metrics (respecting t_start mask) to disk.

        Two files are written to output_dir (defaults to the engine directory):
          • validation_metrics.txt  — human-readable table (same format as the
                                      terminal output from load_validation)
          • validation_metrics.csv  — one row per output, importable in Excel/Python

        Returns:
            tuple(Path, Path) — (txt_path, csv_path)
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

    def plot_scatter(self, output_dir=None, t=None):
        """
        Scatter plot of surrogate prediction vs OGS output at a single time step.
        Requires load_validation() to have been called first.

        Args:
            output_dir : str or Path or None — save location; defaults to engine dir.
            t          : float or None — time (years) to plot; None = last time step.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        self._require_validation()
        d = self._resolve_output_dir(output_dir)
        return _plots.plot_scatter(
            self.valid_y, self.y_pred, self.metrics,
            self.output_qoi, self.n_train, d,
            t_values_array=self.t_values, scatter_t=t
        )

    def plot_timeseries(self, z_interest=None, output_dir=None):
        """
        Stratigraphic column + concentration time series with uncertainty bands.
        Works with both validation data (two bands: OGS + surrogate) and
        forward_uq() output (one band: surrogate only).
        Requires config_path to have been passed to __init__.

        Args:
            z_interest : list of float or None — depths to plot;
                         defaults to all depths the surrogate was trained on.
            output_dir : str or Path or None.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        self._require_prediction()
        if self.base_config is None:
            raise RuntimeError(
                "base_config is not loaded. "
                "Pass config_path when creating SurrogateReader."
            )
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)
        # valid_y is None after forward_uq(); plot_timeseries handles that case
        # by drawing only the surrogate band (no OGS reference lines)
        return _plots.plot_timeseries(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit
        )

    def plot_timeseries_grid(self, z_interest=None, output_dir=None):
        """
        Single figure: stratigraphy column on the left, one time-series panel
        per depth stacked on the right. All depths in a single PNG.

        Args:
            z_interest : list of float or None — defaults to all trained depths.
            output_dir : str or Path or None.

        Returns:
            list of Path — saved PNG file paths (single element).
        """
        self._check_plots_available()
        self._require_prediction()
        if self.base_config is None:
            raise RuntimeError(
                "base_config is not loaded. "
                "Pass config_path when creating SurrogateReader."
            )
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)
        return _plots.plot_timeseries_grid(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit
        )

    def plot_sobol(self, z_interest=None, output_dir=None):
        """
        Sobol total-order and first-order sensitivity index heatmaps over time.

        Args:
            z_interest : list of float or None — defaults to all trained depths.
            output_dir : str or Path or None.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        from bayesvalidrox import Sobol
        print("Computing Sobol indices (may take a moment)...")
        sobol   = Sobol(self.engine)
        indices = sobol.calc_indices(plot_type='line', save=False, plot=False)
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)
        return _plots.plot_sobol_heatmap(indices, z, self.output_qoi, self.n_train, d,
                                         t_start=self.t_start)

    def plot_distribution(self, z, t=None, output_dir=None):
        """
        Subplot grid of histograms comparing OGS output and surrogate predictions.

        Rows = depths (z), columns = time steps (t).  Scalar inputs are accepted
        and promoted to one-element lists automatically.

        Args:
            z          : float or list of float — depth(s) of interest.
            t          : float, list of float, or None — time(s) in years.
                         None picks 4 evenly-spaced steps across the available range.
            output_dir : str or Path or None.

        Returns:
            Path or None — saved PNG file path.
        """
        self._check_plots_available()
        if t is None:
            n_steps = len(self.t_values)
            indices = [int(round(i)) for i in np.linspace(0, n_steps - 1, min(4, n_steps))]
            _t = [self.t_values[i] for i in indices]
        else:
            _t = t
        d = self._resolve_output_dir(output_dir)
        return _plots.plot_distribution(
            self.valid_y, self.y_pred, self.t_values,
            z=z, t=_t,
            output_qoi=self.output_qoi, n_init=self.n_train, output_dir=d,
            qoi_unit=self.qoi_unit
        )

    def plot_depth_profile(self, t=None, z_interest=None, output_dir=None):
        """
        Concentration vs depth at a fixed time (the inverse of plot_timeseries).
        Plots surrogate mean ± 1σ across all trained depths at the chosen time point,
        with OGS reference bands when validation data is available.

        Args:
            t          : float, list of float, or None — time(s) in years to plot;
                         None = last time step. A list produces one file per time.
            z_interest : list of float or None — defaults to all trained depths.
            output_dir : str or Path or None.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        self._require_prediction()
        if self.base_config is None:
            raise RuntimeError(
                "base_config is not loaded. "
                "Pass config_path when creating SurrogateReader."
            )
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)
        return _plots.plot_depth_profile(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, t_start=self.t_start, qoi_unit=self.qoi_unit
        )

    def plot_depth_profile_gif(self, t=None, z_interest=None, output_dir=None,
                               n_interp=8, fps=15):
        """
        Animated depth profile (GIF): the plume evolving smoothly over time.

        Same style as plot_depth_profile; consecutive time steps are interpolated
        so the plume morphs rather than jumping. Works with both validation data
        (OGS + surrogate bands) and forward_uq() output (surrogate band only).

        Args:
            t          : list of float or None — time steps (years) to animate
                         through, in increasing order; None = all available steps.
            z_interest : list of float or None — defaults to all trained depths.
            output_dir : str or Path or None.
            n_interp   : int — blended frames between each pair of time steps
                         (higher = smoother, longer GIF).
            fps        : int — playback speed in frames per second (~15 = medium).

        Returns:
            list of Path — [gif_path] (single element).
        """
        self._check_plots_available()
        self._require_prediction()
        if self.base_config is None:
            raise RuntimeError(
                "base_config is not loaded. "
                "Pass config_path when creating SurrogateReader."
            )
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)
        return _plots.plot_depth_profile_gif(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, t_start=self.t_start, qoi_unit=self.qoi_unit,
            n_interp=n_interp, fps=fps
        )

    def plot_surrogate_uncertainty(self, x_sample, z_interest=None, output_dir=None):
        """
        Evaluate the surrogate on a single input parameter set and plot the
        predicted mean ± std concentration over time.

        Args:
            x_sample   : array-like of shape (n_params,) or (1, n_params).
            z_interest : list of float or None — defaults to all trained depths.
            output_dir : str or Path or None.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        z = z_interest if z_interest is not None else self.z_interest
        d = self._resolve_output_dir(output_dir)

        x_2d = np.atleast_2d(x_sample)
        y_mean, y_std = self.evaluate(x_2d)
        return _plots.plot_surrogate_uncertainty(
            y_mean, y_std, self.t_values,
            z, self.output_qoi, self.n_train, d,
            qoi_unit=self.qoi_unit
        )

    # ------------------------------------------------------------------ #
    #  Report                                                              #
    # ------------------------------------------------------------------ #

    def build_report(self, output_dir=None, title=None):
        """
        Assemble a single self-contained report.html for this engine: a headline
        metric, the metrics table, every plot/GIF found in output_dir embedded
        inline, and the provenance read from the run manifest.

        Call this AFTER the plots have been generated so they get picked up.
        Works with or without validation data (forward-UQ runs just omit metrics).

        Returns:
            Path — the written report.html
        """
        if _report is None:
            raise ImportError(
                "report.py is not importable — make sure workflow_ogs/ is on sys.path."
            )
        d = self._resolve_output_dir(output_dir)

        # --- run metadata ---
        n_t = len(self.t_values) if self.t_values is not None else '?'
        t_range = (f"{self.t_values[0]:.3g} – {self.t_values[-1]:.3g} yr"
                   if self.t_values is not None else 'unknown')
        meta = [
            ("Method",          f"{self.meta_model_type} / {self.reg_method}"),
            ("Output QoI",      f"{self.output_qoi}  [{self.qoi_unit}]"),
            ("Training points", str(self.n_train)),
            ("Depths",          ', '.join(f"{z:.1f} m" for z in self.z_interest)),
            ("Time steps",      f"{n_t}  ({t_range})"),
        ]

        # --- headline cards + metrics table (validation only) ---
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

        # --- provenance from the manifest written by stage 2 ---
        provenance = None
        try:
            from experiment import read_manifest
            provenance = read_manifest(self.engine_path)
        except Exception:
            provenance = None

        context = {
            "title": title or f"Surrogate report — {self.output_qoi}",
            "subtitle": self.engine_path.stem,
            "meta": meta,
            "headline": headline,
            "metrics_table": metrics_table,
            "provenance": provenance,
        }
        images = _report.collect_images(d)
        out_path = _report.build_html(context, images, d / "report.html")
        print(f"Report written to: {out_path}")
        return out_path
