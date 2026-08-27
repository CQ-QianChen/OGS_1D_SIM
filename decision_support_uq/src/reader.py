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

from . import validation as _validation
from .scaling import descale_data, descale_std

# plots and report now live alongside this module in src_surrogates/, so import
# them relatively. ogs_bvr_adapter still lives in workflow_ogs/ — the calling
# script is expected to add that directory to sys.path before importing this module.
try:
    from . import plots as _plots
except ImportError:
    _plots = None

try:
    from . import report as _report
except ImportError:
    _report = None

from .data_io import load_and_extract_data as _load_data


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
        Scan search_dir recursively for engines, group by the first subdirectory
        (e.g. Setup1, Setup1_12_nodes, Setup2), and print a numbered table showing
        version, method, QOI, node count, and training points.

        Pass the workflow_ogs root to see every setup at once:
            SurrogateReader.find_engines(script_dir)

        Or point at a single Setup folder to filter:
            SurrogateReader.find_engines(script_dir / 'Setup1')

        Specs are read from each engine's manifest receipt (engine.pkl.manifest.json),
        NOT from the filename — engines now live in engine_v{N}/engine.pkl. Legacy
        descriptive engines (engine_*.pkl with no manifest) are still listed, with
        their specs parsed from the filename as a fallback.
        """
        from collections import defaultdict

        search_path = Path(search_dir)
        # engine.pkl (new) and engine_<desc>.pkl (legacy); dedupe + skip manifests.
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
            from .manifest import read_manifest
            man = read_manifest(p)
            return _specs_from_manifest(man) if man else _specs_from_stem(p.stem)

        # Group by the first path component below search_path (e.g. "Setup1")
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
            # show the version-folder name (engine_v1) rather than the bare file name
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
        """Raise a clear error if any requested value is not in `available`.

        Values may be numeric depths or symbolic layer-boundary names; numbers
        match by tolerance, names by string equality. Ported from the surrogate
        box's Experiment.validate_subset (no dependency on Experiment itself -
        it only ever compared two plain lists).

        The tolerance is deliberately loose (1 m by default). Depths are snapped
        to the nearest MESH NODE when the data is read, so a config asking for
        -461.62 m trains an output labelled -461.6235407758471 - the actual node.
        Requiring an exact match would reject every realistic config, since the
        user cannot know the node positions in advance.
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
        # GP-SPECIFIC fallback: a GP metamodel has no `pce_reg_method`. Report its
        # kernel instead, so summaries read "GPE / Matern" not "GPE / ".
        self.reg_method      = (getattr(self.engine.meta_model, 'pce_reg_method', '')
                                or str(getattr(self.engine.meta_model,
                                               '_kernel_type', '') or ''))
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

        # output_qoi (e.g. 'I-129') is not stored on the engine — read it from the
        # manifest receipt next to the engine. Falls back to the old filename parse
        # only for legacy engines that have no manifest.
        self.manifest   = self._read_manifest()
        self.output_qoi = self._resolve_output_qoi()

        # default output directory: same folder as the engine file
        self.output_dir = self.engine_path.parent

        # optional config for the stratigraphic column in plot_timeseries
        self.base_config = None
        if config_path is not None:
            with open(config_path) as f:
                self.base_config = yaml.safe_load(f)

        self.qoi_unit = qoi_unit

        # plot options — populated by from_experiment() from the yaml `plots:` block,
        # consumed by the plot methods / run_all(). Empty dict means "use defaults".
        self.plots = {}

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
        self.X_val        = None   # input samples used for evaluation
        self.valid_y      = None   # reference OGS outputs (None after forward_uq)
        self.y_pred       = None   # surrogate mean predictions
        self.y_std        = None   # surrogate predictive std
        self.metrics      = None   # validation metrics dict (None after forward_uq)
        self.pooled_metrics = None # pooled (sum-then-divide) validation metrics dict
        self.t_mask       = None   # boolean mask over time axis (set by load_validation t_start)
        self.t_start      = None   # stored so plot methods can forward it
        self.sampled_units = None  # per-sample boundary depths for moving-boundary setups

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

    def _read_manifest(self):
        """Return the manifest receipt dict for this engine, or {} if absent.

        Checks two sources in order:
          1. engine_v{N}/engine.pkl.manifest.json  — written by write_manifest()
          2. surrogate_results/engines.json registry — written earlier by resolve_engine_dir()
             (fallback for engines whose training script was interrupted before write_manifest ran)
        """
        try:
            from .manifest import read_manifest, REGISTRY_FILENAME
            m = read_manifest(self.engine_path)
            if m:
                return m
            # Fall back to engines.json: find the entry whose dir matches this engine's dir.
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
        """Output QOI from the manifest (preferred — works with engine.pkl names),
        falling back to parsing the engine filename for legacy engines."""
        qoi = self.manifest.get("output_qoi")
        if qoi:
            return qoi
        return self._parse_qoi_from_filename()

    def _parse_qoi_from_filename(self):
        """
        Legacy fallback: extract the output QOI from a descriptive engine filename.

        Old naming convention (pre engine_v{N}/engine.pkl):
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

    def _require_base_config(self):
        """Raise if config_path was not passed to __init__ (needed for the
        stratigraphy column in timeseries / depth-profile plots)."""
        if self.base_config is None:
            raise RuntimeError(
                "base_config is not loaded. "
                "Pass config_path when creating SurrogateReader."
            )

    def _z_for_plot(self, z_interest):
        """Resolve the depths for a plot: explicit arg > plots.z_interest > all
        trained depths. Values may be numeric depths or symbolic layer names."""
        if z_interest is not None:
            return z_interest
        return self.plots.get("z_interest") or self.z_interest

    def _emit(self, paths, show=None):
        """Print each saved path and (optionally) display it inline, then return
        the path list unchanged. `show` is a callable taking one path; when None,
        nothing is displayed. Centralises the print/display behaviour so every
        plot method and run_all share it."""
        for path in (paths or []):
            if path is None:
                continue
            print(f"  Saved: {path}")
            if callable(show):
                show(path)
        return paths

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
            # param_names MUST match the order the engine was trained on (see
            # data_io.read_design) - the engine's own input space is the source
            # of truth for that order, so validation columns can never drift
            # from what marginal each one is actually evaluated against.
            param_names = [m.name for m in self.engine.exp_design.input_object.marginals]
            self.X_val, self.valid_y, _, _ = _load_data(
                vpath, self.output_qoi, z_interest=self.z_interest,
                param_names=param_names
            )
            # stash per-sample boundary depths so timeseries plots can draw the
            # hatched uncertainty band for moving-boundary cases (e.g. Case2).
            # {boundary_name: array(n_samples)}, pulled straight from the design
            # columns already loaded above - no second file read needed. Empty
            # (not None) for a fixed-geometry case, same as "nothing to draw".
            geometry_prefix = "geometry_rock_interface_"
            self.sampled_units = {
                name[len(geometry_prefix):]: self.X_val[:, i]
                for i, name in enumerate(param_names)
                if name.startswith(geometry_prefix)
            } or None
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
        # ADDED: pooled (sum-then-divide) metrics — see pooled_validation_error() docstring.
        # Computed on the same time-masked slice as the macro table, so the two are comparable.
        if self.t_mask is not None:
            pooled_true = {k: np.asarray(v)[:, self.t_mask] for k, v in self.valid_y.items()}
            pooled_pred = {k: np.asarray(v)[:, self.t_mask] for k, v in self.y_pred.items()}
        else:
            pooled_true, pooled_pred = self.valid_y, self.y_pred
        self.pooled_metrics = _validation.pooled_validation_error(
            true_y=pooled_true, sim_y=pooled_pred
        )
        self._print_metrics()

    def _print_metrics(self):
        """Print a formatted metrics table (nanmean over kept time steps), then a pooled table."""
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

        # ADDED: pooled (micro-averaged) table — sums numerators/denominators across locations
        # before dividing once, instead of averaging per-location ratios (see validation.py).
        print(f"Pooled validation metrics (sum-then-divide over {mask_label}):")
        header2 = (f"{'Output':<20} {'R2 (pooled)':>12} {'RMSE (pooled)':>14} "
                   f"{'NRMSE (range)':>14} {'Mean Err':>12} {'Std Err':>10}")
        print(header2)
        print("-" * len(header2))
        for key in self.y_pred:
            r2p   = self.pooled_metrics['r2_pooled'][key]
            rmsep = self.pooled_metrics['rmse_pooled'][key]
            nrmse = self.pooled_metrics['nrmse_range'][key]
            me_p  = self.pooled_metrics['mean_error_pooled'][key]
            se_p  = self.pooled_metrics['std_error_pooled'][key]
            print(f"{key:<20} {r2p:>12.4f} {rmsep:>14.4e} {nrmse:>14.4%} "
                  f"{me_p:>12.4e} {se_p:>10.4e}")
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
        self.pooled_metrics = None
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

    def plot_scatter(self, output_dir=None, t=None, show=None):
        """
        Scatter plot of surrogate prediction vs OGS output at a single time step.
        Needs OGS reference data (load_validation()); in forward-UQ mode it prints
        a notice and returns [] rather than raising, so a bare call never crashes.

        Args:
            output_dir : str or Path or None — save location; defaults to engine dir.
            t          : float, list of floats, or None — time(s) in years to plot.
                         A list produces one PNG per time; the filename encodes the
                         time (…_t100000.png), so they do not overwrite each other.
                         None falls back to plots.scatter_t in the yaml, then to
                         the last time step.
            show       : callable or None — called with each saved path to display
                         it inline (e.g. the template's _show); None = don't display.

        Returns:
            list of Path — saved PNG file paths ([] when skipped).
        """
        self._check_plots_available()
        if self.valid_y is None:
            print("Plot 1 (scatter): skipped — no validation data.")
            return []
        t = t if t is not None else self.plots.get("scatter_t")
        d = self._resolve_output_dir(output_dir)

        # One PNG per requested time. A bare float stays a single plot, so this
        # is transparent to callers that pass one value (or none).
        times = t if isinstance(t, (list, tuple)) else [t]
        saved = []
        for one_t in times:
            saved += _plots.plot_scatter(
                self.valid_y, self.y_pred, self.metrics,
                self.output_qoi, self.n_train, d,
                t_values_array=self.t_values, scatter_t=one_t
            )
        return self._emit(saved, show=show)

    def plot_timeseries(self, z_interest=None, output_dir=None, show=None):
        """
        Stratigraphic column + concentration time series with uncertainty bands.
        Works with both validation data (two bands: OGS + surrogate) and
        forward_uq() output (one band: surrogate only).
        Requires config_path to have been passed to __init__.

        Args:
            z_interest : list of float or None — depths to plot; None falls back to
                         plots.z_interest, then to all trained depths.
            output_dir : str or Path or None.
            show       : callable or None — display each saved path inline.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        # valid_y is None after forward_uq(); plot_timeseries handles that case
        # by drawing only the surrogate band (no OGS reference lines)
        return self._emit(_plots.plot_timeseries(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units,
        ), show=show)

    def plot_timeseries_grid(self, z_interest=None, output_dir=None, show=None):
        """
        Single figure: stratigraphy column on the left, one time-series panel
        per depth stacked on the right. All depths in a single PNG.

        Args:
            z_interest : list of float or None — None falls back to plots.z_interest,
                         then to all trained depths.
            output_dir : str or Path or None.
            show       : callable or None — display each saved path inline.

        Returns:
            list of Path — saved PNG file paths (single element).
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        return self._emit(_plots.plot_timeseries_grid(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t_start=self.t_start, qoi_unit=self.qoi_unit,
            sampled_units=self.sampled_units,
        ), show=show)

    def plot_sobol(self, z_interest=None, output_dir=None, show=None):
        """
        Sobol total-order and first-order sensitivity index heatmaps over time.

        Args:
            z_interest : list of float or None — None falls back to plots.z_interest,
                         then to all trained depths.
            output_dir : str or Path or None.
            show       : callable or None — display each saved path inline.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        from .bayesvalidrox import Sobol
        print("Computing Sobol indices (may take a moment)...")
        sobol   = Sobol(self.engine)
        indices = sobol.calc_indices(plot_type='line', save=False, plot=False)
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        return self._emit(
            _plots.plot_sobol_heatmap(indices, z, self.output_qoi, self.n_train, d,
                                      t_start=self.t_start),
            show=show)

    def plot_distribution(self, z=None, t=None, output_dir=None, show=None):
        """
        Subplot grid of histograms comparing OGS output and surrogate predictions.
        Needs OGS reference data; in forward-UQ mode it prints a notice and returns
        [] rather than raising.

        Rows = depths (z), columns = time steps (t).  Scalar inputs are accepted
        and promoted to one-element lists automatically.

        Args:
            z          : float, list of float, or None — depth(s). None falls back to
                         plots.dist_z, then plots.z_interest / all trained depths.
            t          : float, list of float, or None — time(s) in years. None falls
                         back to plots.dist_t, then plots.profile_t, then 4 evenly
                         spaced steps across the available range.
            output_dir : str or Path or None.
            show       : callable or None — display the saved path inline.

        Returns:
            list of Path — saved PNG file paths ([] when skipped).
        """
        self._check_plots_available()
        if self.valid_y is None:
            print("Plot 4 (distribution): skipped — no validation data.")
            return []
        if z is None:
            z = self.plots.get("dist_z") or self._z_for_plot(None)
        if t is None:
            t = self.plots.get("dist_t") or self.plots.get("profile_t")
        if t is None:
            n_steps = len(self.t_values)
            indices = [int(round(i)) for i in np.linspace(0, n_steps - 1, min(4, n_steps))]
            t = [self.t_values[i] for i in indices]
        d = self._resolve_output_dir(output_dir)
        return self._emit([_plots.plot_distribution(
            self.valid_y, self.y_pred, self.t_values,
            z=z, t=t,
            output_qoi=self.output_qoi, n_init=self.n_train, output_dir=d,
            qoi_unit=self.qoi_unit
        )], show=show)

    def plot_depth_profile(self, t=None, z_interest=None, output_dir=None, show=None):
        """
        Concentration vs depth at a fixed time (the inverse of plot_timeseries).
        Plots surrogate mean ± 1σ across all trained depths at the chosen time point,
        with OGS reference bands when validation data is available.

        Args:
            t          : float, list of float, or None — time(s) in years to plot;
                         None falls back to plots.profile_t, then the last time step.
                         A list produces one file per time.
            z_interest : list of float or None — None falls back to plots.z_interest,
                         then to all trained depths.
            output_dir : str or Path or None.
            show       : callable or None — display each saved path inline.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        t = t if t is not None else self.plots.get("profile_t")
        z = z_interest if z_interest is not None else (self.plots.get("profile_z") or self.z_interest)
        d = self._resolve_output_dir(output_dir)
        return self._emit(_plots.plot_depth_profile(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, t_start=self.t_start, qoi_unit=self.qoi_unit
        ), show=show)

    def plot_depth_profile_gif(self, t=None, z_interest=None, output_dir=None,
                               n_interp=None, fps=None, show=None):
        """
        Animated depth profile (GIF): the plume evolving smoothly over time.

        Same style as plot_depth_profile; consecutive time steps are interpolated
        so the plume morphs rather than jumping. Works with both validation data
        (OGS + surrogate bands) and forward_uq() output (surrogate band only).

        Args:
            t          : list of float or None — time steps (years) to animate
                         through, in increasing order; None falls back to
                         plots.gif.t, then plots.profile_t, then all available steps.
            z_interest : list of float or None — None falls back to plots.z_interest,
                         then to all trained depths.
            output_dir : str or Path or None.
            n_interp   : int or None — blended frames between each pair of time steps
                         (higher = smoother, longer GIF); None falls back to
                         plots.gif.n_interp, then 10.
            fps        : int or None — playback speed in frames per second; None falls
                         back to plots.gif.fps, then 6.
            show       : callable or None — display the saved GIF inline.

        Returns:
            list of Path — [gif_path] (single element).
        """
        self._check_plots_available()
        self._require_prediction()
        self._require_base_config()
        gif = self.plots.get("gif") or {}
        if t is None:
            t = gif.get("t", self.plots.get("profile_t"))
        n_interp = n_interp if n_interp is not None else gif.get("n_interp", 10)
        fps      = fps      if fps      is not None else gif.get("fps", 6)
        z = z_interest if z_interest is not None else (self.plots.get("profile_z") or self.z_interest)
        d = self._resolve_output_dir(output_dir)
        return self._emit(_plots.plot_depth_profile_gif(
            self.valid_y, self.y_pred, self.t_values,
            self.base_config, z, self.output_qoi, self.n_train, d,
            t=t, t_start=self.t_start, qoi_unit=self.qoi_unit,
            n_interp=n_interp, fps=fps
        ), show=show)

    def plot_surrogate_uncertainty(self, x_sample=None, z_interest=None,
                                   output_dir=None, show=None):
        """
        Evaluate the surrogate on a single input parameter set and plot the
        predicted mean ± std concentration over time.

        Args:
            x_sample   : array-like of shape (n_params,) or (1, n_params), or None.
                         When None, the sample at row plots.uq_sample_index (default 0)
                         of the evaluation set is used. Pass an explicit vector — e.g.
                         reader.X_val[5] or reader.X_val.mean(axis=0) — to plot a
                         different input scenario.
            z_interest : list of float or None — None falls back to plots.z_interest,
                         then to all trained depths.
            output_dir : str or Path or None.
            show       : callable or None — display each saved path inline.

        Returns:
            list of Path — saved PNG file paths.
        """
        self._check_plots_available()
        self._require_prediction()
        if x_sample is None:
            idx = self.plots.get("uq_sample_index", 0)
            x_sample = self.X_val[idx]
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)

        x_2d = np.atleast_2d(x_sample)
        y_mean, y_std = self.evaluate(x_2d)
        return self._emit(_plots.plot_surrogate_uncertainty(
            y_mean, y_std, self.t_values,
            z, self.output_qoi, self.n_train, d,
            qoi_unit=self.qoi_unit
        ), show=show)

    def _t_start_idx(self):
        """Leading time steps to skip, derived from self.t_start (a time VALUE)."""
        if self.t_start is None or self.t_values is None:
            return 0
        return int(np.searchsorted(np.asarray(self.t_values), self.t_start))

    def plot_uncertainty_calibration(self, z_interest=None, output_dir=None, show=None):
        """Observed vs nominal coverage of the surrogate's error bars.

        Works for PCE and GP alike. ~68% of true values should fall inside +-1 sigma
        and ~95% inside +-2 sigma; points below the diagonal mean the surrogate is
        overconfident. This is the objective test of whether the error bars - and so
        every uncertainty band in the other plots - can be believed.

        Needs validation data (skips itself without it).

        Returns:
            list of Path - saved PNG file paths.
        """
        self._check_plots_available()
        self._require_prediction()
        if self.valid_y is None:
            print("  plot_uncertainty_calibration: no validation data - skipped.")
            return []
        z = self._z_for_plot(z_interest)
        d = self._resolve_output_dir(output_dir)
        return self._emit(_plots.plot_uncertainty_calibration(
            self.valid_y, self.y_pred, self.y_std, self.output_qoi,
            self.n_train, d, z_interest=z, t_start_idx=self._t_start_idx()
        ), show=show)

    # ------------------------------------------------------------------ #
    #  Run-all orchestration                                               #
    # ------------------------------------------------------------------ #

    def run_all(self, output_dir=None, show=None):
        """
        Generate every diagnostic plot, save metrics, and build the HTML report —
        the whole read pipeline in one call. Every per-plot option (depths, time
        steps, gif speed, uq sample) defaults from self.plots inside each method,
        and scatter/distribution skip themselves cleanly without validation data —
        so this is just the call order. To change what a plot shows, edit the yaml
        `plots:` block.

        Args:
            output_dir : str or Path or None — save location; defaults to engine dir.
            show       : callable or None — called with each saved path so a
                         notebook front-end can display it inline. Ignored if None.

        Returns:
            Path — the written report.html.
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
        # Uncertainty-quality plots: valid for PCE and GP, most informative for GP.
        print("\nGenerating Plot 7: uncertainty calibration...")
        self.plot_uncertainty_calibration(output_dir=d, show=show)

        print("\nBuilding HTML report...")
        report_path = self.build_report(output_dir=d)
        print(f"  Open in a browser: {report_path}")
        return report_path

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
            ("Depths",          ', '.join(
                f"{z:.1f} m" if isinstance(z, (int, float)) else str(z).replace('_', ' ')
                for z in self.z_interest
            )),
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
        provenance = self.manifest or None

        # subtitle: "engine_v1 — aPCE_FastARDExtended_I-129_12N_500TP_q05d5"
        # (version dir + descriptive label from the manifest), falling back to the
        # engine file stem for legacy engines with no manifest.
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
