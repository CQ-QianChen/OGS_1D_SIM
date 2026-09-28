"""
uq_config.py - Settings for one decision_support_uq run.

Only says which engine.pkl to load and what to plot. How the engine was
trained is read from its engine.pkl.manifest.json.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# decision_support_uq/
BOX_DIR = Path(__file__).resolve().parents[1]


@dataclass
class UQConfig:
    """One decision_support_uq run, loaded from a yaml file."""
    name: str
    path: Path
    raw: dict
    # Set by select_engine() when --case/--engine were used
    _selected_by_number: str | None = None

    @classmethod
    def load(cls, path):
        """Load a uq_config yaml. A bare name is looked up in input/."""
        p = Path(path)
        if not p.is_absolute():
            for cand in (BOX_DIR / p, BOX_DIR / "input" / p):
                if cand.exists():
                    p = cand
                    break
        p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(
                f"UQ config not found: {path}\n"
                f"Looked in: {BOX_DIR / 'input'}"
            )
        with open(p, "r") as f:
            raw = yaml.safe_load(f) or {}
        return cls(name=p.stem, path=p, raw=raw)

    def apply_overrides(self, uq=None, validation=None, forward_uq=None, general=None):
        """Override uq:/validation:/forward_uq:/general: keys with CLI values.
        None values are skipped. Only changes the config in memory, not the yaml file."""
        mapping = {
            "general": general,
            "forward_uq": forward_uq or uq,
            "uq": uq or forward_uq,
            "validation": validation,
        }
        for key, overrides in mapping.items():
            if overrides is None:
                continue
            given = {k: v for k, v in overrides.items() if v is not None}
            if not given:
                continue
            node = self.raw.get(key) or {}
            node.update(given)
            self.raw[key] = node

    # ---- resolved paths ---------------------------------------------------- #
    def select_engine(self, case_no, engine_no):
        """Set surrogate_file from --case N --engine V (see list_engines.py).
        Both or neither must be given."""
        if case_no is None and engine_no is None:
            return
        if case_no is None or engine_no is None:
            raise ValueError(
                "--case and --engine must be given together. "
                "Run `python list_engines.py` to see the available pairs."
            )
        try:
            from decision_support_uq.list_engines import resolve
        except ImportError:
            import importlib
            resolve = importlib.import_module("list_engines").resolve
        path, case_name = resolve(case_no, engine_no)
        self.raw["surrogate_file"] = str(path)
        self._selected_by_number = f"case {case_no} ({case_name}) engine v{engine_no}"

    @property
    def surrogate_file(self):
        """engine.pkl to load, relative to decision_support_uq/."""
        if "surrogate_file" not in self.raw:
            raise KeyError(
                f"UQ config '{self.name}' is missing required key: 'surrogate_file'.\n"
                f"Either set it in the yaml, or pass --case N --engine V "
                f"(see `python list_engines.py`)."
            )
        p = Path(self.raw["surrogate_file"])
        return p if p.is_absolute() else (BOX_DIR / p).resolve()

    # ---- sites: block (map comparison, several engines at once) ------------- #
    @property
    def sites(self):
        """Entries of the sites: block ([] for single-engine configs).

        surrogate_file is resolved, and unit_factor / qoi_unit are added from
        the site's own units: block (falls back to general.units).
        """
        raw_sites = self.raw.get("sites") or []
        out = []
        for i, site in enumerate(raw_sites):
            if not isinstance(site, dict):
                raise ValueError(
                    f"UQ config '{self.name}': sites[{i}] must be a mapping "
                    f"with at least 'surrogate_file' and 'state'."
                )
            entry = dict(site)
            if "surrogate_file" not in entry:
                raise KeyError(
                    f"UQ config '{self.name}': sites[{i}] is missing "
                    f"'surrogate_file'."
                )
            if "state" not in entry and (
                    entry.get("lon") is None or entry.get("lat") is None):
                raise KeyError(
                    f"UQ config '{self.name}': sites[{i}] needs a 'state' "
                    f"(or an explicit lon/lat pair) to place its marker."
                )
            entry["surrogate_file"] = self._resolved_or_none(
                entry["surrogate_file"])
            entry.setdefault("label", entry.get("state", f"site {i + 1}"))
            # factor depends on each site's area and inventory
            site_units = entry.get("units", self.units)
            factor, target = self._resolve_units(site_units)
            entry["unit_factor"] = factor
            entry["qoi_unit"] = target
            out.append(entry)
        return out

    # ---- map_comparison: block ---------------------------------------------- #
    @property
    def map_comparison(self):
        return self.raw.get("map_comparison") or {}

    @property
    def map_comparison_enabled(self):
        return bool(self.map_comparison.get("enabled", True)) and bool(self.sites)

    @property
    def map_what_to_plot(self):
        """Plot type drawn for every site (exactly one)."""
        val = self.map_comparison.get("what_to_plot", "map_panel")
        if isinstance(val, (list, tuple)):
            if len(val) != 1:
                raise ValueError(
                    f"UQ config '{self.name}': map_comparison.what_to_plot takes "
                    f"exactly one plot type (the same one is drawn for every "
                    f"site), but got {list(val)}."
                )
            return str(val[0])
        return str(val)

    @property
    def map_panel_dpi(self):
        return int(self.map_comparison.get("panel_dpi", 300))

    @property
    def map_show_stratigraphy(self):
        """Show the stratigraphic column in map_panel."""
        return bool(self.map_comparison.get("show_stratigraphy", True))

    @property
    def map_english_labels(self):
        """Print state names in English instead of German."""
        return bool(self.map_comparison.get("english_labels", True))

    @property
    def map_mode(self):
        """forwardUQ or validation."""
        return str(self.map_comparison.get("mode", "forwardUQ"))

    def _resolved_or_none(self, value):
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else (BOX_DIR / p).resolve()

    # ---- general: block (single point of truth) ----------------------------- #
    @property
    def general(self):
        return self.raw.get("general") or {}

    @property
    def z_interest(self):
        return self.general.get("z_interest")

    @property
    def t_interest(self):
        val = self.general.get("t_interest")
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return [float(x) for x in val]
        return float(val)

    @property
    def threshold(self):
        val = self.general.get("threshold")
        return float(val) if val is not None else None

    @property
    def yscale(self):
        mc = self.raw.get("map_comparison") or {}
        plots = self.raw.get("plots") or {}
        val = self.general.get("yscale") or mc.get("yscale") or plots.get("yscale", "linear")
        if val is None:
            return "linear"
        s = str(val).lower()
        return "symlog" if s in ("symlog", "log") else s

    @property
    def linthresh(self):
        mc = self.raw.get("map_comparison") or {}
        plots = self.raw.get("plots") or {}
        val = self.general.get("linthresh") or mc.get("linthresh") or plots.get("linthresh")
        return float(val) if val is not None else None

    @property
    def xscale(self):
        mc = self.raw.get("map_comparison") or {}
        plots = self.raw.get("plots") or {}
        val = self.general.get("xscale") or mc.get("xscale") or plots.get("xscale", "linear")
        if val is None:
            return "linear"
        s = str(val).lower()
        return "symlog" if s in ("symlog", "log") else s

    @property
    def xlinthresh(self):
        mc = self.raw.get("map_comparison") or {}
        plots = self.raw.get("plots") or {}
        val = self.general.get("xlinthresh") or mc.get("xlinthresh") or plots.get("xlinthresh")
        return float(val) if val is not None else None

    @property
    def t_start(self):
        if "t_start" in self.general:
            return self.general.get("t_start")
        return self.validation.get("t_start")


    @staticmethod
    def _resolve_units(units_cfg):
        """(factor, target unit) for one units block, see units.py."""
        from .units import resolve_unit_conversion
        return resolve_unit_conversion(units_cfg)

    @property
    def units(self):
        if "units" in self.general:
            return self.general.get("units")
        return self.general.get("qoi_unit")

    @property
    def conversion_factor(self):
        from .units import resolve_unit_conversion
        factor, _ = resolve_unit_conversion(self.units)
        return factor

    @property
    def target_unit(self):
        from .units import resolve_unit_conversion
        _, target = resolve_unit_conversion(self.units)
        return target

    @property
    def qoi_unit(self):
        # Unified unit string; None indicates auto-detect native unit
        return self.target_unit

    @property
    def plot_format(self):
        val = self.general.get("plot_format", ["png"])
        if val is None:
            return ["png"]
        if isinstance(val, str):
            val = [val]
        return [str(f).lower().lstrip(".") for f in val]

    @property
    def paper_mode(self):
        # Default is True (normal paper size: ~6.8 in width) unless explicitly disabled
        val = self.general.get("paper_mode")
        if val is None:
            style = self.general.get("plot_size") or self.general.get("style")
            if style is not None and str(style).lower() in ("widescreen", "wide", "dashboard", "screen"):
                return False
            return True
        return bool(val)

    @property
    def dpi(self):
        val = self.general.get("dpi", 300)
        return int(val) if val is not None else 300

    # ---- forward_uq: block (predictive UQ) ---------------------------------- #
    @property
    def is_legacy(self):
        return "forward_uq" not in self.raw and "general" not in self.raw

    @property
    def forward_uq(self):
        return self.raw.get("forward_uq") or self.raw.get("uq") or {}

    @property
    def forward_uq_enabled(self):
        if not self.is_legacy:
            return bool(self.forward_uq.get("enabled", True))
        # Legacy: forward UQ only if no validation file is given
        return self.validation_file is None

    @property
    def forward_uq_what_to_plot(self):
        if not self.is_legacy:
            return self.forward_uq.get("what_to_plot", [])
        if self.forward_uq_enabled:
            return self.raw.get("uq", {}).get("what_to_plot", [])
        return []

    @property
    def n_samples(self):
        return int(self.forward_uq.get("n_samples", 10000))

    @property
    def sample_path(self):
        return self._resolved_or_none(self.forward_uq.get("sample_path"))

    @property
    def sobol_opts(self):
        return self.forward_uq.get("sobol") or {}

    @property
    def gif(self):
        return self.forward_uq.get("gif") or self.validation.get("gif") or {"enabled": False, "n_interp": 10, "fps": 8}

    # Backward compatibility for legacy uq: block
    @property
    def uq(self):
        return self.forward_uq

    @property
    def what_to_plot(self):
        """Legacy access to what_to_plot."""
        return self.forward_uq.get("what_to_plot", "all")

    # ---- validation: block --------------------------------------------------- #
    @property
    def validation(self):
        return self.raw.get("validation") or {}

    @property
    def validation_enabled(self):
        if not self.is_legacy:
            return bool(self.validation.get("enabled", True))
        # Legacy: validation enabled if validation_file is provided
        return self.validation_file is not None

    @property
    def validation_file(self):
        return self._resolved_or_none(self.validation.get("validation_file"))

    @property
    def save_metrics(self):
        return bool(self.validation.get("save_metrics", True))

    @property
    def validation_what_to_plot(self):
        if not self.is_legacy:
            return self.validation.get("what_to_plot", [])
        if self.validation_enabled:
            return self.raw.get("uq", {}).get("what_to_plot", [])
        return []

    # Legacy per-plot properties (fallback to general z_interest / t_interest)
    @property
    def scatter_t(self):
        val = self.validation.get("scatter_t", self.t_interest)
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return [float(x) for x in val]
        return float(val)

    @property
    def dist_z(self):
        return self.validation.get("dist_z", self.z_interest)

    @property
    def dist_t(self):
        val = self.validation.get("dist_t", self.t_interest)
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return [float(x) for x in val]
        return float(val)

    @property
    def profile_t(self):
        val = self.validation.get("profile_t", self.t_interest)
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return [float(x) for x in val]
        return float(val)

    # ---- summary ------------------------------------------------------------- #
    def describe(self):
        lines = [
            f"UQ config  : {self.name}   ({self.path})",
            f"Surrogate  : {self.surrogate_file}"
            + (f"   <- {self._selected_by_number}"
               if self._selected_by_number else ""),
        ]
        if self.z_interest is not None:
            lines.append(f"Depth scope: {self.z_interest}")
        if self.t_interest is not None:
            lines.append(f"Time scope : {self.t_interest}")
        if self.threshold is not None:
            lines.append(f"Threshold  : {self.threshold}")
        if self.conversion_factor != 1.0 or self.qoi_unit is not None:
            factor_info = f" (scale factor: {self.conversion_factor:.3e})" if self.conversion_factor != 1.0 else ""
            lines.append(f"Units      : {self.qoi_unit}{factor_info}")
        size_label = "paper size (Overleaf publication-ready)" if self.paper_mode else "widescreen"
        lines.append(f"Plot layout: {size_label}")
        if self.forward_uq_enabled:
            plots_fwd = self.forward_uq_what_to_plot
            lines.append(f"Forward UQ : enabled ({self.n_samples} samples) -> plots: {plots_fwd}")
        else:
            lines.append("Forward UQ : disabled")
        if self.validation_enabled:
            plots_val = self.validation_what_to_plot
            val_file = self.validation_file.name if self.validation_file else "(auto-manifest)"
            lines.append(f"Validation : enabled ({val_file}) -> plots: {plots_val}")
        else:
            lines.append("Validation : disabled")
        return "\n".join(lines)
