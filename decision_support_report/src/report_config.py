"""
report_config.py - Configuration parser for decision_support_report.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

BOX_DIR = Path(__file__).resolve().parents[1]


@dataclass
class ReportConfig:
    """Configuration for decision_support_report plotting and report generation."""
    name: str
    path: Path
    raw: Dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> ReportConfig:
        p = Path(path)
        if not p.is_absolute():
            for cand in (BOX_DIR / p, BOX_DIR / "input" / p):
                if cand.exists():
                    p = cand
                    break
        p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(
                f"Report config not found: {path}\nLooked in: {BOX_DIR / 'input'}"
            )
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(name=p.stem, path=p, raw=raw)

    # ---- 1. Evaluated Samples ----------------------------------------------- #
    @property
    def samples_path(self) -> Optional[Path]:
        p = self.raw.get("samples") or self.raw.get("samples_path")
        if not p:
            return None
        path = Path(p)
        return path if path.is_absolute() else (BOX_DIR / path).resolve()

    # ---- 2. Validation Overlay ---------------------------------------------- #
    @property
    def validation_file(self) -> Optional[Path]:
        val = self.raw.get("validation_file")
        if not val and isinstance(self.raw.get("validation"), dict):
            val = self.raw["validation"].get("validation_file")
        if not val:
            return None
        path = Path(val)
        return path if path.is_absolute() else (BOX_DIR / path).resolve()

    @property
    def validation_enabled(self) -> bool:
        val = self.raw.get("validation")
        if isinstance(val, dict):
            return bool(val.get("enabled", True))
        if isinstance(val, bool):
            return val
        return self.validation_file is not None

    # ---- 3. General plotting settings --------------------------------------- #
    @property
    def general(self) -> Dict[str, Any]:
        return self.raw.get("general") or {}

    @property
    def z_interest(self) -> Optional[List[Any]]:
        z = self.general.get("z_interest")
        if z is None:
            return None
        return [z] if isinstance(z, (str, int, float)) else list(z)

    @property
    def t_interest(self) -> Optional[List[float]]:
        t = self.general.get("t_interest")
        if t is None:
            return None
        t_list = [t] if isinstance(t, (int, float)) else list(t)
        return [float(x) for x in t_list]

    @property
    def t_start(self) -> Optional[float]:
        val = self.general.get("t_start")
        return float(val) if val is not None else None

    @property
    def threshold(self) -> Optional[float]:
        val = self.general.get("threshold")
        return float(val) if val is not None else None

    @property
    def plot_format(self) -> List[str]:
        fmt = self.general.get("plot_format", ["svg"])
        return [fmt] if isinstance(fmt, str) else list(fmt)

    @property
    def dpi(self) -> int:
        return int(self.general.get("dpi", 300))

    @property
    def paper_mode(self) -> bool:
        return bool(self.general.get("paper_mode", True))

    @property
    def units(self) -> Dict[str, Any]:
        return self.general.get("units") or {}

    @property
    def unit_factor(self) -> float:
        return float(self.units.get("factor", 1.0))

    @property
    def qoi_unit(self) -> Optional[str]:
        target = self.units.get("target")
        return str(target).strip() if target is not None else None

    @property
    def yscale(self) -> str:
        return str(self.general.get("yscale", "linear"))

    @property
    def linthresh(self) -> Optional[float]:
        val = self.general.get("linthresh")
        return float(val) if val is not None else None

    @property
    def xscale(self) -> str:
        return str(self.general.get("xscale", "linear"))

    @property
    def xlinthresh(self) -> Optional[float]:
        val = self.general.get("xlinthresh")
        return float(val) if val is not None else None

    # ---- 4. What to plot ---------------------------------------------------- #
    @property
    def what_to_plot(self) -> List[str]:
        val = self.raw.get("what_to_plot")
        if val is None:
            return ["timeseries", "timeseries_grid"]
        if val == "all" or val == ["all"]:
            return [
                "timeseries", "timeseries_grid", "profile", "distribution",
                "sobol_ranking", "sobol", "surrogate_uncertainty"
            ]
        return [val] if isinstance(val, str) else list(val)

    @property
    def sobol_opts(self) -> Dict[str, Any]:
        return self.raw.get("sobol") or {"min_sensitivity": 0.01}

    # ---- 5. Map comparison -------------------------------------------------- #
    @property
    def map_comparison(self) -> Dict[str, Any]:
        return self.raw.get("map_comparison") or {}

    @property
    def sites(self) -> List[Dict[str, Any]]:
        raw_sites = self.raw.get("sites") or []
        out = []
        for i, site in enumerate(raw_sites):
            entry = dict(site)
            if "samples" in entry:
                p = Path(entry["samples"])
                entry["samples"] = p if p.is_absolute() else (BOX_DIR / p).resolve()
            out.append(entry)
        return out

    def apply_overrides(
        self,
        samples: Optional[str] = None,
        validation_file: Optional[str] = None,
        what_to_plot: Optional[List[str]] = None,
        z_interest: Optional[List[Any]] = None,
        t_interest: Optional[List[float]] = None,
        threshold: Optional[float] = None,
        yscale: Optional[str] = None,
        xscale: Optional[str] = None,
        widescreen: bool = False,
    ):
        if samples is not None:
            self.raw["samples"] = samples
        if validation_file is not None:
            self.raw["validation_file"] = validation_file
        if what_to_plot is not None:
            self.raw["what_to_plot"] = what_to_plot
        if z_interest is not None:
            self.raw.setdefault("general", {})["z_interest"] = z_interest
        if t_interest is not None:
            self.raw.setdefault("general", {})["t_interest"] = t_interest
        if threshold is not None:
            self.raw.setdefault("general", {})["threshold"] = threshold
        if yscale is not None:
            self.raw.setdefault("general", {})["yscale"] = yscale
        if xscale is not None:
            self.raw.setdefault("general", {})["xscale"] = xscale
        if widescreen:
            self.raw.setdefault("general", {})["paper_mode"] = False
