"""
uq_config.py - Settings for one decision_support_uq evaluation run.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

BOX_DIR = Path(__file__).resolve().parents[1]


@dataclass
class UQConfig:
    """Configuration for surrogate evaluation in decision_support_uq."""
    name: str
    path: Path
    raw: Dict[str, Any]
    _selected_by_number: Optional[str] = None

    @classmethod
    def load(cls, path: str | Path) -> UQConfig:
        p = Path(path)
        if not p.is_absolute():
            for cand in (BOX_DIR / p, BOX_DIR / "input" / p):
                if cand.exists():
                    p = cand
                    break
        p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(
                f"UQ config not found: {path}\nLooked in: {BOX_DIR / 'input'}"
            )
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(name=p.stem, path=p, raw=raw)

    def select_engine(self, case_no: Optional[int], engine_no: Optional[int]):
        """Override surrogate_file from --case N --engine V."""
        if case_no is None and engine_no is None:
            return
        if case_no is None or engine_no is None:
            raise ValueError("--case and --engine must be given together.")
        try:
            from decision_support_uq.list_engines import resolve
        except ImportError:
            import importlib
            resolve = importlib.import_module("list_engines").resolve
        path, case_name = resolve(case_no, engine_no)
        self.raw["surrogate_file"] = str(path)
        self._selected_by_number = f"case {case_no} ({case_name}) engine v{engine_no}"

    @property
    def surrogate_file(self) -> Path:
        if "surrogate_file" not in self.raw:
            raise KeyError(
                f"UQ config '{self.name}' is missing required key: 'surrogate_file'."
            )
        p = Path(self.raw["surrogate_file"])
        return p if p.is_absolute() else (BOX_DIR / p).resolve()

    @property
    def output_folder(self) -> Optional[str]:
        out = self.raw.get("output_folder") or self.raw.get("output")
        if isinstance(out, dict):
            val = out.get("version") or out.get("folder")
            return str(val).strip() if val is not None else None
        elif isinstance(out, str):
            return out.strip()
        return None

    @property
    def output_version(self) -> Optional[str]:
        return self.output_folder

    @property
    def is_validation(self) -> bool:
        """True if this evaluation run is for validation, False for forward UQ."""
        val = self.raw.get("validation")
        if isinstance(val, dict):
            return bool(val.get("enabled", True))
        return bool(val)

    # ---- Forward UQ options ------------------------------------------------ #
    @property
    def n_samples(self) -> int:
        if "n_samples" in self.raw:
            return int(self.raw["n_samples"])
        return int(self.raw.get("forward_uq", {}).get("n_samples", 10000))

    @property
    def sample_path(self) -> Optional[Path]:
        p = self.raw.get("sample_path") or self.raw.get("forward_uq", {}).get("sample_path")
        if not p:
            return None
        path = Path(p)
        return path if path.is_absolute() else (BOX_DIR / path).resolve()

    @property
    def compute_sobol(self) -> bool:
        if "compute_sobol" in self.raw:
            return bool(self.raw["compute_sobol"])
        return bool(self.raw.get("forward_uq", {}).get("compute_sobol", True))

    # ---- Validation options ------------------------------------------------ #
    @property
    def validation_opts(self) -> Dict[str, Any]:
        val = self.raw.get("validation_opts")
        if isinstance(val, dict):
            return val
        # fallback to legacy validation: dict
        legacy = self.raw.get("validation")
        if isinstance(legacy, dict):
            return legacy
        return {}

    @property
    def validation_samples_path(self) -> Optional[Path]:
        p = self.validation_opts.get("samples_path") or self.validation_opts.get("validation_file")
        if not p:
            return None
        path = Path(p)
        return path if path.is_absolute() else (BOX_DIR / path).resolve()

    @property
    def save_metrics(self) -> bool:
        return bool(self.validation_opts.get("save_metrics", True))

    def apply_overrides(
        self,
        output_folder: Optional[str] = None,
        version: Optional[str] = None,
        validation: Optional[bool] = None,
        n_samples: Optional[int] = None,
        sample_path: Optional[str] = None,
        sobol: Optional[bool] = None,
    ):
        out_f = output_folder or version
        if out_f is not None:
            self.raw["output_folder"] = out_f
        if validation is not None:
            self.raw["validation"] = validation
        if n_samples is not None:
            self.raw["n_samples"] = n_samples
        if sample_path is not None:
            self.raw["sample_path"] = sample_path
        if sobol is not None:
            self.raw["compute_sobol"] = sobol
        if sample_path is not None:
            self.raw.setdefault("forward_uq", {})["sample_path"] = sample_path
        if sobol is not None:
            self.raw.setdefault("forward_uq", {})["compute_sobol"] = sobol

    def describe(self) -> str:
        lines = [
            "=" * 60,
            f"  UQ Evaluation Config: {self.name}",
            "=" * 60,
            f"  Surrogate : {self.surrogate_file.name}",
        ]
        if self._selected_by_number:
            lines.append(f"  Selected  : {self._selected_by_number}")
        mode_str = "Validation (OGS benchmark comparison)" if self.is_validation else "Forward UQ (predictive uncertainty)"
        lines.append(f"  Mode      : {mode_str}")
        lines.append(f"  Version   : {self.output_version or 'auto-generated from metadata'}")
        if self.is_validation:
            lines.append(f"  Ref Data  : {self.validation_samples_path or 'auto-detect from manifest'}")
            lines.append(f"  Metrics   : {'Save metrics to .h5 & json' if self.save_metrics else 'Off'}")
        else:
            if self.sample_path:
                lines.append(f"  Samples   : {self.sample_path.name}")
            else:
                lines.append(f"  Samples   : {self.n_samples} prior samples")
            lines.append(f"  Sobol     : {'Compute & save Sobol indices' if self.compute_sobol else 'Off'}")
        lines.append("=" * 60)
        return "\n".join(lines)
