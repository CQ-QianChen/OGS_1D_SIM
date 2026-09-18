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

    def apply_overrides(self, uq=None, validation=None):
        """Override uq:/validation: keys with CLI values. None values are
        skipped. Only changes the config in memory, not the yaml file."""
        for key, overrides in (("uq", uq), ("validation", validation)):
            given = {k: v for k, v in (overrides or {}).items() if v is not None}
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
        from list_engines import resolve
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

    def _resolved_or_none(self, value):
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else (BOX_DIR / p).resolve()

    # ---- uq: block ---------------------------------------------------------- #
    @property
    def uq(self):
        return self.raw.get("uq") or {}

    @property
    def n_samples(self):
        return int(self.uq.get("n_samples", 10000))

    @property
    def sample_path(self):
        return self._resolved_or_none(self.uq.get("sample_path"))

    @property
    def what_to_plot(self):
        """List of plot names, or 'all'."""
        return self.uq.get("what_to_plot", "all")

    # ---- validation: block --------------------------------------------------- #
    @property
    def validation(self):
        return self.raw.get("validation") or {}

    @property
    def validation_file(self):
        return self._resolved_or_none(self.validation.get("validation_file"))

    @property
    def t_start(self):
        return self.validation.get("t_start")

    @property
    def scatter_t(self):
        return self.validation.get("scatter_t")

    @property
    def dist_z(self):
        return self.validation.get("dist_z")

    @property
    def dist_t(self):
        return self.validation.get("dist_t")

    @property
    def profile_t(self):
        return self.validation.get("profile_t")

    @property
    def gif(self):
        return self.validation.get("gif") or {"n_interp": 10, "fps": 8}

    # ---- summary ------------------------------------------------------------- #
    def describe(self):
        lines = [
            f"UQ config  : {self.name}   ({self.path})",
            f"Surrogate  : {self.surrogate_file}"
            + (f"   <- {self._selected_by_number}"
               if self._selected_by_number else ""),
            f"Validation : {self.validation_file or '(none - forward_uq will be used)'}",
            f"UQ samples : {self.n_samples}  (sample_path={self.sample_path or 'generate'})",
            f"Plotting   : {self.what_to_plot}",
        ]
        return "\n".join(lines)
