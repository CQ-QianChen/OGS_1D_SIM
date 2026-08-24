"""
uq_config.py - Single source of truth for one decision_support_uq run.

Deliberately much smaller than the surrogate box's Experiment: this box
never trains anything, so it has no notion of case/sampling/PCE options -
only "which engine.pkl to load" and "what to plot it against." Everything
about how the engine was trained (case, qoi, z_interest, training size) is
read back from the engine's own engine.pkl.manifest.json by SurrogateReader,
not from this config.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# This box's own root - decision_support_uq/. uq_config.py lives in src/, so
# the box root is one level up.
BOX_DIR = Path(__file__).resolve().parents[1]


@dataclass
class UQConfig:
    """A fully-resolved decision_support_uq run, loaded from one yaml file."""
    name: str
    path: Path
    raw: dict

    @classmethod
    def load(cls, path):
        """Load a uq_config yaml. `path` may be absolute, relative to the
        box dir, or a bare name resolved under input/ - the same folder the
        matching .sh script lives in, same convention as the sampling box's
        sampling_config_{case}.yaml sitting next to its .sh in sampling/input/."""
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

    # ---- resolved paths ---------------------------------------------------- #
    @property
    def surrogate_file(self):
        """Path to the engine.pkl to load, resolved relative to this box's dir."""
        if "surrogate_file" not in self.raw:
            raise KeyError(f"UQ config '{self.name}' is missing required key: 'surrogate_file'")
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
        """List of plot names, or 'all' for run_all()."""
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

    # ---- human-readable plan --------------------------------------------- #
    def describe(self):
        lines = [
            f"UQ config  : {self.name}   ({self.path})",
            f"Surrogate  : {self.surrogate_file}",
            f"Validation : {self.validation_file or '(none - forward_uq will be used)'}",
            f"UQ samples : {self.n_samples}  (sample_path={self.sample_path or 'generate'})",
            f"Plotting   : {self.what_to_plot}",
        ]
        return "\n".join(lines)
