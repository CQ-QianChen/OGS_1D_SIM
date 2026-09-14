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
WORKFLOW_DIR = Path(__file__).resolve().parents[1]
# The box whose input/ holds the uq_config yamls; library code no longer
# lives inside it, so this is named rather than derived from __file__.
BOX_DIR = WORKFLOW_DIR / "decision_support_uq"


@dataclass
class UQConfig:
    """A fully-resolved decision_support_uq run, loaded from one yaml file."""
    name: str
    path: Path
    raw: dict
    # Set by select_engine() when the engine was chosen as --case N --engine V,
    # so describe() can show which pair produced the path. None when the yaml's
    # own surrogate_file was used.
    _selected_by_number: str | None = None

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

    def apply_overrides(self, uq=None, validation=None):
        """Merge CLI-supplied settings on top of whatever the yaml already has,
        only overriding the keys actually given (a None value means "not passed
        on the CLI", not "clear this field").

        Same contract as the surrogate box's Experiment.apply_sampling_overrides:
        this edits the in-memory config only - the yaml file on disk is never
        written. Nothing here feeds a fingerprint (this box does not train), so
        an override just changes what gets plotted into the engine's directory.

        Args:
            uq         : dict subset of the uq: block to override, or None
            validation : dict subset of the validation: block to override, or None
        """
        for key, overrides in (("uq", uq), ("validation", validation)):
            given = {k: v for k, v in (overrides or {}).items() if v is not None}
            if not given:
                continue
            node = self.raw.get(key) or {}
            node.update(given)
            self.raw[key] = node

    # ---- resolved paths ---------------------------------------------------- #
    def select_engine(self, case_no, engine_no):
        """Point this run at an engine by (case number, engine version) instead
        of by path, resolving the pair through the same registry list_engines.py
        prints. Sets surrogate_file in the in-memory config, so everything
        downstream is unaware it was chosen by number.

        Both numbers must be given together - a case with no engine is ambiguous,
        and an engine with no case cannot be resolved. Does nothing if neither is.
        """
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
        """Path to the engine.pkl to load, resolved relative to this box's dir."""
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
            f"Surrogate  : {self.surrogate_file}"
            + (f"   <- {self._selected_by_number}"
               if self._selected_by_number else ""),
            f"Validation : {self.validation_file or '(none - forward_uq will be used)'}",
            f"UQ samples : {self.n_samples}  (sample_path={self.sample_path or 'generate'})",
            f"Plotting   : {self.what_to_plot}",
        ]
        return "\n".join(lines)
