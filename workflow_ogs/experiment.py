"""
experiment.py - Single source of truth for one OGS-surrogate experiment.

The problem this solves
-----------------------
The three workflow stages (run_sampling -> surrogate_run -> surrogate_read) each
used to carry their OWN copy of the same settings: SETUP, sample size, seed,
sampling method, the z depths, the PCE options, ... The only thing linking a
stage's output to the next stage's input was a filename string rebuilt by hand
in every script, e.g.

    samples_500_seed21_sobol.npz

If any copy drifted (you bumped the size in stage 1 but not stage 2) the next
stage either crashed with "file not found" or - worse - silently loaded a stale
file and you trained on the wrong data without knowing.

This module replaces those scattered copies with ONE yaml file per experiment.
Every stage loads the same `Experiment` and asks it for paths and settings, so
the stages can no longer disagree. Each stage also drops a *manifest* (a small
JSON "receipt") next to its output recording exactly what produced it -
config hash, git sha, timestamp, how many samples succeeded - so every file on
disk remembers how it was made.

Usage
-----
    from experiment import Experiment
    exp = Experiment.load("experiments/setup2_n500.yaml")
    print(exp.describe())          # human-readable plan
    exp.training_path              # derived, never re-typed
    exp.engine_path                # derived from the same settings

This module deliberately imports nothing heavy (no BayesValidRox), so stage 1
stays fast. The PCE / ExpDesigns builders import BVR lazily, only when called.
"""
from __future__ import annotations

import json
import hashlib
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

# workflow_ogs/ - the directory that holds inputs/, Setup*/, experiments/, and
# this module. All derived paths hang off it, so an experiment file is portable.
WORKFLOW_DIR = Path(__file__).resolve().parent

_MANIFEST_SUFFIX = ".manifest.json"


# --------------------------------------------------------------------------- #
# Provenance helpers
# --------------------------------------------------------------------------- #
def _git_sha(cwd):
    """Short git SHA of the repo containing `cwd`, or None if unavailable."""
    try:
        out = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _hash_files(paths):
    """Short content hash over a set of files (used to detect stale outputs)."""
    h = hashlib.sha256()
    for p in sorted(str(Path(x)) for x in paths):
        try:
            h.update(Path(p).read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()[:12]


def manifest_path_for(target_file):
    """Path of the receipt that sits next to an output file."""
    return Path(str(target_file) + _MANIFEST_SUFFIX)


def read_manifest(target_file):
    """Return the receipt dict for an output file, or None if there is none."""
    man = manifest_path_for(target_file)
    if man.exists():
        try:
            return json.loads(man.read_text())
        except (OSError, json.JSONDecodeError):
            return None
    return None


# --------------------------------------------------------------------------- #
# Sampling sets
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SampleSet:
    """One sampling design (size + method + seed) and its canonical filename."""
    size: int
    method: str
    seed: int

    @property
    def filename(self):
        # The ONE place the samples_*.npz naming convention is defined.
        return f"samples_{self.size}_seed{self.seed}_{self.method}.npz"


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #
@dataclass
class Experiment:
    """A fully-resolved experiment, loaded from one yaml file."""
    name: str
    path: Path
    raw: dict
    workflow_dir: Path = WORKFLOW_DIR

    # ---- loading ---------------------------------------------------------- #
    @classmethod
    def load(cls, path):
        """
        Load an experiment yaml. `path` may be absolute, relative to the
        workflow dir, or a bare name resolved under experiments/.
        """
        p = Path(path)
        if not p.is_absolute():
            for cand in (WORKFLOW_DIR / p, WORKFLOW_DIR / "experiments" / p):
                if cand.exists():
                    p = cand
                    break
        p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(
                f"Experiment file not found: {path}\n"
                f"Looked in: {WORKFLOW_DIR / 'experiments'}"
            )
        with open(p, "r") as f:
            raw = yaml.safe_load(f) or {}
        return cls(name=p.stem, path=p, raw=raw)

    def _req(self, key):
        if key not in self.raw:
            raise KeyError(f"Experiment '{self.name}' is missing required key: '{key}'")
        return self.raw[key]

    # ---- top-level settings ---------------------------------------------- #
    @property
    def setup(self):
        return int(self._req("setup"))

    @property
    def qois(self):
        """Quantities simulated in stage 1 (the OGS run)."""
        return list(self.raw.get("qois", ["I-129", "I-129Flux"]))

    @property
    def node_tag(self):
        """Optional surrogate-output suffix, e.g. '12_nodes' -> Setup2_12_nodes."""
        return self.raw.get("node_tag")

    # ---- input files ------------------------------------------------------ #
    @property
    def parameters_path(self):
        return self.workflow_dir / "inputs" / f"setup_{self.setup}_parameters.yaml"

    @property
    def config_path(self):
        return self.workflow_dir / "inputs" / "config_python_bc.yaml"

    # ---- sampling --------------------------------------------------------- #
    def _sample_set(self, which):
        node = (self.raw.get("sampling") or {}).get(which)
        if node is None:
            return None
        return SampleSet(size=int(node["size"]),
                         method=str(node["method"]),
                         seed=int(node["seed"]))

    @property
    def train(self):
        ts = self._sample_set("train")
        if ts is None:
            raise KeyError(f"Experiment '{self.name}' requires sampling.train")
        return ts

    @property
    def val(self):
        """The validation SampleSet, or None if sampling.val is null/absent."""
        return self._sample_set("val")

    @property
    def cleanup(self):
        return bool((self.raw.get("sampling") or {}).get("cleanup", True))

    # ---- directories (model data is shared across node variants) ---------- #
    @property
    def model_setup_dir(self):
        # Stage-1 data always lives under Setup{N}; node variants reuse it.
        return self.workflow_dir / f"Setup{self.setup}"

    @property
    def surrogate_setup_dir(self):
        suffix = f"_{self.node_tag}" if self.node_tag else ""
        return self.workflow_dir / f"Setup{self.setup}{suffix}"

    @property
    def model_results_dir(self):
        return self.model_setup_dir / "model_results"

    @property
    def training_path(self):
        return self.model_results_dir / self.train.filename

    @property
    def validation_path(self):
        return None if self.val is None else self.model_results_dir / self.val.filename

    # ---- scratch dirs for the parallel OGS runs (kept at original defaults) #
    @property
    def model_base_dir(self):
        d = (self.raw.get("run_dirs") or {}).get("model_base")
        return Path(d) if d else self.workflow_dir.parent / "model" / "material_geometry_sampling_batch_runs"

    @property
    def output_base_dir(self):
        d = (self.raw.get("run_dirs") or {}).get("output_base")
        return Path(d) if d else self.workflow_dir.parent / "results" / "material_geometry_sampling_batch_runs"

    # ---- surrogate -------------------------------------------------------- #
    @property
    def surrogate(self):
        return self.raw.get("surrogate") or {}

    @property
    def output_qoi(self):
        return self.surrogate.get("output_qoi", "I-129")

    @property
    def z_interest(self):
        z = self.surrogate.get("z_interest")
        if z is None:
            raise KeyError(f"Experiment '{self.name}' requires surrogate.z_interest")
        return [float(v) for v in z]

    @property
    def t_interest(self):
        t = self.surrogate.get("t_interest")
        return None if t is None else [float(v) for v in t]

    @property
    def _q_tag(self):
        """Short suffix encoding q_norm and degree, e.g. '_q05d5'. Included in run_name
        so changing either value in the yaml automatically produces a different folder
        name — no silent overwrites."""
        s = self.surrogate
        q   = s.get("q_norm", 0.5)
        deg = s.get("degree", [5])
        if isinstance(deg, list):
            deg_str = "-".join(str(d) for d in deg)   # [4,5,6] -> "4-5-6"
        else:
            deg_str = str(int(deg))
        q_str = str(float(q)).replace(".", "")   # 0.5->"05", 0.75->"075", 1.0->"10"
        return f"_q{q_str}d{deg_str}"

    @property
    def run_name(self):
        """Unique name for this surrogate run: {type}_{reg}_{qoi}_{N}N_{n}TP_q{q}d{deg}.
        Every tunable hyperparameter appears here so re-training with different settings
        always lands in a new folder and never overwrites an existing engine."""
        s = self.surrogate
        mtype = s.get("type", "aPCE")
        reg = s.get("reg_method", "")
        base = f"{mtype}{'_' + reg if reg else ''}_{self.output_qoi}_{len(self.z_interest)}N_{self.train.size}TP"
        return base + self._q_tag

    @property
    def surrogate_results_dir(self):
        return self.surrogate_setup_dir / "surrogate_results" / self.run_name

    @property
    def engine_path(self):
        return self.surrogate_results_dir / f"engine_{self.run_name}.pkl"

    # ---- BVR option builders (lazy import - keeps stage 1 light) ---------- #
    def build_meta_model_opts(self):
        from bayesvalidrox import PCE
        s = self.surrogate
        return lambda inputs: PCE(
            input_obj=inputs,
            meta_model_type=s.get("type", "aPCE"),
            pce_reg_method=s.get("reg_method", "FastARDExtended"),
            pce_q_norm=s.get("q_norm", 0.5),
            pce_deg=s.get("degree", [5]),
        )

    def build_exp_design_opts(self, training_path):
        from bayesvalidrox import ExpDesigns
        n = self.train.size
        return lambda inputs: ExpDesigns(
            input_object=inputs,
            sampling_method="user" if training_path is not None else "sobol",
            n_init_samples=n,
        )

    # ---- plot settings (read directly by stage 3) ------------------------- #
    @property
    def plots(self):
        return self.raw.get("plots") or {}

    # ---- manifests / provenance ------------------------------------------ #
    def config_hash(self):
        """Content hash of the experiment file + the two input yamls it points to."""
        return _hash_files([self.path, self.parameters_path, self.config_path])

    def write_manifest(self, target_file, stage, extra=None):
        """Write a JSON receipt next to `target_file` and return its path."""
        payload = {
            "experiment": self.name,
            "stage": stage,
            "setup": self.setup,
            "created": datetime.now().isoformat(timespec="seconds"),
            "config_hash": self.config_hash(),
            "git_sha": _git_sha(self.workflow_dir),
        }
        if extra:
            payload.update(extra)
        man = manifest_path_for(target_file)
        man.parent.mkdir(parents=True, exist_ok=True)
        man.write_text(json.dumps(payload, indent=2) + "\n")
        return man

    # ---- guards (friendly errors instead of cryptic downstream crashes) --- #
    def require_training_data(self):
        if not self.training_path.exists():
            raise FileNotFoundError(
                f"Training data not found:\n  {self.training_path}\n\n"
                f"Run stage 1 first with this experiment "
                f"(EXPERIMENT = '{self.path.name}' in run_sampling.py)."
            )
        man = read_manifest(self.training_path)
        if man and man.get("setup") not in (None, self.setup):
            raise ValueError(
                f"Training data {self.training_path.name} was produced for setup "
                f"{man.get('setup')}, but this experiment is setup {self.setup}. "
                f"Re-run stage 1 or fix the config."
            )

    def require_engine(self):
        if not self.engine_path.exists():
            raise FileNotFoundError(
                f"Trained engine not found:\n  {self.engine_path}\n\n"
                f"Run stage 2 first with this experiment "
                f"(EXPERIMENT = '{self.path.name}' in surrogate_run_template.py)."
            )

    @staticmethod
    def validate_subset(requested, available, label="depth"):
        """Raise a clear error if any requested value is not in `available`."""
        if requested is None:
            return
        missing = [r for r in requested
                   if not any(abs(float(r) - float(a)) < 1e-6 for a in available)]
        if missing:
            raise ValueError(
                f"Requested {label}(s) {missing} were not in the trained set.\n"
                f"Available {label}s: {sorted(float(a) for a in available)}"
            )

    # ---- human-readable plan --------------------------------------------- #
    def describe(self):
        val = self.val
        lines = [
            f"Experiment : {self.name}   ({self.path})",
            f"Setup      : {self.setup}   qois={self.qois}",
            f"Train      : {self.train.size} {self.train.method} seed={self.train.seed}"
            f"  -> {self.training_path.relative_to(self.workflow_dir)}",
        ]
        if val is not None:
            lines.append(
                f"Validation : {val.size} {val.method} seed={val.seed}"
                f"  -> {self.validation_path.relative_to(self.workflow_dir)}"
            )
        else:
            lines.append("Validation : (none)")
        lines += [
            f"Surrogate  : {self.run_name}",
            f"Engine     -> {self.engine_path.relative_to(self.workflow_dir)}",
            f"Depths     : {self.z_interest}",
        ]
        return "\n".join(lines)
