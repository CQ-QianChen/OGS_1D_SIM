"""
experiment.py - Single source of truth for one OGS-surrogate experiment.

The problem this solves
-----------------------
The workflow stages (sampling -> model -> surrogate -> report) each used to carry
their OWN copy of the same settings: case, sample size, seed, sampling method,
the z depths, the PCE options, ... The only thing linking a stage's output to the
next stage's input was a filename string rebuilt by hand in every script, e.g.

    ensemble_results_with_sample_sobol_size500_seed21.h5

If any copy drifted (you bumped the size in one place but not another) the next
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
    from surrogate.src.experiment import Experiment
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

# Repo root - the folder holding the boxes (sampling/, model/, surrogate/, ...)
# and output/. This module lives in surrogate/src/, so the root is two levels up.
# All derived paths hang off it, so an experiment file is portable.
WORKFLOW_DIR = Path(__file__).resolve().parents[2]

_MANIFEST_SUFFIX = ".manifest.json"

# Short, supervisor-friendly engine layout (replaces the old descriptive folder
# name). Every trained engine lives in its own `engine_v{N}/` directory holding a
# plain `engine.pkl`; what's *inside* it is recorded in the manifest receipt and
# the per-setup registry/index below — nothing is parsed out of the filename.
ENGINE_FILENAME   = "engine.pkl"
REGISTRY_FILENAME = "engines.json"   # machine source of truth: config -> version
INDEX_FILENAME    = "engines.txt"    # human-readable table rendered from the registry

# GP-SPECIFIC: surrogate.type values that mean "Gaussian process" rather than PCE.
# Used to pick the model class, the run-name tag, and the fingerprint keys.
_GP_TYPES = {"GPE", "GPESkl", "GP", "GPEGPy", "GPy"}

# HYBRID: PCE de-trends, a GP is fitted to the PCE's residuals. Takes knobs from
# BOTH families, so it gets its own branch everywhere _GP_TYPES is consulted.
_PCEGP_TYPES = {"PCE_GPE", "PCEGPR", "PCE_GPR", "PCEGP"}


def _depth_sort_key(v):
    """Stable sort key for depths: numerics first (by value), symbolic names last
    (by string). Lets z_interest contain mixed numeric/symbolic values (setups 3/4)
    without TypeError, while leaving an all-numeric list (setups 1/2) ordered exactly
    as plain sorted() would — so the surrogate fingerprint stays unchanged."""
    try:
        return (0, float(v), "")
    except (ValueError, TypeError):
        return (1, 0.0, str(v))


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


def _tp_label(results_root, entry, specs, train):
    """The 'TP' cell: "{fitted}/{available}" — points actually fitted over the
    number in the training file, e.g. "80/100" for a run capped with --n_init.

    n_init only appears in the registry specs for engines trained after that
    flag existed; for older ones read the engine's own manifest, and if that is
    unavailable too, assume every point was used.
    """
    size = train.get("size")
    n_init = specs.get("n_init")
    if n_init is None:
        manifest = Path(results_root) / entry.get("dir", "") / "engine.pkl.manifest.json"
        if manifest.is_file():
            try:
                n_init = json.loads(manifest.read_text()).get("n_init")
            except (OSError, json.JSONDecodeError):
                n_init = None
    if n_init is None:
        n_init = size
    if size is None and n_init is None:
        return "?"
    return f"{n_init}/{size}"


def render_engine_index(results_root, registry, setup_label):
    """Render the human-readable engines.txt table for one setup from its registry.

    Shared by Experiment.write_engine_index() (stage 2) and the one-off migration
    script, so the per-setup summary always has one format. Returns the written path.
    """
    results_root = Path(results_root)
    entries = sorted(registry.get("engines", {}).values(),
                     key=lambda e: e.get("version", 0))
    header = (f"{'Ver':<5}{'Dir':<12}{'QoI':<10}{'Nodes':>6}{'TP':>10}  "
              f"{'Type':<6}{'Reg':<18}{'q':>5}{'Deg':>8}  "
              f"{'Transform':<14}{'Sample':<18}{'Created':<20}")
    lines = [
        f"Engine index — {setup_label} (surrogate_results/)",
        f"generated {datetime.now().isoformat(timespec='seconds')}",
        "",
        header,
        "-" * len(header),
    ]
    for e in entries:
        s = e.get("specs", {})
        deg = s.get("degree")
        deg_str = "-".join(str(d) for d in deg) if isinstance(deg, list) else str(deg)
        transform = s.get("transform")
        transform_str = str(transform) if transform not in (None, "", "none") else "-"
        tr = s.get("train", {})
        method, seed = tr.get("method"), tr.get("seed")
        sample = f"{method} seed{seed}" if method else "unknown"
        # TP is "fitted/available": n_init points actually used out of the
        # training file's size. Without both numbers a capped run (80 of 100)
        # is indistinguishable from an uncapped one. n_init is absent from
        # specs for engines trained before that flag existed, so fall back to
        # the engine's own manifest, then to "all points used".
        tp = _tp_label(results_root, e, s, tr)
        lines.append(
            f"v{e.get('version', '?'):<4}{e.get('dir', '?'):<12}"
            f"{str(s.get('output_qoi', '?')):<10}{str(s.get('n_nodes', '?')):>6}"
            f"{tp:>10}  "
            f"{str(s.get('type', '?')):<6}{str(s.get('reg_method', '') or '-'):<18}"
            f"{str(s.get('q_norm', '?')):>5}{deg_str:>8}  "
            f"{transform_str:<14}"
            f"{sample:<18}{str(e.get('created', '?')):<20}"
        )
    results_root.mkdir(parents=True, exist_ok=True)
    out = results_root / INDEX_FILENAME
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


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
    """WARNING: NO LONGER USED. Legacy helper for reconstructing filenames from {size, method, seed}.
    Direct dataset filenames (training_data / validation_data) are now preferred in the config.

    One sampling design (size + method + seed) and its canonical filenames.
    The names must match what the sampling and model boxes actually write:
        sampling box -> sample_{method}_size{N}_seed{S}.h5
        model box    -> ensemble_results_with_{sample stem}.h5
    Both are defined here, so a rename only has to happen in one place.
    """
    size: int
    method: str
    seed: int

    @property
    def sample_filename(self):
        """What the sampling box writes into output/{Case}/sampled_data/."""
        return f"sample_{self.method}_size{self.size}_seed{self.seed}.h5"

    @property
    def filename(self):
        """What the model box writes into output/{Case}/model_results/.

        This is the file the surrogate actually trains on: it holds BOTH the
        design (sampled_data) and the response (simulation_results).
        """
        return f"ensemble_results_with_{Path(self.sample_filename).stem}.h5"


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
        workflow dir, or a bare name resolved under surrogate/input/ - the
        same folder the matching .sh script lives in, same convention as
        the sampling box's sampling_config_{case}.yaml sitting next to its
        .sh in sampling/input/.
        """
        p = Path(path)
        if not p.is_absolute():
            for cand in (WORKFLOW_DIR / p,
                         WORKFLOW_DIR / "surrogate" / "input" / p):
                if cand.exists():
                    p = cand
                    break
        p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(
                f"Experiment file not found: {path}\n"
                f"Looked in: {WORKFLOW_DIR / 'surrogate' / 'input'}"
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
    def case(self):
        """The case name, e.g. 'Case1_Claystone_Lower-Saxony'.

        Replaces the old numeric `setup`. Every path below is derived from it,
        and it must match a folder under output/.
        """
        return str(self._req("case"))

    @property
    def qois(self):
        """Quantities the model box simulated."""
        return list(self.raw.get("qois", ["I-129", "I-129Flux"]))

    @property
    def node_tag(self):
        """Optional surrogate-output suffix, e.g. '12_nodes' -> {Case}_12_nodes."""
        return self.raw.get("node_tag")

    # ---- input files ------------------------------------------------------ #
    @property
    def parameters_path(self):
        """The sampling config: which parameters are uncertain for this case."""
        return (self.workflow_dir / "sampling" / "input"
                / f"sampling_config_{self.case}.yaml")

    @property
    def config_path(self):
        """The model config. Not needed to train, kept for provenance."""
        return self.workflow_dir / "model" / "input" / f"config_{self.case}.yaml"

    @property
    def has_sampled_geometry(self):
        """True when this case's own sampling config lists 'geometry' as
        uncertain (e.g. Case2_Claystone_uq_geometry) - i.e. layer boundary
        depths themselves vary per sample, not just rock properties.

        Changes how z_interest must be read: a single nominal depth does not
        mean the same physical location across samples when the boundary
        itself moves, so z_interest stays as NAMES (not resolved to one
        float) and data_io.read_response_moving_boundary() is used instead
        of the shared-nearest-node read_response().
        """
        if not self.parameters_path.exists():
            return False
        with open(self.parameters_path, "r", encoding="utf-8") as f:
            uncertain_parameters = yaml.safe_load(f) or {}
        block = uncertain_parameters.get("uncertain_parameters", uncertain_parameters)
        return bool(block.get("geometry"))

    @property
    def case_dir(self):
        """output/{Case}/ - holds rock_data/, geometry/, nuclide_*_data/, ..."""
        return self.workflow_dir / "output" / self.case

    # ---- sampling --------------------------------------------------------- #
    def _sample_set(self, which):
        """WARNING: NO LONGER USED. Legacy helper for parsing sampling block."""
        node = (self.raw.get("sampling") or {}).get(which)
        if node is None:
            return None
        return SampleSet(size=int(node["size"]),
                         method=str(node["method"]),
                         seed=int(node["seed"]))

    @property
    def train(self):
        """WARNING: NO LONGER USED. Kept for legacy compatibility."""
        ts = self._sample_set("train")
        if ts is None:
            raise KeyError(f"Experiment '{self.name}' requires sampling.train")
        return ts

    @property
    def val(self):
        """WARNING: NO LONGER USED. Kept for legacy compatibility."""
        return self._sample_set("val")

    def apply_sampling_overrides(self, train=None, val=None):
        """WARNING: NO LONGER USED. Legacy helper for CLI sampling flags.
        Prefer apply_data_overrides() instead.
        """
        sampling = self.raw.setdefault("sampling", {})
        for key, overrides in (("train", train), ("val", val)):
            given = {k: v for k, v in (overrides or {}).items() if v is not None}
            if not given:
                continue
            node = sampling.get(key) or {}
            node.update(given)
            sampling[key] = node

    def apply_data_overrides(self, training_data=None, validation_data=None):
        """Override training_data and/or validation_data filenames in memory."""
        if training_data is not None:
            self.raw["training_data"] = str(training_data)
        if validation_data is not None:
            self.raw["validation_data"] = str(validation_data)

    def apply_surrogate_overrides(self, **overrides):
        """Merge CLI-supplied surrogate settings on top of whatever the yaml
        already has, only overriding the keys actually given (a None value
        means "not passed on the CLI", not "clear this field").

        Same contract as apply_sampling_overrides, one level up: this edits
        the in-memory config only - the yaml file on disk is never written.
        Because these keys feed surrogate_specs(), overriding one changes the
        fingerprint, so a flag-driven run lands in its own engine_v{N}/ rather
        than overwriting the engine the yaml alone would have produced.

        Args:
            **overrides : subset of {n_init, q_norm, degree, t_interest, ...}
        """
        given = {k: v for k, v in overrides.items() if v is not None}
        if not given:
            return
        node = self.raw.setdefault("surrogate", {})
        node.update(given)

    @property
    def cleanup(self):
        return bool((self.raw.get("sampling") or {}).get("cleanup", True))

    # ---- directories (model data is shared across node variants) ---------- #
    @property
    def model_setup_dir(self):
        # Model data always lives under output/{Case}; node variants reuse it.
        return self.case_dir

    @property
    def surrogate_setup_dir(self):
        suffix = f"_{self.node_tag}" if self.node_tag else ""
        return self.workflow_dir / "output" / f"{self.case}{suffix}"

    @property
    def sampled_data_dir(self):
        return self.case_dir / "sampled_data"

    @property
    def model_results_dir(self):
        return self.case_dir / "model_results"

    @property
    def training_path(self):
        """Path to the .h5 training dataset in model_results/."""
        val = self.raw.get("training_data") or self.raw.get("training_path")
        if val is not None:
            p = Path(val)
            return p if p.is_absolute() else self.model_results_dir / p.name
        # Legacy fallback to sampling.train
        return self.model_results_dir / self.train.filename

    @property
    def validation_path(self):
        """Path to the .h5 validation dataset in model_results/, or None if skipped."""
        val = self.raw.get("validation_data") or self.raw.get("validation_path")
        if val is not None:
            p = Path(val)
            return p if p.is_absolute() else self.model_results_dir / p.name
        # Legacy fallback to sampling.val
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
    def qoi_unit(self):
        """Derive the physical unit from output_qoi: flux → mol/(m²·year), else mol/L."""
        return "mol/(m²·year)" if "flux" in self.output_qoi.lower() else "mol/L"

    @property
    def z_interest(self):
        """Depths the surrogate is trained at.

        Entries may be plain depths (-522.51) or layer-boundary NAMES from the
        case's geometry/rock_interface.yaml, e.g. 'Host_rock_bottom'. Names are
        preferred: they mean the same thing in every case even though the actual
        depth differs (the host rock sits at -400 m in Case1 and -1000 m in
        Case3_Crystalline), and they express the quantity that is actually of
        interest - how much is leaving a given boundary.

        When this case samples geometry itself (has_sampled_geometry - the
        boundary depth is a different, uncertain quantity per sample), names
        are returned AS STRINGS, not resolved to one nominal float: a single
        fixed depth does not mean the same physical location across samples
        once the boundary moves, so data_io.read_response_moving_boundary()
        must resolve each name per-sample instead. For a fixed-geometry case,
        names ARE resolved to nominal floats here, same as before.

        Do NOT train at the source depth: concentration there is imposed by the
        boundary condition, so it does not vary across samples and nothing can be
        fitted to it (train_surrogate refuses, with an explanation).
        """
        z = self.surrogate.get("z_interest")
        if z is None:
            raise KeyError(f"Experiment '{self.name}' requires surrogate.z_interest")

        if self.has_sampled_geometry:
            out = []
            for v in z:
                try:
                    float(v)
                except (ValueError, TypeError):
                    out.append(v)
                    continue
                raise ValueError(
                    f"z_interest '{v}' is a plain depth, but case '{self.case}' "
                    f"samples its own geometry (has_sampled_geometry=True) - a "
                    f"fixed depth is not one physical location across samples "
                    f"here. Use boundary NAMES (e.g. 'Host_rock_top') instead."
                )
            return out

        interfaces = None
        out = []
        for v in z:
            try:
                out.append(float(v))
                continue
            except (ValueError, TypeError):
                pass
            # a name: look it up in this case's geometry. resolve_depth also
            # understands '<Layer>_top', which the file usually does not store
            # (a layer starts where the one above it ends).
            if interfaces is None:
                from .geometry import read_interfaces
                interfaces = read_interfaces(self.case_dir)
            from .geometry import resolve_depth
            try:
                out.append(float(resolve_depth(v, self.case_dir, interfaces)))
            except KeyError as exc:
                raise KeyError(
                    f"z_interest '{v}' is not a boundary of case '{self.case}'. {exc}"
                ) from None
        return out

    @property
    def transform(self):
        """Optional output transform used during surrogate training."""
        t = self.surrogate.get("transform")
        if t in (None, "", "none"):
            return None
        return str(t)

    @property
    def t_interest(self):
        t = self.surrogate.get("t_interest")
        return None if t is None else [float(v) for v in t]

    @property
    def n_init(self):
        """"NTP" - training points actually used, capped from the training file.
        null/omitted in the yaml -> defaults to None (use all available points in the training file).
        """
        n = self.surrogate.get("n_init")
        if n is not None:
            return int(n)
        try:
            return self.train.size
        except Exception:
            return None

    @property
    def _q_tag(self):
        """Short suffix encoding q_norm and degree, e.g. '_q05d5'. Included in run_name
        so changing either value in the yaml automatically produces a different folder
        name — no silent overwrites."""
        s = self.surrogate
        # GP-SPECIFIC: q_norm/degree are PCE-only concepts. A GP run is tagged with
        # its kernel + isotropy instead, so two GP runs that differ only by kernel
        # still get distinct, readable labels.
        if self.surrogate_type in _GP_TYPES:
            kern = s.get("kernel", "Matern")
            iso  = "iso" if s.get("isotropy", False) else "aniso"
            # n_restarts/auto_select must appear here too: run_name is a SECONDARY
            # resolution key in _find_registry_entry(), so two GP configs that share
            # a run_name would resolve to each other's engine even though their
            # fingerprints differ.
            tag = f"_{kern}{iso}r{int(s.get('n_restarts', 10))}"
            if s.get("auto_select", False):
                tag += "auto"
            if s.get("noisy", False):
                tag += "noisy"
            return tag
        # HYBRID: carries both families' knobs, so the tag must show both.
        if self.surrogate_type in _PCEGP_TYPES:
            deg = s.get("degree", [2])
            deg_str = "-".join(str(d) for d in deg) if isinstance(deg, list) else str(int(deg))
            q_str = str(float(s.get("q_norm", 0.5))).replace(".", "")
            tag = f"_q{q_str}d{deg_str}_{s.get('kernel', 'Matern')}"
            if s.get("auto_select", False):
                tag += "auto"
            return tag
        q   = s.get("q_norm", 0.5)
        deg = s.get("degree", [5])
        if isinstance(deg, list):
            deg_str = "-".join(str(d) for d in deg)   # [4,5,6] -> "4-5-6"
        else:
            deg_str = str(int(deg))
        q_str = str(float(q)).replace(".", "")   # 0.5->"05", 0.75->"075", 1.0->"10"
        return f"_q{q_str}d{deg_str}"

    @property
    def _transform_tag(self):
        """Short suffix for the training-time transform, if any."""
        return f"_x{self.transform}" if self.transform else ""

    @property
    def surrogate_type(self):
        return self.surrogate.get("type", "aPCE")

    @property
    def reg_method(self):
        # GP-SPECIFIC: reg_method names the PCE coefficient solver; a GP has none.
        # Return "" for GP types so a leftover `reg_method:` in the yaml cannot leak
        # "FastARDExtended" into a GP run name or manifest.
        if self.surrogate_type in _GP_TYPES:
            return ""
        return self.surrogate.get("reg_method", "")

    @property
    def q_norm(self):
        return self.surrogate.get("q_norm", 0.5)

    @property
    def degree(self):
        return self.surrogate.get("degree", [5])

    @property
    def n_nodes(self):
        return len(self.z_interest)

    @property
    def run_name(self):
        """Descriptive label for this surrogate config: {type}_{reg}_{qoi}_{N}N_{n}TP_q{q}d{deg}{x}.
        This is NO LONGER the folder name (engines now live in short engine_v{N}/ dirs);
        it is kept as a human-readable label stored in the manifest and the per-setup
        index, and as a secondary key for resolving legacy engines (see resolve_engine_dir)."""
        tp_tag = f"{self.n_init}TP" if self.n_init is not None else "allTP"
        base = (f"{self.surrogate_type}{'_' + self.reg_method if self.reg_method else ''}"
                f"_{self.output_qoi}_{self.n_nodes}N_{tp_tag}")
        return base + self._q_tag + self._transform_tag

    def surrogate_specs(self):
        """The surrogate-defining settings, as a plain dict. Used both for the
        fingerprint and as the human-readable `specs` block in the registry/index.

        NOTE: the key order / contents here define surrogate_fingerprint(); changing
        them changes every fingerprint. Keep in sync with the surviving engines.json."""
        # GP-SPECIFIC: a GP has no q_norm/degree/reg_method.
        if self.surrogate_type in _GP_TYPES:
            sg = self.surrogate
            return {
                "case": self.case,
                "node_tag": self.node_tag,
                "output_qoi": self.output_qoi,
                "type": self.surrogate_type,
                "kernel": sg.get("kernel", "Matern"),
                "isotropy": sg.get("isotropy", False),
                "auto_select": sg.get("auto_select", False),
                "n_restarts": sg.get("n_restarts", 10),
                "noisy": sg.get("noisy", False),
                "nugget": sg.get("nugget", 1e-9),
                "n_nodes": self.n_nodes,
                "z_interest": sorted(self.z_interest, key=_depth_sort_key),
                "t_interest": self.t_interest,
                "transform": self.transform,
                "n_init": self.n_init,
                "training_data": self.training_path.name,
            }
        # HYBRID: fingerprint on both families' knobs.
        if self.surrogate_type in _PCEGP_TYPES:
            sg = self.surrogate
            return {
                "case": self.case,
                "node_tag": self.node_tag,
                "output_qoi": self.output_qoi,
                "type": self.surrogate_type,
                "reg_method": self.reg_method,
                "q_norm": self.q_norm,
                "degree": self.degree,
                "kernel": sg.get("kernel", "Matern"),
                "auto_select": sg.get("auto_select", False),
                "n_nodes": self.n_nodes,
                "z_interest": sorted(self.z_interest, key=_depth_sort_key),
                "t_interest": self.t_interest,
                "transform": self.transform,
                "n_init": self.n_init,
                "training_data": self.training_path.name,
            }
        return {
            "case": self.case,
            "node_tag": self.node_tag,
            "output_qoi": self.output_qoi,
            "type": self.surrogate_type,
            "reg_method": self.reg_method,
            "q_norm": self.q_norm,
            "degree": self.degree,
            "n_nodes": self.n_nodes,
            "z_interest": sorted(self.z_interest, key=_depth_sort_key),
            "t_interest": self.t_interest,
            "transform": self.transform,
            "n_init": self.n_init,
            "training_data": self.training_path.name,
        }

    def surrogate_fingerprint(self):
        """Short, stable hash of the settings that determine the trained engine.

        Plot options and the validation set are deliberately excluded — they do
        not change the surrogate model, so tweaking them must not spawn a new
        engine version. Same surrogate config -> same fingerprint -> same engine_v{N}.
        """
        canonical = json.dumps(self.surrogate_specs(), sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    # ---- per-setup engine registry (config -> engine_v{N}) ---------------- #
    @property
    def surrogate_results_root(self):
        """The folder that holds all engine_v{N}/ dirs + the registry/index for
        this setup (and node variant)."""
        return self.surrogate_setup_dir / "surrogate_results"

    @property
    def _registry_path(self):
        return self.surrogate_results_root / REGISTRY_FILENAME

    def _load_registry(self):
        """Load the per-setup registry, or an empty one if it doesn't exist yet."""
        p = self._registry_path
        if p.exists():
            try:
                data = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                data = {}
        else:
            data = {}
        data.setdefault("engines", {})
        # next_version is intentionally NOT stored: it is derived from the
        # registry and the directory listing on every load (see _next_version).
        # A stored counter only ever climbs, so deleting engine_v3 and training
        # again produced v1, v2, v4 - a gap with no meaning. Deriving it means
        # a deleted number is handed out again.
        data.pop("next_version", None)
        return data

    def _next_version(self, registry):
        """Lowest version number not currently taken, checking BOTH the registry
        and the directories on disk.

        Disk matters as well as the registry: a crashed run can leave an
        engine_v{N}/ dir that was never registered, and reusing that number
        would overwrite it. Taking the lowest free number fills gaps left by
        deleted engines instead of counting past them.
        """
        used = {e.get("version") for e in registry.get("engines", {}).values()}
        root = self.surrogate_results_root
        if root.is_dir():
            for d in root.glob("engine_v*"):
                if d.is_dir():
                    suffix = d.name[len("engine_v"):]
                    if suffix.isdigit():
                        used.add(int(suffix))
        n = 1
        while n in used:
            n += 1
        return n

    def _save_registry(self, data):
        self.surrogate_results_root.mkdir(parents=True, exist_ok=True)
        self._registry_path.write_text(json.dumps(data, indent=2, default=str) + "\n")

    def _find_registry_entry(self, registry):
        """Return the registry entry for this experiment's config, or None.
        Match on the fingerprint first; fall back to the descriptive run_name so
        legacy engines (migrated, real fingerprint unknown) still resolve."""
        engines = registry.get("engines", {})
        fp = self.surrogate_fingerprint()
        if fp in engines:
            return engines[fp]
        if self.transform is None:
            for entry in engines.values():
                specs = entry.get("specs", {})
                if entry.get("run_name") == self.run_name and specs.get("transform") in (None, "", "none"):
                    return entry
        for entry in engines.values():
            if entry.get("run_name") == self.run_name:
                return entry
        return None

    def resolve_engine_dir(self, create=False):
        """Resolve this experiment's `engine_v{N}/` directory via the registry.

        Version numbers are a GLOBAL per-setup counter (engine_v1 = first config
        trained in this setup, engine_v2 = second, ...), NOT per-experiment. So the
        right engine is found by matching THIS config's fingerprint in engines.json,
        never by "latest version".

        - existing config (fingerprint or run_name hit) -> its engine_v{N} dir.
        - miss + create=True  -> reserve the next version number and return the new
          dir WITHOUT writing to the registry yet; call register_engine_dir() after
          training succeeds to persist the entry.
        - miss + create=False -> return the *prospective* dir without persisting,
          so describe() can show it; existence is checked by require_engine().
        """
        registry = self._load_registry()
        entry = self._find_registry_entry(registry)
        if entry is not None:
            self._reserved_version = entry["version"]
            return self.surrogate_results_root / entry["dir"]

        # Remember the number handed out: training creates this directory, so
        # re-deriving it afterwards would see it as taken and pick the next one,
        # registering a different number than the one on disk.
        self._reserved_version = self._next_version(registry)
        return self.surrogate_results_root / f"engine_v{self._reserved_version}"

    def register_engine_dir(self):
        """Persist this config's engine_v{N}/ entry in the registry.

        Call this AFTER engine.pkl has been successfully saved, so that a crashed
        training run never leaves a ghost entry in engines.json / engines.txt.
        Idempotent: if the fingerprint is already registered, does nothing.
        """
        registry = self._load_registry()
        if self._find_registry_entry(registry) is not None:
            return  # already registered (e.g. re-run after partial failure)

        # Prefer the number resolve_engine_dir() already handed out and trained
        # into; only derive a fresh one if register is somehow called first.
        version = getattr(self, "_reserved_version", None)
        if version is None:
            version = self._next_version(registry)
        dirname = f"engine_v{version}"
        registry["engines"][self.surrogate_fingerprint()] = {
            "version": version,
            "dir": dirname,
            "run_name": self.run_name,
            "experiment": self.name,
            "created": datetime.now().isoformat(timespec="seconds"),
            "specs": self.surrogate_specs(),
        }
        self._save_registry(registry)
        self.write_engine_index(registry)

    def write_engine_index(self, registry=None):
        """(Re)render the human-readable engines.txt table from the registry."""
        registry = registry or self._load_registry()
        return render_engine_index(self.surrogate_results_root, registry,
                                   self.surrogate_setup_dir.name)

    @property
    def surrogate_results_dir(self):
        """The engine_v{N}/ dir for this config (read-only resolve; never persists)."""
        return self.resolve_engine_dir(create=False)

    @property
    def engine_path(self):
        return self.surrogate_results_dir / ENGINE_FILENAME

    # ---- BVR option builders (lazy import - keeps stage 1 light) ---------- #
    def build_meta_model_opts(self):
        """Return a lambda that builds the (untrained) surrogate once `inputs` exists.

        Dispatches on surrogate.type:
          aPCE / PCE   -> PCE     (polynomial chaos: q_norm + degree + reg_method)
          GPE / GPESkl -> GPESkl  (Gaussian process, scikit-learn backend)

        Everything downstream (Engine, training, the decision_support_uq box) is
        identical for both: they subclass MetaModel and expose the same
        fit()/eval_metamodel() interface, and both return (mean, std).
        """
        s = self.surrogate
        stype = self.surrogate_type

        # ---- GP branch (GP-SPECIFIC) ------------------------------------- #
        if stype in _GP_TYPES:
            if stype in ("GPEGPy", "GPy"):
                raise ValueError(
                    "surrogate.type: GPEGPy needs the 'GPy' package, which is not "
                    "installed in this environment. Use type: GPE (the scikit-learn "
                    "backend) instead, or install GPy."
                )
            from .bayesvalidrox import GPESkl
            return lambda inputs: GPESkl(
                input_obj=inputs,
                meta_model_type="GPE",
                kernel_type=s.get("kernel", "Matern"),
                isotropy=s.get("isotropy", False),
                auto_select=s.get("auto_select", False),
                n_restarts=s.get("n_restarts", 10),
                noisy=s.get("noisy", False),
                nugget=s.get("nugget", 1e-9),
            )

        # ---- PCE+GP hybrid branch ---------------------------------------- #
        # The PCE captures the global trend; the GP is fitted to what the PCE
        # got wrong. Uses knobs from both families. NOTE: PCEGPR takes a scalar
        # pce_deg (no adaptive degree search), so a list degree takes its max.
        if stype in _PCEGP_TYPES:
            from .bayesvalidrox import PCEGPR
            deg = s.get("degree", [2])
            deg = max(deg) if isinstance(deg, (list, tuple)) else int(deg)
            return lambda inputs: PCEGPR(
                input_obj=inputs,
                meta_model_type="PCE_GPR",
                pce_reg_method=s.get("reg_method", "FastARDExtended"),
                pce_deg=deg,
                pce_q_norm=s.get("q_norm", 0.5),
                kernel_type=s.get("kernel", "Matern"),
                auto_select=s.get("auto_select", False),
            )

        # ---- PCE branch (unchanged) -------------------------------------- #
        from .bayesvalidrox import PCE
        return lambda inputs: PCE(
            input_obj=inputs,
            meta_model_type=s.get("type", "aPCE"),
            pce_reg_method=s.get("reg_method", "FastARDExtended"),
            pce_q_norm=s.get("q_norm", 0.5),
            pce_deg=s.get("degree", [5]),
        )

    def build_exp_design_opts(self, training_path):
        """ 
        Create an experimental design object that holds the sampling method and size. 
        If training_path is provided, the sampling method is "user", otherwise it is "sobol".
        Currently not used in the workflow. Kept for future flexibility.
        """
        from .bayesvalidrox import ExpDesigns
        return lambda inputs: ExpDesigns(
            input_object=inputs,
            sampling_method="user" if training_path is not None else "sobol",
            n_init_samples=self.n_init,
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
            "case": self.case,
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
        if man and man.get("case") not in (None, self.case):
            raise ValueError(
                f"Training data {self.training_path.name} was produced for case "
                f"'{man.get('case')}', but this experiment is '{self.case}'. "
                f"Re-run the sampling and model boxes, or fix the config."
            )

    def require_engine(self):
        if not self.engine_path.exists():
            raise FileNotFoundError(
                f"Trained engine not found:\n  {self.engine_path}\n\n"
                f"No engine_v* in {self.surrogate_results_root.relative_to(self.workflow_dir)} "
                f"matches this config ({self.run_name}).\n"
                f"Run stage 2 first with this experiment "
                f"(EXPERIMENT = '{self.path.name}' in surrogate_run_template.py)."
            )

    @staticmethod
    def validate_subset(requested, available, label="depth", tol=1.0):
        """Raise a clear error if any requested value is not in `available`.

        Values may be numeric depths or symbolic layer-boundary names; numbers
        match by tolerance, names by string equality.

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

    # ---- human-readable plan --------------------------------------------- #
    def describe(self):
        try:
            train_rel = self.training_path.relative_to(self.workflow_dir)
        except Exception:
            train_rel = self.training_path
        n_init_str = f" (n_init={self.n_init})" if self.n_init is not None else ""
        lines = [
            f"Experiment : {self.name}   ({self.path})",
            f"Case       : {self.case}   qois={self.qois}",
            f"Train      : {self.training_path.name}{n_init_str}  -> {train_rel}",
        ]
        if self.validation_path is not None:
            try:
                val_rel = self.validation_path.relative_to(self.workflow_dir)
            except Exception:
                val_rel = self.validation_path
            lines.append(f"Validation : {self.validation_path.name}  -> {val_rel}")
        else:
            lines.append("Validation : (none)")
        try:
            engine_rel = self.engine_path.relative_to(self.workflow_dir)
        except Exception:
            engine_rel = self.engine_path
        status = "exists" if self.engine_path.exists() else "not trained yet"
        lines += [
            f"Surrogate  : {self.run_name}",
            f"Engine     -> {engine_rel}  ({status})",
            f"Depths     : {self.z_interest}",
        ]
        return "\n".join(lines)
