"""
Single source of truth for one OGS-surrogate experiment.

You edit one yaml (surrogate_config_{Case}.yaml); the sampling and model
configs are found from the case name. Paths and options are derived here
instead of retyped in each script. Training writes a manifest beside
engine.pkl; the post-processing box reads that, not this config.

    exp = Experiment.load("input/surrogate_config_Case1.yaml")
    exp.training_path
    exp.engine_path

Imports nothing heavy: BayesValidRox is loaded lazily, only where it is used.
"""
from __future__ import annotations

import json
import re
import hashlib
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import warnings
import yaml

# Root of the workflow repository (one level up from src_surrogates/)
WORKFLOW_DIR = Path(__file__).resolve().parents[1]

# The manifest format and the registry filenames are shared with the
# decision-support box, so they are defined once in manifest.py.
from .manifest import (  # noqa: F401  (re-exported for callers of this module)
    ENGINE_FILENAME,
    INDEX_FILENAME,
    REGISTRY_FILENAME,
    manifest_path_for,
    read_manifest,
)

def _resolve_surrogate_type(raw_type: str) -> str:
    """Normalize a type string to 'pce', 'gpe', 'gpe_torch' or 'pce_gpe'."""
    if raw_type is None:
        return "pce"
    s = str(raw_type).strip().lower()
    if "torch" in s:
        return "gpe_torch"
    if ("pc" in s and "gp" in s) or s in ("pce_gpe", "pce_gpr", "pcegp", "pcegpr"):
        return "pce_gpe"
    if "gp" in s or "gpe" in s or "gpr" in s:
        return "gpe"
    if "pc" in s or "pce" in s or "apce" in s:
        return "pce"
    raise ValueError(
        f"Unknown surrogate type: '{raw_type}'. Supported types are: "
        f"'pce', 'gpe', 'gpe_torch', 'pce_gpe'."
    )


def _import_bvr():
    """Import bayesvalidrox from the local submodule or the installed package."""
    try:
        from . import bayesvalidrox as bvr
        return bvr
    except (ImportError, ModuleNotFoundError):
        import bayesvalidrox as bvr
        return bvr


def _check_gpe_torch_available() -> bool:
    """Check if GPEGPy / GPETorch class is available in bayesvalidrox."""
    try:
        bvr = _import_bvr()
        return hasattr(bvr, "GPEGPy") or hasattr(bvr, "GPETorch")
    except Exception:
        return False


def _depth_sort_key(v):
    """Sort key for depths that mix floats and layer names."""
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


# Data filenames look like
#   ensemble_results_with_sample_{method}_size{N}_seed{S}.h5
# which is where the sampling design is recovered from now that specs stores the
# filename instead of the old {size, method, seed} block.
_SAMPLE_RE = re.compile(r"sample_(.+?)_size(\d+)_seed(\d+)")


def _sample_info(specs, train):
    """(method, seed, size) for an engine, from either specs layout.

    New engines record `training_data` (a filename); older ones a `train` dict.
    Returns None for anything that cannot be recovered.
    """
    method, seed, size = train.get("method"), train.get("seed"), train.get("size")
    if method is None:
        m = _SAMPLE_RE.search(str(specs.get("training_data", "")))
        if m:
            method, size, seed = m.group(1), int(m.group(2)), int(m.group(3))
    return method, seed, size


def _opt(specs, block, key, legacy_key=None):
    """Read a surrogate option from specs, block first then flat.

    Options moved into pce_opts/gp_opts sub-dicts; engines registered before that
    keep them at the top level, where the GP kernel was called `kernel`.
    """
    blk = specs.get(block)
    if isinstance(blk, dict) and blk.get(key) is not None:
        return blk[key]
    for k in (key, legacy_key):
        if k and specs.get(k) is not None:
            return specs[k]
    return None


def _cell(value, fmt=str):
    """Table cell: '-' when a field does not apply to this surrogate family."""
    return "-" if value is None else fmt(value)


def _tp_label(results_root, entry, specs, train):
    """The 'TP' cell: training points actually fitted on, i.e. n_init.

    n_init caps the file from the start, so it is the real training-set size;
    null means every point was used. Engines predating the flag have it only in
    their manifest, not in the registry specs.
    """
    n_init = specs.get("n_init")
    if n_init is None:
        manifest = Path(results_root) / entry.get("dir", "") / "engine.pkl.manifest.json"
        if manifest.is_file():
            try:
                n_init = json.loads(manifest.read_text()).get("n_init")
            except (OSError, json.JSONDecodeError):
                n_init = None
    if n_init is None:
        _, _, n_init = _sample_info(specs, train)
    return _cell(n_init)


def render_engine_index(results_root, registry, setup_label):
    """Render the human-readable engines.txt table for one setup from its registry.

    Shared by Experiment.write_engine_index() (stage 2) and the one-off migration
    script, so the per-setup summary always has one format. Returns the written path.
    """
    results_root = Path(results_root)
    entries = sorted(registry.get("engines", {}).values(),
                     key=lambda e: e.get("version", 0))
    header = (f"{'Ver':<5}{'Dir':<12}{'QoI':<10}{'TP':>10}  "
              f"{'Type':<9}{'Reg':<18}{'q':>5}{'Deg':>8}  "
              f"{'Kernel':<9}{'Iso':<7}{'Rest':>5}  "
              f"{'Sample':<18}")
    lines = [
        f"Engine index — {setup_label} (surrogate_results/)",
        f"generated {datetime.now().isoformat(timespec='seconds')}",
        "",
        header,
        "-" * len(header),
    ]
    for e in entries:
        s = e.get("specs", {})
        tr = s.get("train", {})
        # PCE columns (blank for a pure GP), GP columns (blank for a pure PCE);
        # a pce_gpe engine carries both, so every column is filled.
        deg = _opt(s, "pce_opts", "degree")
        deg_str = ("-".join(str(d) for d in deg) if isinstance(deg, list)
                   else _cell(deg))
        reg = _opt(s, "pce_opts", "reg_method")
        q_norm = _opt(s, "pce_opts", "q_norm")
        kernel = _opt(s, "gp_opts", "kernel_type", legacy_key="kernel")
        isotropy = _opt(s, "gp_opts", "isotropy")
        iso_str = "-" if isotropy is None else ("iso" if isotropy else "aniso")
        restarts = _opt(s, "gp_opts", "n_restarts")
        method, seed, _ = _sample_info(s, tr)
        sample = f"{method} seed{seed}" if method else "-"
        # TP is "fitted/available": n_init points actually used out of the
        # training file's size. Without both numbers a capped run (80 of 100)
        # is indistinguishable from an uncapped one. n_init is absent from
        # specs for engines trained before that flag existed, so fall back to
        # the engine's own manifest, then to "all points used".
        tp = _tp_label(results_root, e, s, tr)
        lines.append(
            f"v{e.get('version', '?'):<4}{e.get('dir', '?'):<12}"
            f"{str(s.get('output_qoi', '?')):<10}"
            f"{tp:>10}  "
            f"{_cell(s.get('type')):<9}{_cell(reg):<18}"
            f"{_cell(q_norm):>5}{deg_str:>8}  "
            f"{_cell(kernel):<9}{iso_str:<7}{_cell(restarts):>5}  "
            f"{sample:<18}"
        )
    results_root.mkdir(parents=True, exist_ok=True)
    out = results_root / INDEX_FILENAME
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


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
        same folder the matching .sh script lives in.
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
        """The case name, e.g. 'Case1_Claystone_Lower-Saxony'."""
        return str(self._req("case"))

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
        """True when the sampling config lists 'geometry' as uncertain, i.e.
        the layer boundaries move per sample (Case2).

        Then z_interest stays as names and data_io uses the moving-boundary
        reader: one fixed depth is not one physical location across samples.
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
        """Override training_data and/or validation_data filenames from config yaml file."""
        if training_data is not None:
            self.raw["training_data"] = str(training_data)
        if validation_data is not None:
            self.raw["validation_data"] = str(validation_data)

    def apply_surrogate_overrides(self, **overrides):
        """Override surrogate options in memory (CLI flags beat the yaml).

        Keys are routed to pce_opts or gp_opts by name; None values are ignored.
        """
        given = {k: v for k, v in overrides.items() if v is not None}
        if not given:
            return
        node = self.raw.setdefault("surrogate", {})

        pce_keys = {"degree", "q_norm", "reg_method", "pce_type", "bootstrap_method"}
        gp_keys = {
            "kernel", "kernel_type", "isotropy", "auto_select", "n_restarts",
            "noisy", "nugget", "normalize_x_method", "transform_y_method", "gpe_reg_method"
        }

        # Prefer 'pce_opts' and 'gp_opts' key names
        pce_key = "pce" if "pce" in node and "pce_opts" not in node else "pce_opts"
        gp_key = "gp" if "gp" in node and "gp_opts" not in node else "gp_opts"

        for k, v in given.items():
            if k == "type":
                node["type"] = v
            elif k in ("n_init", "parallel", "t_interest", "z_interest", "transform", "output_qoi"):
                node[k] = v
            elif k in pce_keys:
                pce_node = node.setdefault(pce_key, {})
                if k == "pce_type":
                    pce_node["type"] = v
                else:
                    pce_node[k] = v
            elif k in gp_keys:
                gp_node = node.setdefault(gp_key, {})
                if k == "kernel":
                    gp_node["kernel_type"] = v
                else:
                    gp_node[k] = v
            elif k == "dim_red_method":
                pce_node = node.setdefault(pce_key, {})
                pce_node["dim_red_method"] = v
                gp_node = node.setdefault(gp_key, {})
                gp_node["dim_red_method"] = v
            else:
                node[k] = v

    @property
    def surrogate_setup_dir(self):
        suffix = f"_{self.node_tag}" if self.node_tag else ""
        return self.workflow_dir / "output" / f"{self.case}{suffix}"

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

    # ---- surrogate -------------------------------------------------------- #
    @property
    def surrogate(self):
        return self.raw.get("surrogate") or {}

    @property
    def output_qoi(self):
        return self.surrogate.get("output_qoi", "I-129")

    @property
    def z_interest(self):
        """Depths the surrogate is trained at.

        Entries are plain depths (-522.51) or boundary names from the case's
        geometry/rock_interface.yaml ('Host_rock_bottom'). Names are preferred:
        the host rock sits at -400 m in Case1 and -1000 m in Case3_Crystalline.

        Names resolve to floats here, except when the case samples its own
        geometry - then they stay strings for data_io to resolve per sample.

        Do not train at the source depth: it is fixed by the boundary condition
        and does not vary across samples, so nothing can be fitted to it.
        """
        z = self.surrogate.get("z_interest")
        if z is None:
            raise KeyError(f"Experiment '{self.name}' requires surrogate.z_interest")

        # A bare depth or a single boundary name is shorthand for a one-element
        # list. Without this a string would be iterated character by character.
        if isinstance(z, (int, float, str)):
            z = [z]

        # Range form: {range: [top, bottom], min_variance: x}. The nodes cannot
        # be resolved here - which ones survive depends on the training data -
        # so hand the request through and let data_io resolve it. See z_range.
        if isinstance(z, dict):
            return None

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
    def z_range(self):
        """(top, bottom) depth window when z_interest is given in range form.

        None when z_interest is an explicit list. Either bound may be null,
        meaning "no limit on that side" - [null, null] is the whole column.
        """
        z = self.surrogate.get("z_interest")
        if not isinstance(z, dict):
            return None
        r = z.get("range")
        if r is None:
            raise KeyError(
                f"Experiment '{self.name}': z_interest given as a mapping must "
                f"contain 'range: [top, bottom]'."
            )
        top, bottom = (list(r) + [None, None])[:2]
        return (None if top is None else float(top),
                None if bottom is None else float(bottom))

    @property
    def z_min_variance(self):
        """Nodes varying less than this across samples are dropped.

        Only meaningful with z_range. A node that does not vary cannot be
        fitted - BayesValidRox weights its leave-one-out error by that
        variance and divides by zero - so dropping them is what makes
        "give me the whole column" safe.
        """
        z = self.surrogate.get("z_interest")
        if not isinstance(z, dict):
            return None
        v = z.get("min_variance", 1e-30)
        return None if v is None else float(v)

    @property
    def qoi_floor(self):
        """Values below this are numerical noise and are zeroed at load time.

        null in the yaml -> no floor. Skipped for flux QoIs either way.
        """
        f = self.surrogate.get("qoi_floor", 1e-12)
        return None if f is None else float(f)

    @property
    def transform(self):
        """Optional output transform used during surrogate training."""
        t = self.surrogate.get("transform")
        if t in (None, "", "none"):
            return None
        return str(t)

    @property
    def t_interest(self):
        """Time steps to train at, or None for all of them.

        A bare scalar is accepted as shorthand for a one-element list, so
        `t_interest: 1000000` and `t_interest: [1000000]` mean the same thing.
        """
        t = self.surrogate.get("t_interest")
        if t is None:
            return None
        if isinstance(t, (int, float)):
            t = [t]
        return [float(v) for v in t]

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
    def surrogate_type(self):
        """One of 'pce', 'gpe', 'gpe_torch', 'pce_gpe'."""
        stype = _resolve_surrogate_type(self.surrogate.get("type", "pce"))
        if stype == "gpe_torch":
            if not _check_gpe_torch_available():
                warnings.warn(
                    "surrogate.type: 'gpe_torch' (GPETorch) is not available in this "
                    "bayesvalidrox version; falling back to 'gpe' (GPESkl).",
                    UserWarning,
                    stacklevel=2,
                )
                return "gpe"
        return stype

    @property
    def pce_options(self):
        """PCE hyperparameters, merged over defaults."""
        pce_dict = (
            self.surrogate.get("pce_opts")
            or self.surrogate.get("pce")
            or self.surrogate.get("pc")
            or self.surrogate.get("apce")
            or {}
        )
        if not isinstance(pce_dict, dict):
            pce_dict = {}

        defaults = {
            "type": "aPCE",
            "reg_method": "OLS",
            "q_norm": 1.0,
            "degree": [1],
            "dim_red_method": "no",
            "bootstrap_method": "fast",
            "n_bootstrap_itrs": 1,
            "input_transform": "user",
        }
        res = {**defaults, **pce_dict}
        if res.get("dim_red_method") in (False, None):
            res["dim_red_method"] = "no"
        return res

    @property
    def gp_options(self):
        """GP hyperparameters, merged over defaults."""
        gp_dict = (
            self.surrogate.get("gp_opts")
            or self.surrogate.get("gp")
            or self.surrogate.get("gpe")
            or self.surrogate.get("gpr")
            or {}
        )
        if not isinstance(gp_dict, dict):
            gp_dict = {}

        defaults = {
            "kernel_type": "RBF",
            "isotropy": False,
            "auto_select": False,
            "n_restarts": 10,
            "noisy": False,
            "nugget": 1.0e-9,
            "normalize_x_method": "norm",
            "transform_y_method": "norm",
            "gpe_reg_method": "LBFGS",
            "dim_red_method": "no",
            "input_transform": "user",
        }
        if "kernel" in gp_dict and "kernel_type" not in gp_dict:
            gp_dict["kernel_type"] = gp_dict["kernel"]

        res = {**defaults, **gp_dict}
        if res.get("dim_red_method") in (False, None):
            res["dim_red_method"] = "no"
        return res

    @property
    def pce_gpe_options(self):
        """PCEGPR options, built from pce_opts and gp_opts."""
        pce = self.pce_options
        gp = self.gp_options
        deg = pce.get("degree", [1])
        deg_scalar = max(deg) if isinstance(deg, (list, tuple)) else int(deg)

        return {
            "meta_model_type": "PCE_GPR",
            "pce_model_type": pce.get("type", "aPCE"),
            "pce_reg_method": pce.get("reg_method", "OLS"),
            "pce_deg": deg_scalar,
            "pce_q_norm": float(pce.get("q_norm", 1.0)),
            "kernel_type": gp.get("kernel_type", "RBF"),
            "auto_select": gp.get("auto_select", False),
            "noisy": True,  # PCEGPR is always noisy
            "normalize_x_method": gp.get("normalize_x_method", "norm"),
            "dim_red_method": pce.get("dim_red_method", "no"),
            "bootstrap_method": pce.get("bootstrap_method", "fast"),
            "n_bootstrap_itrs": pce.get("n_bootstrap_itrs", 1),
            "input_transform": pce.get("input_transform", "user"),
        }

    @property
    def _q_tag(self):
        """Hyperparameter suffix for the run name."""
        st = self.surrogate_type
        if st in ("gpe", "gpe_torch"):
            gp = self.gp_options
            iso = "iso" if gp["isotropy"] else "aniso"
            tag = f"_{gp['kernel_type']}{iso}r{int(gp['n_restarts'])}"
            if gp["auto_select"]:
                tag += "auto"
            if gp["noisy"]:
                tag += "noisy"
            return tag

        if st == "pce_gpe":
            pg = self.pce_gpe_options
            q_str = str(pg["pce_q_norm"]).replace(".", "")
            tag = f"_q{q_str}d{pg['pce_deg']}_{pg['kernel_type']}"
            if pg["auto_select"]:
                tag += "auto"
            return tag

        pce = self.pce_options
        deg = pce["degree"]
        deg_str = "-".join(str(d) for d in deg) if isinstance(deg, (list, tuple)) else str(int(deg))
        q_str = str(pce["q_norm"]).replace(".", "")
        return f"_q{q_str}d{deg_str}"

    @property
    def _transform_tag(self):
        """Transform suffix for the run name, if any."""
        return f"_x{self.transform}" if self.transform else ""

    @property
    def reg_method(self):
        if self.surrogate_type in ("gpe", "gpe_torch"):
            return ""
        if self.surrogate_type == "pce_gpe":
            return self.pce_gpe_options["pce_reg_method"]
        return self.pce_options["reg_method"]

    @property
    def q_norm(self):
        return self.pce_options["q_norm"]

    @property
    def degree(self):
        deg = self.pce_options["degree"]
        return [int(deg)] if isinstance(deg, (int, float)) else deg

    @property
    def n_nodes(self):
        """Number of depths trained on, or None in range mode.

        In range mode which nodes survive depends on the training data, so the
        count is only known after loading; the manifest records it then.
        """
        z = self.z_interest
        return None if z is None else len(z)

    @property
    def run_name(self):
        """Descriptive label for this surrogate config: {type}_{reg}_{qoi}_{N}N_{n}TP_q{q}d{deg}{x}."""
        tp_tag = f"{self.n_init}TP" if self.n_init is not None else "allTP"
        n_tag = "range" if self.n_nodes is None else self.n_nodes
        base = (f"{self.surrogate_type}{'_' + self.reg_method if self.reg_method else ''}"
                f"_{self.output_qoi}_{n_tag}N_{tp_tag}")
        return base + self._q_tag + self._transform_tag

    def surrogate_specs(self):
        """Settings that define the engine, for the fingerprint and the manifest."""
        st = self.surrogate_type
        base = {
            "case": self.case,
            "node_tag": self.node_tag,
            "output_qoi": self.output_qoi,
            "type": st,
            "n_nodes": self.n_nodes,
            "z_interest": (sorted(self.z_interest, key=_depth_sort_key)
                           if self.z_interest is not None else None),
            "z_range": self.z_range,
            "z_min_variance": self.z_min_variance,
            "t_interest": self.t_interest,
            "transform": self.transform,
            "qoi_floor": self.qoi_floor,
            "n_init": self.n_init,
            "training_data": self.training_path.name,
        }
        if st in ("gpe", "gpe_torch"):
            return {**base, "gp_opts": self.gp_options}
        if st == "pce_gpe":
            return {**base, "pce_opts": self.pce_options, "gp_opts": self.gp_options}
        return {**base, "pce_opts": self.pce_options}

    def surrogate_fingerprint(self):
        """Short stable hash of surrogate_specs()."""
        canonical = json.dumps(self.surrogate_specs(), sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    # ---- per-setup engine registry (config -> engine_v{N}) ---------------- #
    @property
    def surrogate_results_root(self):
        """Holds every engine_v{N}/ plus the registry and index."""
        return self.surrogate_setup_dir / "surrogate_results"

    @property
    def _registry_path(self):
        return self.surrogate_results_root / REGISTRY_FILENAME

    def _load_registry(self):
        """The registry, or an empty one if it does not exist yet."""
        p = self._registry_path
        if p.exists():
            try:
                data = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                data = {}
        else:
            data = {}
        data.setdefault("engines", {})
        data.pop("next_version", None)
        return data

    def _next_version(self, registry):
        """Return the lowest unused version number (checking registry and disk)."""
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
        """Find an engine in engines.json by fingerprint. Exact match only, so
        any change to surrogate_specs() trains into a new engine_v{N}."""
        return registry.get("engines", {}).get(self.surrogate_fingerprint())

    def resolve_engine_dir(self, create=False):
        """The engine_v{N}/ for this config: existing, or the next free one."""
        registry = self._load_registry()
        entry = self._find_registry_entry(registry)
        if entry is not None:
            self._reserved_version = entry["version"]
            return self.surrogate_results_root / entry["dir"]

        # Remember the version handed out so training and registration stay consistent
        self._reserved_version = self._next_version(registry)
        return self.surrogate_results_root / f"engine_v{self._reserved_version}"

    def register_engine_dir(self):
        """Record the trained surrogate in engines.json and update engines.txt."""
        registry = self._load_registry()
        existing = self._find_registry_entry(registry)

        version = existing["version"] if existing else getattr(self, "_reserved_version", None)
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
        """The engine_v{N}/ for this config."""
        return self.resolve_engine_dir(create=False)

    @property
    def engine_path(self):
        return self.surrogate_results_dir / ENGINE_FILENAME

    def build_meta_model_opts(self):
        """Return a lambda that builds the untrained surrogate once `inputs` exists.

          pce       -> PCE     (polynomial chaos)
          gpe       -> GPESkl  (Gaussian process, scikit-learn)
          gpe_torch -> GPEGPy  (Gaussian process, PyTorch)
          pce_gpe   -> PCEGPR  (PCE + GP hybrid)
        """
        bvr = _import_bvr()
        stype = self.surrogate_type

        # ---- GP branch (PyTorch option) --------------------------------- #
        if stype == "gpe_torch":
            TorchGP = getattr(bvr, "GPEGPy", None) or getattr(bvr, "GPETorch", None)
            if TorchGP is None:
                raise ValueError(
                    "surrogate.type: 'gpe_torch' requested but neither 'GPEGPy' nor 'GPETorch' "
                    "was found in bayesvalidrox."
                )
            gp = self.gp_options
            return lambda inputs: TorchGP(
                input_obj=inputs,
                meta_model_type="GPE",
                kernel_type=gp.get("kernel_type", "RBF"),
                isotropy=gp.get("isotropy", False),
                auto_select=gp.get("auto_select", False),
                n_restarts=gp.get("n_restarts", 10),
                noisy=gp.get("noisy", False),
                nugget=gp.get("nugget", 1e-5),
                normalize_x_method=gp.get("normalize_x_method", "norm"),
                dim_red_method=gp.get("dim_red_method", "no"),
                input_transform=gp.get("input_transform", "user"),
            )

        # ---- GP branch (Scikit-Learn option) ---------------------------- #
        if stype == "gpe":
            GPESkl = bvr.GPESkl
            gp = self.gp_options
            return lambda inputs: GPESkl(
                input_obj=inputs,
                meta_model_type="GPE",
                kernel_type=gp.get("kernel_type", "RBF"),
                isotropy=gp.get("isotropy", False),
                auto_select=gp.get("auto_select", False),
                n_restarts=gp.get("n_restarts", 10),
                noisy=gp.get("noisy", False),
                nugget=gp.get("nugget", 1e-9),
                normalize_x_method=gp.get("normalize_x_method", "norm"),
                transform_y_method=gp.get("transform_y_method", "norm"),
                gpe_reg_method=gp.get("gpe_reg_method", "LBFGS"),
                dim_red_method=gp.get("dim_red_method", "no"),
                input_transform=gp.get("input_transform", "user"),
            )

        # ---- PCE+GP hybrid ---------------------------------------- #
        if stype == "pce_gpe":
            PCEGPR = bvr.PCEGPR
            pg = self.pce_gpe_options
            return lambda inputs: PCEGPR(
                input_obj=inputs,
                meta_model_type=pg.get("meta_model_type", "PCE_GPR"),
                pce_model_type=pg.get("pce_model_type", "aPCE"),
                pce_reg_method=pg.get("pce_reg_method", "OLS"),
                pce_deg=pg.get("pce_deg", 1),
                pce_q_norm=pg.get("pce_q_norm", 1.0),
                kernel_type=pg.get("kernel_type", "RBF"),
                auto_select=pg.get("auto_select", False),
                normalize_x_method=pg.get("normalize_x_method", "norm"),
                dim_red_method=pg.get("dim_red_method", "no"),
                bootstrap_method=pg.get("bootstrap_method", "fast"),
                n_bootstrap_itrs=pg.get("n_bootstrap_itrs", 1),
                input_transform=pg.get("input_transform", "user"),
            )

        # ---- PCE -------------------------------------------------- #
        PCE = bvr.PCE
        pce = self.pce_options
        return lambda inputs: PCE(
            input_obj=inputs,
            meta_model_type=pce.get("type", "aPCE"),
            pce_reg_method=pce.get("reg_method", "OLS"),
            pce_q_norm=pce.get("q_norm", 1.0),
            pce_deg=pce.get("degree", [1]),
            dim_red_method=pce.get("dim_red_method", "no"),
            bootstrap_method=pce.get("bootstrap_method", "fast"),
            n_bootstrap_itrs=pce.get("n_bootstrap_itrs", 1),
            input_transform=pce.get("input_transform", "user"),
        )

    # ---- manifests ------------------------------------------ #
    def config_hash(self):
        """Content hash of this yaml plus the two it points at."""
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

    # ---- error-catching ---- #
    def require_training_data(self):
        """Fail early if the training file is missing or built for another case."""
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

    # ---- human-readable plan --------------------------------------------- #
    def describe(self):
        try:
            train_rel = self.training_path.relative_to(self.workflow_dir)
        except Exception:
            train_rel = self.training_path
        n_init_str = f" (n_init={self.n_init})" if self.n_init is not None else ""
        lines = [
            f"Experiment : {self.name}   ({self.path})",
            f"Case       : {self.case}",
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
            f"Type       : {self.surrogate_type}",
            f"Engine     -> {engine_rel}  ({status})",
            (f"Depths     : {self.z_interest}" if self.z_interest is not None
             else f"Depths     : range {list(self.z_range)}, "
                  f"min_variance {self.z_min_variance:g}"),
        ]
        return "\n".join(lines)
