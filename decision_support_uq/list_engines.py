"""
list_engines.py - browse every trained surrogate available to plot.

The UQ box needs exactly one thing from the surrogate box: WHICH engine.pkl
to load. Typing that path by hand is the most error-prone line in a uq_config
(a wrong path silently writes plots into another engine's folder), so this
script prints the menu instead: every case, every engine, what it was trained
on, and the case/engine numbers to name it by.

Usage (from inside decision_support_uq/):

    python list_engines.py                 # all cases
    python list_engines.py --case 1        # just case 1
    python list_engines.py --paths         # also print each engine.pkl path

Reads output/{Case}/surrogate_results/engines.json, the registry the surrogate
box writes. Nothing here imports the surrogate box, and nothing is written.
"""
import argparse
import json
import re
from pathlib import Path

BOX_DIR = Path(__file__).resolve().parent
WORKFLOW_DIR = BOX_DIR.parent
OUTPUT_DIR = WORKFLOW_DIR / "output"


# Engines record their surrogate options under `pce_opts` / `gp_opts`; those
# registered before that layout keep them at the top level, and named the GP
# kernel `kernel` rather than `kernel_type`. The same readers live in
# src_surrogates/experiment.py, mirrored here so this box stays import-free.
_SAMPLE_RE = re.compile(r"sample_(.+?)_size(\d+)_seed(\d+)")


def _sample_info(specs, train):
    """(method, seed, size) for an engine, from either specs layout."""
    method, seed, size = train.get("method"), train.get("seed"), train.get("size")
    if method is None:
        m = _SAMPLE_RE.search(str(specs.get("training_data", "")))
        if m:
            method, size, seed = m.group(1), int(m.group(2)), int(m.group(3))
    return method, seed, size


def _opt(specs, block, key, legacy_key=None):
    """Read a surrogate option from its block, falling back to the flat layout."""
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


def discover_cases():
    """Every case dir that has a surrogate registry, in stable sorted order.

    The case NUMBER is this list's 1-based index. It is deliberately positional
    rather than parsed out of the name ("Case1_..."), so cases that don't follow
    that convention still get a number - and sorting keeps it stable between runs.
    """
    if not OUTPUT_DIR.is_dir():
        return []
    cases = []
    for d in sorted(OUTPUT_DIR.iterdir()):
        reg = d / "surrogate_results" / "engines.json"
        if reg.is_file():
            cases.append((d.name, reg))
    return cases


def load_engines(registry_path):
    """Engine records for one case, sorted by version.

    n_init ("points actually fitted") is only in the registry specs for engines
    trained after that flag existed; for older ones fall back to the engine's own
    manifest, then to train.size. Without this, a 100-point file capped to 80
    would be indistinguishable from an uncapped 100-point run.
    """
    try:
        reg = json.loads(registry_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  ! could not read {registry_path}: {exc}")
        return []

    engines = []
    for entry in reg.get("engines", {}).values():
        specs = entry.get("specs", {})
        train = specs.get("train", {})
        method, seed, size = _sample_info(specs, train)
        engine_dir = registry_path.parent / entry.get("dir", "")
        n_init = specs.get("n_init")
        if n_init is None:
            manifest = engine_dir / "engine.pkl.manifest.json"
            if manifest.is_file():
                try:
                    n_init = json.loads(manifest.read_text()).get("n_init")
                except (OSError, json.JSONDecodeError):
                    n_init = None
        entry["_n_init"] = n_init if n_init is not None else size
        entry["_sample"] = (method, seed, size)
        entry["_specs"] = specs
        entry["_dir"] = engine_dir
        entry["_exists"] = (engine_dir / "engine.pkl").is_file()
        engines.append(entry)
    return sorted(engines, key=lambda e: e.get("version", 0))


def format_case(case_no, case_name, engines, show_paths=False):
    lines = [f"[{case_no}] {case_name}"]
    if not engines:
        lines.append("      (no engines trained yet)")
        return lines

    header = (f"      {'Eng':<6}{'QoI':<10}{'TP':>10}  {'Type':<9}"
              f"{'Deg':>6}{'q':>6}  {'Kernel':<9}"
              f"{'Nodes':>6}  {'Method':<10}{'Seed':>5}  {'Trained':<17}")
    lines += [header, "      " + "-" * (len(header) - 6)]

    for e in engines:
        s = e["_specs"]
        method, seed, size = e["_sample"]
        # PCE columns are blank for a pure GP and vice versa; a pce_gpe engine
        # carries both.
        deg = _opt(s, "pce_opts", "degree")
        deg_str = ("-".join(str(d) for d in deg) if isinstance(deg, list)
                   else _cell(deg))
        q_norm = _opt(s, "pce_opts", "q_norm")
        kernel = _opt(s, "gp_opts", "kernel_type", legacy_key="kernel")
        created = str(e.get("created", "?"))[:16].replace("T", " ")
        # A capped run is the interesting case: show "80/100" so it can't be
        # confused with an uncapped 100-point engine. Same format as engines.txt.
        tp = f"{e['_n_init']}/{_cell(size)}"
        flag = "" if e["_exists"] else "  [MISSING engine.pkl]"
        lines.append(
            f"      v{e.get('version','?'):<5}{str(s.get('output_qoi','?')):<10}"
            f"{tp:>10}  {_cell(s.get('type')):<9}"
            f"{deg_str:>6}{_cell(q_norm):>6}  {_cell(kernel):<9}"
            f"{str(s.get('n_nodes','?')):>6}  "
            f"{_cell(method):<10}{_cell(seed):>5}  {created:<17}{flag}"
        )
        if show_paths:
            lines.append(f"             {engine_relpath(e['_dir'])}")
    return lines


def engine_relpath(engine_dir):
    """The path as a uq_config's surrogate_file wants it: relative to this box."""
    import os
    return os.path.relpath(engine_dir / "engine.pkl", BOX_DIR)


def resolve(case_no, engine_no):
    """Map (case number, engine version) -> engine.pkl path.

    Shared with uq_config.py so the numbers printed here mean exactly the same
    thing when they appear in a .sh script.
    """
    cases = discover_cases()
    if not 1 <= case_no <= len(cases):
        raise ValueError(
            f"--case {case_no} out of range: {len(cases)} case(s) available. "
            f"Run `python list_engines.py` to see them."
        )
    case_name, registry_path = cases[case_no - 1]
    for e in load_engines(registry_path):
        if e.get("version") == engine_no:
            path = e["_dir"] / "engine.pkl"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Registry lists case {case_no} engine v{engine_no}, but "
                    f"{path} does not exist."
                )
            return path, case_name
    raise ValueError(
        f"Case {case_no} ({case_name}) has no engine v{engine_no}. "
        f"Run `python list_engines.py --case {case_no}` to see what it has."
    )


def main():
    parser = argparse.ArgumentParser(
        description="List every trained surrogate engine, by case and engine number.")
    parser.add_argument("--case", type=int, default=None,
                        help="Show only this case number.")
    parser.add_argument("--paths", action="store_true",
                        help="Also print each engine.pkl path.")
    args = parser.parse_args()

    cases = discover_cases()
    if not cases:
        print(f"No trained engines found under {OUTPUT_DIR}.\n"
              f"Train one first with surrogate/input/<experiment>.sh")
        return

    print(f"\nTrained surrogate engines   ({OUTPUT_DIR})")
    print("=" * 78)
    print("  TP = points actually fitted / points in the training file\n")

    for i, (case_name, registry_path) in enumerate(cases, start=1):
        if args.case is not None and args.case != i:
            continue
        for line in format_case(i, case_name, load_engines(registry_path), args.paths):
            print(line)
        print()

    print("=" * 78)
    print("Use in decision_support_uq/input/<experiment>.sh:")
    print("    --case <n> --engine <v>        e.g. --case 1 --engine 2")


if __name__ == "__main__":
    main()
