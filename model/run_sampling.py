"""Builds a Config from input/config/config.yaml and runs it - either once,
or as an ensemble that samples properties across multiple draws.

Expected layout (see input/*/readme.md for details on each folder):
    input/config/config.yaml          - Config: geometry, physics, BCs, solver/timeloop.
    input/config/ensemble_config.yaml - which properties to sample, and how many draws (ensemble runs only).
    input/bc_functions/*.py           - one (x, y, z, t) -> (is_dirichlet, value) function per Python BC, referenced from config.yaml by file name.
    input/rock_data/, nuclide_data/, site_data/, sorption_coefficient/ - one YAML per rock/nuclide.
    output/                           - every run below writes its project file and results here.

Run this file directly (`python run_sampling.py`) to execute a single
deterministic run - see __main__ at the bottom to switch to an ensemble run
instead.
"""
from pathlib import Path

from Yaml2OGSprj.api.run import run_from_source
from Yaml2OGSprj.api.run_ensemble import ensemble_run_from_source
from Yaml2OGSprj.config.config import Config
from Yaml2OGSprj.config.concentration_setup import PythonConcentrationBC


MODEL_DIR = Path(__file__).parent
INPUT_DIR = MODEL_DIR / "input"
OUTPUT_DIR = MODEL_DIR / "output"

CONFIG_PATH = INPUT_DIR / "config" / "config.yaml"
ENSEMBLE_CONFIG_PATH = INPUT_DIR / "config" / "ensemble_config.yaml"
GEOMETRY_PATH = INPUT_DIR / "geometry" / "units.yaml"


def run_single():
    """Builds, runs, and post-processes one deterministic OGS project file
    from input/config/config.yaml."""
    config = Config.from_yaml(CONFIG_PATH)

    # config.yaml's database_dir/output_dir/BC function_file are whatever
    # paths the machine that wrote it had - override them to this project's
    # own input/output folders so the run still works after a fresh git clone.
    config.database_dir = INPUT_DIR
    config.output_dir = OUTPUT_DIR
    config.set_relative_paths(overwrite=True)
    for bc in config.concentration_setup.boundary_conditions.values():
        if isinstance(bc, PythonConcentrationBC):
            bc.function_file = INPUT_DIR / "bc_functions" / Path(bc.function_file).name
    # Prefer input/geometry/units.yaml over config.yaml's own inline units
    # block - keeps the column's geometry in one place, editable without
    # touching config.yaml, and shared between config.yaml's as-authored
    # units and whatever this project's geometry file currently says.
    config.units = GEOMETRY_PATH
    config.resolve_units()
    return run_from_source(config)


def run_ensemble():
    """Runs an ensemble whose sampled properties come entirely from
    input/config/ensemble_config.yaml (medium_properties/nuclide_properties):
    draws sample_size values for each entry there (from its declared
    distribution, or the fixed list you supply), then executes one run per
    draw.
    """
    config = Config.from_yaml(CONFIG_PATH)

    config.database_dir = INPUT_DIR
    config.output_dir = OUTPUT_DIR
    config.set_relative_paths(overwrite=True)
    for bc in config.concentration_setup.boundary_conditions.values():
        if isinstance(bc, PythonConcentrationBC):
            bc.function_file = INPUT_DIR / "bc_functions" / Path(bc.function_file).name
    # Prefer input/geometry/units.yaml over config.yaml's own inline units
    # block - keeps the column's geometry in one place, editable without
    # touching config.yaml, and shared between config.yaml's as-authored
    # units and whatever this project's geometry file currently says.
    config.units = GEOMETRY_PATH
    config.resolve_units()

    return ensemble_run_from_source(config, ENSEMBLE_CONFIG_PATH)


def run_ensemble_with_manual_samples():
    """Same ensemble as run_ensemble(), but overrides (or adds) sampled
    values for specific rock/property combinations programmatically instead
    of relying on ensemble_config.yaml's `medium_properties` distributions -
    handy when the values come from elsewhere (e.g. another script) rather
    than being hand-written into YAML.

    EDIT manual_properties below to name rock units/properties that
    actually exist in input/rock_data/ - the values here are placeholders.
    """
    config = Config.from_yaml(CONFIG_PATH)

    config.database_dir = INPUT_DIR
    config.output_dir = OUTPUT_DIR
    config.set_relative_paths(overwrite=True)
    for bc in config.concentration_setup.boundary_conditions.values():
        if isinstance(bc, PythonConcentrationBC):
            bc.function_file = INPUT_DIR / "bc_functions" / Path(bc.function_file).name
    # Prefer input/geometry/units.yaml over config.yaml's own inline units
    # block - keeps the column's geometry in one place, editable without
    # touching config.yaml, and shared between config.yaml's as-authored
    # units and whatever this project's geometry file currently says.
    config.units = GEOMETRY_PATH
    config.project_name=""
    config.resolve_units()

    manual_properties = {
        "rock_properties": {
            # "<rock_unit_name>": {"<property_name>": [<sample_size values>]},
        },
    }
    return ensemble_run_from_source(
        config,
        ENSEMBLE_CONFIG_PATH,
        manual_properties=manual_properties,
    )


if __name__ == "__main__":
    # Default: a single run. Swap for run_ensemble() or
    # run_ensemble_with_manual_samples() once ensemble_config.yaml and the
    # sampled properties are set up.
    result = run_ensemble()
    print(f"Run finished. Results written under {OUTPUT_DIR}")
