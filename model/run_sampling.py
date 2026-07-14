"""Example of how to use Yaml2OGSprj to build a Config from
input/config/config.yaml and run it - either once, or as an ensemble that
samples properties across multiple draws.

Three entry points, in increasing order of control over sampling:
    run_single()                    - one deterministic run, no sampling.
    run_ensemble()                  - an ensemble sampled entirely from ensemble_config.yaml.
    run_ensemble_with_manual_samples() - same ensemble, with some values supplied programmatically
                                          instead of drawn from ensemble_config.yaml's distributions.

Run this file directly (`python run_sampling.py`) to execute whichever one
__main__ calls at the bottom.
"""
from pathlib import Path

from scipy import stats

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


def _load_config() -> Config:
    """Loads input/config/config.yaml and rewires it to this project's own
    input/output folders, so it runs the same after a fresh git clone
    regardless of what machine originally wrote config.yaml.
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
    return config


def run_single():
    """Builds, runs, and post-processes one deterministic OGS project file
    from input/config/config.yaml."""
    config = _load_config()
    return run_from_source(config)


def run_ensemble():
    """Runs an ensemble whose sampled properties come entirely from
    input/config/ensemble_config.yaml (medium_properties/nuclide_properties):
    draws sample_size values for each entry there (from its declared
    distribution, or the fixed list you supply), then executes one run per
    draw.
    """
    config = _load_config()
    return ensemble_run_from_source(config, ENSEMBLE_CONFIG_PATH)


def run_ensemble_with_manual_samples():
    """Same ensemble as run_ensemble(), but overrides (or adds) sampled
    values for specific rock/property combinations programmatically instead
    of relying on ensemble_config.yaml's `medium_properties`/
    `nuclide_properties` distributions - handy when the values come from
    elsewhere (e.g. another script) rather than being hand-written into YAML.

    Demonstrates the two ways to supply a manual sample:
      - medium_properties: a fixed list of values you already have.
      - nuclide_properties: values drawn here from a distribution (any
        scipy.stats distribution works, not just the ones in
        input/sorption_coefficient/*.yaml).
    """
    config = _load_config()

    manual_properties = {
        # Opalinus_Clay porosity: 10 (= ensemble_config.yaml's sample_size)
        # fixed values, given directly instead of drawn from a distribution.
        "medium_properties": {
            "Opalinus_Clay": {
                "porosity": [0.14, 0.145, 0.148, 0.15, 0.152, 0.153, 0.155, 0.157, 0.16, 0.165],
            },
        },
        # I-129 sorption_coefficient in Opalinus_Clay: 10 values drawn from
        # the same lognormal distribution recorded in
        # input/sorption_coefficient/Opalinus_Clay.yaml.
        "nuclide_properties": {
            "Opalinus_Clay": {
                "I-129": {
                    "sorption_coefficient": list(
                        stats.lognorm(s=1.19, scale=0.00109, loc=0.0).rvs(size=10, random_state=3141592)
                    ),
                },
            },
        },
    }
    return ensemble_run_from_source(
        config,
        ENSEMBLE_CONFIG_PATH,
        manual_properties=manual_properties,
    )


if __name__ == "__main__":
    result = run_ensemble_with_manual_samples()
    print(f"Run finished. Results written under {OUTPUT_DIR}")
