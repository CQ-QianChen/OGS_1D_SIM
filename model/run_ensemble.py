"""Runs an ensemble whose sampled properties come entirely from
input/config/ensemble_config.yaml (medium_properties/nuclide_properties):
draws sample_size values for each entry there (from its declared
distribution, or the fixed list you supply), then executes one run per
draw.

Must be run with model/ as the current working directory
(`cd model && python run_ensemble.py`), since input/config/config.yaml's
own paths are relative to it. See ../model/readme.md.
"""
from pathlib import Path

from Yaml2OGSprj.api.run_ensemble import ensemble_run_from_source
from Yaml2OGSprj.config.config import Config

CONFIG_PATH = Path("input") / "config" / "config.yaml"
ENSEMBLE_CONFIG_PATH = Path("input") / "config" / "ensemble_config.yaml"


def run_ensemble():
    """Runs an ensemble whose sampled properties come entirely from
    input/config/ensemble_config.yaml."""
    config = Config.from_yaml(CONFIG_PATH)
    return ensemble_run_from_source(config, ENSEMBLE_CONFIG_PATH)


if __name__ == "__main__":
    result = run_ensemble()
    print("Run finished. Results written under input/config/config.yaml's output_dir.")
