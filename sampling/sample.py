"""Runs the sampling-only workflow described by input/sampling_config.yaml.

Run from sampling/ (`cd sampling && python sample.py`). Internally changes
into ../model/ before loading model/input/config/config.yaml, since that
file's own paths (units, data directories, bc_functions, ...) are relative
to model/, not sampling/ - see ../model/readme.md.
"""
import os
from pathlib import Path

import yaml

from Yaml2OGSprj.api.run_ensemble import sample_from_sampling_config
from Yaml2OGSprj.config.config import Config

SAMPLING_DIR = Path(__file__).parent
MODEL_DIR = SAMPLING_DIR.parent / "model"
SAMPLING_CONFIG_PATH = SAMPLING_DIR / "input" / "sampling_config.yaml"
CONFIG_PATH = MODEL_DIR / "input" / "config" / "config.yaml"


def _load_config() -> Config:
    return Config.from_yaml(CONFIG_PATH)


if __name__ == "__main__":

    with open(SAMPLING_CONFIG_PATH) as f:
        sample_type = yaml.safe_load(f).get("sample_type", "random")

    if sample_type == "random":
        # config.yaml's own paths are relative to model/ (see
        # ../model/readme.md) - switch there for the duration of loading/
        # sampling so they resolve correctly regardless of where this
        # script was actually invoked from.
        original_cwd = Path.cwd()
        os.chdir(MODEL_DIR)
        try:
            output_path = sample_from_sampling_config(SAMPLING_CONFIG_PATH, _load_config())
        finally:
            os.chdir(original_cwd)
        print(f"Sampled parameters written to {output_path}")
    else:
        pass
