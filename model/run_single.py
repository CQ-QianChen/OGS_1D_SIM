"""Builds, runs, and post-processes one deterministic OGS project file
from input/config/config.yaml - no sampling.

Must be run with model/ as the current working directory
(`cd model && python run_single.py`), since input/config/config.yaml's own
paths are relative to it. See ../model/readme.md.
"""
from pathlib import Path

from Yaml2OGSprj.api.run import run_from_source
from Yaml2OGSprj.config.config import Config

CONFIG_PATH = Path("input") / "config" / "config.yaml"


def run_single():
    """Builds, runs, and post-processes one deterministic OGS project file
    from input/config/config.yaml."""
    config = Config.from_yaml(CONFIG_PATH)
    return run_from_source(config)


if __name__ == "__main__":
    result = run_single()
    print("Run finished. Results written under input/config/config.yaml's output_dir.")
