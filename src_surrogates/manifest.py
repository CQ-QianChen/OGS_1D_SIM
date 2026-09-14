"""
manifest.py - The JSON "receipt" written next to every output file, and the
filenames of the engine registry.

The manifest is how the boxes talk to each other: the surrogate box writes one
beside engine.pkl (see experiment.py::write_manifest), and the decision-support
box reads it back to learn the QoI, case and depths an engine was trained on
without opening a surrogate config. Both sides import the format from here, so
there is one definition of it.
"""
import json
from pathlib import Path

_MANIFEST_SUFFIX = ".manifest.json"
ENGINE_FILENAME = "engine.pkl"
REGISTRY_FILENAME = "engines.json"  # Registry mapping config fingerprints to engine_v{N} directories
INDEX_FILENAME = "engines.txt"      # Human-readable summary table rendered from engines.json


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
