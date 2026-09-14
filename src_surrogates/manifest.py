"""
manifest.py - Read the small JSON "receipt" the surrogate box drops next to
every output file it writes (e.g. engine.pkl.manifest.json).

This box never trains anything, so it has no need for the surrogate box's
full Experiment/SampleSet machinery - only for reading back the receipt a
trained engine already carries, which is enough to know what QoI, case, and
depths it was trained on (see reader.py::_read_manifest()). Kept in sync by
convention with src_surrogates/experiment.py's write_manifest() - same suffix,
same registry filename - but deliberately not imported from there, so this
box stays self-contained.
"""
import json
from pathlib import Path

_MANIFEST_SUFFIX = ".manifest.json"
REGISTRY_FILENAME = "engines.json"   # machine source of truth: config -> version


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
