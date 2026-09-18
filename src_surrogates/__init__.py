"""Code shared by the surrogate and decision-support boxes: experiment
config, HDF5 reading, geometry, scaling, validation, manifests and
bayesvalidrox. Plots and the report are in decision_support_uq/src/.

Usage from the repo root:
    from src_surrogates.runner import train_surrogate
"""


def _alias_legacy_modules():
    """Map the old "surrogate.src..." module names to this package, so
    older engine pickles still load.
    """
    import sys as _sys

    for legacy in ("surrogate.src", "decision_support_uq.src"):
        if legacy not in _sys.modules:
            _sys.modules[legacy] = _sys.modules[__name__]


_alias_legacy_modules()

from .runner import train_surrogate

__all__ = ["train_surrogate"]
