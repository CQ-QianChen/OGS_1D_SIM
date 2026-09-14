"""Shared library code for the surrogate and decision-support boxes.

Holds what both boxes need: the experiment config, the HDF5 data layer,
geometry, scaling, validation, the manifest format and bayesvalidrox.
Plotting and report rendering belong to decision_support_uq/src/.

Usage from the repo root:
    from src_surrogates.runner import train_surrogate
"""


def _alias_legacy_modules():
    """Let engines pickled before this package existed still unpickle.

    They store class paths such as "surrogate.src.bayesvalidrox...", which is
    where bayesvalidrox used to live; point those names at this package.
    """
    import sys as _sys

    for legacy in ("surrogate.src", "decision_support_uq.src"):
        if legacy not in _sys.modules:
            _sys.modules[legacy] = _sys.modules[__name__]


_alias_legacy_modules()

from .runner import train_surrogate

__all__ = ["train_surrogate"]
