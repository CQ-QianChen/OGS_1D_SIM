"""Shared library code for the surrogate and decision-support boxes.

One package so the two boxes stop vendoring duplicate copies of data_io,
geometry, scaling and bayesvalidrox. The boxes keep their own entry scripts
and input/ folders; only the library lives here.

Usage from the repo root:
    from src_surrogates.runner import train_surrogate
    from src_surrogates.reader import SurrogateReader
"""
from .runner import train_surrogate
from .reader import SurrogateReader

__all__ = ["train_surrogate", "SurrogateReader"]
