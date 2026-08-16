"""Surrogate box — library code.

Everything the surrogate needs lives here so the box is self-contained:
our modules (runner, reader, prepare_data, ...) plus the vendored
bayesvalidrox package.

Usage from the repo root (same pattern as sampling/model boxes):
    from surrogate.src.runner import train_surrogate
"""
from .runner import train_surrogate

__all__ = ["train_surrogate"]
