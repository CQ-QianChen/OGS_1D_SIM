"""Code shared by the surrogate and decision-support boxes: experiment
config, HDF5 reading, geometry, scaling, validation, manifests and
bayesvalidrox. Plots and the report are in decision_support_uq/src/.

Usage from the repo root:
    from src_surrogates.runner import train_surrogate
"""


from .runner import train_surrogate

__all__ = ["train_surrogate"]
