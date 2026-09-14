"""Decision-support UQ box - library code.

Reads an already-trained surrogate (produced by the `surrogate` box) and
produces validation diagnostics, uncertainty-quantification plots and an HTML
report. Shared pieces - data_io, geometry, scaling, validation, manifest,
bayesvalidrox - come from src_surrogates/; only the post-processing lives here.

Usage from the repo root:
    from decision_support_uq.src.reader import SurrogateReader
"""
from .reader import SurrogateReader

__all__ = ["SurrogateReader"]
