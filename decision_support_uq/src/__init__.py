"""Decision-support UQ box — library code.

Reads an already-trained surrogate (produced by the `surrogate` box) and
produces validation diagnostics, uncertainty-quantification plots, and an
HTML report. Vendors its own copies of the small data/geometry/scaling
utilities and bayesvalidrox, same as the surrogate and model boxes each
vendor their own dependencies - this box never imports from surrogate/src/.

Usage from the repo root:
    from decision_support_uq.src.reader import SurrogateReader
"""
from .reader import SurrogateReader

__all__ = ["SurrogateReader"]
