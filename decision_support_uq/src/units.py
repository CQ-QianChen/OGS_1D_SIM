"""Unit conversion utilities for decision support UQ.

Provides helper functions to resolve conversion factor and display unit
from the configuration under general.units.
"""
from typing import Any, Dict, Optional, Tuple


def resolve_unit_conversion(
    units_cfg: Optional[Dict[str, Any]], 
    native_qoi: str = "flux"
) -> Tuple[float, Optional[str]]:
    """Resolve conversion factor and target unit string from the configuration.

    Parameters
    ----------
    units_cfg : dict, str, or None
        The 'units' block from the UQ configuration under general.units.
        Supported formats:
          - Dict with 'target' (display label/unit) and optional 'factor' (multiplier):
              units:
                target: "Flux ratio (1/year)"
                factor: 0.1
          - Plain string for unit change without scaling (e.g. units: "mol/L"):
              factor = 1.0, target = "mol/L"
          - None: native units (factor = 1.0, target = None)
    native_qoi : str
        The native quantity of interest name (e.g. "I-129Flux", "I-129").

    Returns
    -------
    tuple of (factor: float, display_unit: str or None)
        factor: multiplier to apply to the simulated data (defaults to 1.0).
        display_unit: string to display on axis labels (or None if unchanged).
    """
    if not units_cfg:
        return 1.0, None

    # If units is simply a string (e.g. units: "mol/L")
    if isinstance(units_cfg, str):
        return 1.0, units_cfg.strip()

    if not isinstance(units_cfg, dict):
        return 1.0, None

    target = units_cfg.get("target")
    factor = units_cfg.get("factor")

    conv_factor = float(factor) if factor is not None else 1.0
    display_unit = str(target).strip() if target is not None else None

    return conv_factor, display_unit
