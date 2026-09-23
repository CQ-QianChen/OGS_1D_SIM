"""Unit conversion and repository scaling utilities for decision support UQ.

Provides helper functions to calculate scaling factors and resolved unit labels
based on physical repository parameters (area, initial inventory) or direct multipliers.
"""
from typing import Any, Dict, Optional, Tuple


def resolve_unit_conversion(
    units_cfg: Optional[Dict[str, Any]], 
    native_qoi: str = "flux"
) -> Tuple[float, Optional[str]]:
    """Resolve conversion factor and target unit string from the configuration.

    Parameters
    ----------
    units_cfg : dict or None
        The 'units' block from the UQ configuration under general.units.
        Supported keys:
          - target: string (e.g. "1/year", "mol/(mol·year)", "mol/year")
          - area: float (in m²)
          - initial_inventory: float (in mol)
          - factor: float (explicit multiplier, overrides area/inventory)
    native_qoi : str
        The native quantity of interest name (e.g. "I-129Flux", "I-129").

    Returns
    -------
    tuple of (factor: float, display_unit: str or None)
        factor: multiplier to apply to the simulated data.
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
    area = units_cfg.get("area")
    inventory = units_cfg.get("initial_inventory") or units_cfg.get("inventory")

    # 1. Direct explicit factor
    if factor is not None:
        return float(factor), str(target) if target else None

    # 2. Physical repository parameters: Area and Initial Inventory -> fractional release rate
    if area is not None and inventory is not None:
        area_val = float(area)
        inv_val = float(inventory)
        if inv_val == 0:
            raise ValueError("initial_inventory cannot be zero in unit conversion.")
        calc_factor = area_val / inv_val
        target_unit = str(target) if target else "1/year"
        return calc_factor, target_unit

    # 3. Physical repository parameter: Area only -> total release rate (mol/year)
    if area is not None and target in ("mol/year", "mol/a"):
        return float(area), str(target)

    # 4. Target specified without parameters
    if target:
        norm_target = str(target).lower().replace(" ", "")
        if norm_target in ("1/year", "1/a", "mol/(mol·year)", "mol/(mol*year)", "mol/mol/year"):
            raise ValueError(
                f"Target unit '{target}' requires both 'area' [m²] and 'initial_inventory' [mol] "
                "(or an explicit 'factor') to compute the fractional release rate."
            )
        # Otherwise treat as label change only (factor 1.0)
        return 1.0, str(target)

    return 1.0, None
