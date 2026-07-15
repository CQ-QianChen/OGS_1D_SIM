"""Concentration Dirichlet BC for I-129: a continuous release at the
vertical center of the 3-unit column (inside Opalinus_Clay, the host
rock), no Dirichlet BC elsewhere.
"""

# Column: top=0.0, Jurassic_Middle_sequence2 [0, -150], Opalinus_Clay
# [-150, -250], Jurassic_Lower_sequence1 [-250, -400]. -200.0 is the
# geometric midpoint of the whole column and of Opalinus_Clay itself.
SOURCE_Z_MIN = -210.0
SOURCE_Z_MAX = -190.0
# Reused from the OGS_1D_SIM reference file's "continuous release" value -
# a placeholder; replace with a real source-term concentration.
SOURCE_CONCENTRATION = 0.0022


def bc_concentration_i129_opalinus_clay(x, y, z, t):
    """Continuous release band inside Opalinus_Clay, no Dirichlet BC elsewhere.

    Args:
        x, y, z: Point coordinates.
        t: Simulation time, in seconds.

    Returns:
        tuple[bool, float]: ``(is_dirichlet, value)`` - `value` is only
        used when `is_dirichlet` is `True`.
    """
    if SOURCE_Z_MIN <= z <= SOURCE_Z_MAX:
        return (True, SOURCE_CONCENTRATION)
    return (False, 0.0)
