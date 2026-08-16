"""
sequential.py - placeholder for sequential / active-learning experimental design.

Sequential design works by training on an initial set, using the surrogate to
pick the next most informative sample point, running the FORWARD MODEL at that
point, adding it to the training set and retraining - in a loop.

It is DISABLED in this workflow, deliberately:

  * running OGS is the model box's job. Calling it from inside the surrogate box
    would mean importing the model package here, which breaks the isolation the
    box architecture depends on (and the two boxes pin conflicting versions of
    ogs/ogstools, so they cannot share one environment anyway).
  * the loop also raises questions nobody has settled yet - whether new points
    extend the existing dataset or write a copy, and how that is versioned.

To re-enable it later, the intended route is UM-Bridge: the model box runs as a
server exposing a fixed interface, and the surrogate box queries it as a client.
Both keep their own environments. See BOX_INTERFACES.md.

Until then, provide pre-computed training data from the model box.
"""

import warnings


def warn_if_sequential_requested(n_init_samples, n_max_samples):
    """Warn (don't crash) when a config asks for more points than it provides.

    A user who sets n_max_samples > n_init_samples is asking for sequential
    design. Rather than silently training on fewer points than requested - which
    looks like it worked - say plainly that the extra points will not be
    generated, and return the number actually used.
    """
    if n_max_samples is None or n_init_samples is None:
        return n_init_samples

    if n_max_samples > n_init_samples:
        warnings.warn(
            f"Sequential design requested (n_init={n_init_samples}, "
            f"n_max={n_max_samples}), but sequential design is DISABLED in this "
            f"workflow: the surrogate box cannot call the OGS model box. "
            f"Training with the {n_init_samples} available points instead. "
            f"To use more points, generate a larger sample set with the sampling "
            f"and model boxes.",
            UserWarning,
            stacklevel=2,
        )
        return n_init_samples

    return n_init_samples


def ogs_forward_model(xx, **kwargs):
    """Forward-model hook BayesValidRox would call during sequential design.

    Never invoked while sequential design is disabled; defined because BVR's
    PyLinkForwardModel expects a target. Raises loudly rather than returning
    nonsense, so a future config that switches sequential design on fails fast
    instead of training on empty results.
    """
    raise NotImplementedError(
        "Sequential design is disabled: the surrogate box does not run OGS. "
        "Provide pre-computed training data from the model box, or re-enable "
        "sequential design via UM-Bridge (see the module docstring)."
    )
