"""
data_io.py - Read the model box's HDF5 files into the arrays the surrogate needs.

This replaces the old NPZ path (ogs_bvr_adapter.load_and_extract_data). The public
function keeps the SAME signature and return value as before, so runner.py and
reader.py work unchanged:

    X, y, param_names, t_values = load_and_extract_data(path, output_qoi, z_interest)

What the model box writes (verified against a real run, Case1, 5 samples):

    sampled_data/
        uncertain_parameters/
            {folder}/{layer}/{property} -> array(n_samples)
            folder is one of: geometry, rock_data,
                              nuclide_sorption_data, nuclide_water_diffusivity_data
    simulation_results/
        {qoi}/keys   -> (n_points, 4)  each row is (x, y, z, t)
        {qoi}/values -> (n_points, n_samples)            for scalar QoIs
                     -> (n_points, n_samples, n_comp)    for vector QoIs (e.g. Flux)

Notes on the layout:
  * keys/values are two PARALLEL arrays, not a dict of tuples.
  * The grid is regular: n_points == n_z * n_t, ordered t-major (all depths for
    t0, then all depths for t1, ...).
  * For 1D runs x and y are all zero; we detect that and ignore them. Keeping the
    4-component format means 2D/3D needs no interface change later.
  * Depth selection uses NEAREST NODE, never interpolation - interpolating across
    a rock-layer boundary would mix materials and misrepresent boundary flux.

A file with `sampled_data` but no `simulation_results` is a pure sample set
(inputs with no model run yet); y is returned as None so the caller can use it
for prediction.
"""

from pathlib import Path

import h5py
import numpy as np

# The order groups are walked in. Fixing it here is what guarantees the columns of
# X always line up with param_names, no matter what the config lists first.
GROUP_ORDER = (
    "geometry",
    "rock_data",
    "nuclide_sorption_data",
    "nuclide_water_diffusivity_data",
)

DESIGN_KEY = "sampled_data"
RESPONSE_KEY = "simulation_results"
UNCERTAIN_KEY = "uncertain_parameters"


# --------------------------------------------------------------------------- #
# design (inputs)
# --------------------------------------------------------------------------- #
def _walk_design(group):
    """Yield (param_name, values) in a deterministic order.

    param_name is "{folder}_{layer}_{property}", e.g. rock_data_Host_rock_porosity.
    Groups are visited in GROUP_ORDER; layers and properties are sorted, so the
    same file always produces the same column order.
    """
    names = list(group.keys())
    ordered = [g for g in GROUP_ORDER if g in names]
    ordered += sorted(n for n in names if n not in GROUP_ORDER)  # future-proof

    for folder in ordered:
        layers = group[folder]
        for layer in sorted(layers.keys()):
            props = layers[layer]
            # a layer is normally a group of properties; tolerate a bare dataset
            if isinstance(props, h5py.Dataset):
                yield f"{folder}_{layer}", np.asarray(props[()]).ravel()
                continue
            for prop in sorted(props.keys()):
                yield f"{folder}_{layer}_{prop}", np.asarray(props[prop][()]).ravel()


def read_design(h5file, param_names=None):
    """Flatten the sampled parameters into X (n_samples, n_params) + names.

    Args:
        param_names: the exact column order to produce, normally from
            prepare_data.get_param_names_from_config(). PASS THIS whenever the
            design feeds a surrogate.

            Without it the columns fall back to alphabetical order, which does
            NOT match the order the config declares properties in (a config
            listing "porosity, density" yields density first alphabetically).
            The marginals in the BVR input space follow the config, so a
            mismatch would silently pair every column with the wrong
            distribution - the surrogate still trains, and is quietly wrong.
    """
    if DESIGN_KEY not in h5file:
        raise KeyError(
            f"'{DESIGN_KEY}' not found in the file. Available: {list(h5file.keys())}"
        )
    root = h5file[DESIGN_KEY]
    root = root[UNCERTAIN_KEY] if UNCERTAIN_KEY in root else root

    found = dict(_walk_design(root))
    if not found:
        raise ValueError("No uncertain parameters found in the design.")

    if param_names is None:
        names = list(found)
    else:
        missing = [n for n in param_names if n not in found]
        if missing:
            raise KeyError(
                f"Parameters requested by the config are absent from the data "
                f"file: {missing}\nFile contains: {sorted(found)}"
            )
        names = list(param_names)

    X = np.column_stack([found[n] for n in names])
    return X, names


# --------------------------------------------------------------------------- #
# response (outputs)
# --------------------------------------------------------------------------- #
def _nearest(available, requested):
    """Index of the closest available value (nearest node, not interpolation)."""
    return int(np.argmin(np.abs(np.asarray(available) - float(requested))))


def read_response(h5file, output_qoi, z_interest=None, t_interest=None,
                  flux_component=2):
    """Extract one QoI as {depth_label: array(n_samples, n_timesteps)}.

    Args:
        output_qoi     : key under simulation_results, e.g. "I-129".
        z_interest     : depths to keep; None keeps every depth node.
        t_interest     : time steps to keep; None keeps all.
        flux_component : which component to take for vector QoIs. Default 2 (z),
                         the only meaningful direction in a 1D column.

    Returns:
        (y, t_values) or (None, None) when the file holds no model results.
    """
    if RESPONSE_KEY not in h5file:
        return None, None

    results = h5file[RESPONSE_KEY]
    if output_qoi not in results:
        raise KeyError(
            f"QoI '{output_qoi}' not in the results. Available: {list(results.keys())}"
        )

    keys = results[output_qoi]["keys"][:]        # (n_points, 4) -> x, y, z, t
    values = results[output_qoi]["values"][:]    # (n_points, n_samples[, n_comp])

    # Vector QoI (e.g. Flux): pick one component. In 1D only z carries signal.
    if values.ndim == 3:
        values = values[:, :, flux_component]

    x, yc, z, t = keys[:, 0], keys[:, 1], keys[:, 2], keys[:, 3]
    if not (np.allclose(x, 0.0) and np.allclose(yc, 0.0)):
        raise NotImplementedError(
            "Non-zero x/y found: this file is 2D/3D. read_response() currently "
            "assumes a 1D column (x = y = 0)."
        )

    z_all = np.unique(z)
    t_all = np.unique(t)

    t_keep = t_all if t_interest is None else np.array(
        [t_all[_nearest(t_all, tv)] for tv in np.atleast_1d(t_interest)]
    )
    z_keep = z_all if z_interest is None else np.array(
        [z_all[_nearest(z_all, zv)] for zv in np.atleast_1d(z_interest)]
    )

    # Build a (z, t) lookup once, then slice per requested depth.
    n_samples = values.shape[1]
    y = {}
    for z_target in z_keep:
        rows = np.flatnonzero(z == z_target)          # one row per time step
        t_rows = t[rows]
        order = np.argsort(t_rows)
        rows, t_rows = rows[order], t_rows[order]

        cols = [rows[np.flatnonzero(t_rows == tv)[0]] for tv in t_keep]
        # (n_timesteps, n_samples) -> transpose to (n_samples, n_timesteps)
        y[str(float(z_target))] = values[cols, :].T.reshape(n_samples, len(t_keep))

    return y, t_keep


# --------------------------------------------------------------------------- #
# public API - same signature as the old NPZ loader
# --------------------------------------------------------------------------- #
def load_and_extract_data(file_path, output_qoi, z_interest=None, t_interest=None,
                          transform_config=None, flux_component=2,
                          param_names=None):
    """Load an HDF5 file from the model box, formatted for BayesValidRox.

    Drop-in replacement for the old ogs_bvr_adapter.load_and_extract_data().

    Args:
        param_names: column order for X, from
            prepare_data.get_param_names_from_config(). Always pass it when the
            data feeds a surrogate, so the columns line up with the marginals of
            the input space (see read_design for why this matters).

    Returns:
        X           : np.ndarray (n_samples, n_params)
        y           : dict {depth_label: (n_samples, n_timesteps)}, or None when
                      the file has no model results (sample-only file)
        param_names : list[str], aligned with the columns of X
        t_values    : np.ndarray of the time steps kept, or None
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    print(f"Loading samples from: {path}")
    with h5py.File(path, "r") as f:
        X, param_names = read_design(f, param_names=param_names)
        y, t_values = read_response(
            f, output_qoi, z_interest, t_interest, flux_component=flux_component
        )

    if y is not None:
        # Concentrations below this are numerical noise, not physical signal.
        # Fluxes may legitimately be tiny/negative, so leave them alone.
        if "flux" not in output_qoi.lower():
            for key in y:
                y[key][y[key] < 1e-12] = 0.0

        if transform_config is not None:
            from .scaling import scale_data
            y = scale_data(y, transform_config)

    return X, y, param_names, t_values


def describe(file_path):
    """Print what a results file contains. Handy when checking a new run."""
    with h5py.File(file_path, "r") as f:
        print(f"File: {file_path}")
        print(f"Top-level keys: {list(f.keys())}")
        if DESIGN_KEY in f:
            X, names = read_design(f)
            print(f"\nDesign : {X.shape[0]} samples x {X.shape[1]} parameters")
            for n in names:
                print(f"   - {n}")
        if RESPONSE_KEY in f:
            print(f"\nQoIs available: {list(f[RESPONSE_KEY].keys())}")
            for q in f[RESPONSE_KEY]:
                k = f[RESPONSE_KEY][q]["keys"]
                v = f[RESPONSE_KEY][q]["values"]
                z = np.unique(k[:, 2])
                t = np.unique(k[:, 3])
                print(f"   {q}: {len(z)} depths x {len(t)} time steps, "
                      f"values{v.shape}")
        else:
            print("\nNo model results in this file (sample-only).")
