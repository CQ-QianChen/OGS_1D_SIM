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

# The model box stores t in seconds (OGS's native time unit); everything in the
# surrogate box - plots, training_summary, t_start/t_interest filters - assumes
# years. 31,557,600 = 365.25 * 86400, the Julian year used throughout OGS.
SECONDS_PER_YEAR = 31_557_600.0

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

    x, yc, z, t = keys[:, 0], keys[:, 1], keys[:, 2], keys[:, 3] / SECONDS_PER_YEAR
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


def resolve_boundary_z(z_name, sample_geometry):
    """Resolve a boundary name to ITS DEPTH FOR ONE SAMPLE.

    Ported from the old ogs_bvr_adapter.resolve_boundary_z (NPZ workflow) - same
    idea, new naming. sample_geometry is {interface_name: depth} for one sample,
    built from that sample's own geometry_rock_interface_* columns of X (see
    read_response_moving_boundary). Falls back to resolving '<Layer>_top' as the
    interface immediately above it, same convention as geometry.resolve_depth.

    Args:
        z_name          : e.g. 'Host_rock_bottom' or 'Host_rock_top'.
        sample_geometry : {interface_name: depth} for this one sample.

    Returns:
        float depth for this sample.
    """
    if z_name in sample_geometry:
        return float(sample_geometry[z_name])

    if z_name.endswith("_top"):
        layer_name = z_name[: -len("_top")]
        # the layer's top is the bottom of whichever interface sits just above it -
        # i.e. the next interface up (smallest depth greater than this layer's own
        # bottom), same ordering geometry.read_layers() uses for the nominal case.
        bottom_name = f"{layer_name}_bottom"
        if bottom_name in sample_geometry:
            own_bottom = sample_geometry[bottom_name]
            above = [z for name, z in sample_geometry.items()
                     if name.endswith("_bottom") and z > own_bottom]
            if above:
                return float(min(above))

    raise KeyError(
        f"Cannot resolve boundary '{z_name}' for this sample. "
        f"Available interfaces: {sorted(sample_geometry)}"
    )


def read_response_moving_boundary(h5file, output_qoi, z_interest, param_names, X,
                                  t_interest=None, flux_component=2):
    """Like read_response(), but for cases where geometry itself is sampled
    (e.g. Case2): each sample's mesh has its own z-nodes, so a single shared
    nearest-node lookup does not mean the same physical thing across samples -
    depth -400.01 m sits inside the host rock for one sample and inside the
    layer above it for another. See CONCEPT.md sec. on the moving-boundary
    problem, and QianChen_OGS/workflow_ogs/ogs_bvr_adapter.py
    (interpolate_geometry_varying_data), which this ports from NPZ to HDF5.

    Per sample: take just that sample's own (z, t) rows (identified by which
    rows are non-NaN in that sample's column - a ragged mesh, not a shared
    grid), linearly interpolate its z -> value curve at each time step, then
    evaluate at THAT SAMPLE'S OWN resolved boundary depth (from its own
    geometry_rock_interface_* columns of X, via resolve_boundary_z). Every
    sample's entry means the same physical thing - "at this layer's boundary,
    wherever this sample's boundary landed" - even though the raw z differs
    sample to sample.

    Args:
        z_interest  : list of boundary NAMES (e.g. 'Host_rock_top') - numeric
                      depths are not meaningful here, since the whole point is
                      that the depth is sample-dependent. Every entry must be
                      a name.
        param_names : column order of X, from read_design() - used to find
                      each sample's own geometry_rock_interface_* values.
        X           : (n_samples, n_params) design matrix from read_design(),
                      same file, same param_names order.

    Returns:
        (y, t_values) - same shape as read_response(): y is
        {boundary_name: array(n_samples, n_timesteps)}.
    """
    from scipy.interpolate import interp1d

    for z in z_interest:
        if not isinstance(z, str):
            raise ValueError(
                f"read_response_moving_boundary requires boundary NAMES, "
                f"not numeric depths (geometry is sampled - a fixed depth "
                f"is not one physical location across samples). Got: {z!r}"
            )

    results = h5file[RESPONSE_KEY]
    if output_qoi not in results:
        raise KeyError(
            f"QoI '{output_qoi}' not in the results. Available: {list(results.keys())}"
        )

    keys = results[output_qoi]["keys"][:]
    values = results[output_qoi]["values"][:]
    if values.ndim == 3:
        values = values[:, :, flux_component]

    x, yc, z, t = keys[:, 0], keys[:, 1], keys[:, 2], keys[:, 3] / SECONDS_PER_YEAR
    if not (np.allclose(x, 0.0) and np.allclose(yc, 0.0)):
        raise NotImplementedError(
            "Non-zero x/y found: this file is 2D/3D. "
            "read_response_moving_boundary() currently assumes a 1D column."
        )

    t_all = np.unique(t)
    t_keep = t_all if t_interest is None else np.array(
        [t_all[_nearest(t_all, tv)] for tv in np.atleast_1d(t_interest)]
    )
    n_samples = values.shape[1]

    geometry_prefix = "geometry_rock_interface_"
    geometry_cols = {
        name[len(geometry_prefix):]: i
        for i, name in enumerate(param_names) if name.startswith(geometry_prefix)
    }
    if not geometry_cols:
        raise ValueError(
            "No geometry_rock_interface_* columns found in param_names - "
            "this file's uncertain_parameters has no sampled geometry, so "
            "read_response() (nearest-node, shared depth) is what you want "
            "instead, not read_response_moving_boundary()."
        )

    y = {str(zname): np.full((n_samples, len(t_keep)), np.nan) for zname in z_interest}

    for i in range(n_samples):
        sample_geometry = {name: float(X[i, col]) for name, col in geometry_cols.items()}

        # this sample's own mesh: rows where its column has real (non-NaN) data
        has_data = ~np.isnan(values[:, i])
        z_sample = z[has_data]
        t_sample = t[has_data]
        v_sample = values[has_data, i]

        for t_target in t_keep:
            t_idx = np.flatnonzero(t_sample == t_target)
            if len(t_idx) < 2:
                continue  # need >=2 points on the z-axis to interpolate
            z_at_t = z_sample[t_idx]
            v_at_t = v_sample[t_idx]
            order = np.argsort(z_at_t)
            f_interp = interp1d(z_at_t[order], v_at_t[order], kind="linear",
                                fill_value="extrapolate")

            t_col = int(np.flatnonzero(t_keep == t_target)[0])
            for zname in z_interest:
                z_val_sample = resolve_boundary_z(zname, sample_geometry)
                y[str(zname)][i, t_col] = float(f_interp(z_val_sample))

    return y, t_keep


# --------------------------------------------------------------------------- #
# public API - same signature as the old NPZ loader
# --------------------------------------------------------------------------- #

def _filter_depths(y, z_range, z_min_variance, path):
    """Keep depths inside z_range that vary more than z_min_variance."""
    keys = list(y)
    if z_range is not None:
        top, bottom = z_range
        kept = []
        for k in keys:
            try:
                z = float(k)
            except (TypeError, ValueError):
                kept.append(k)      # symbolic boundary name: no window to apply
                continue
            if top is not None and z > top:
                continue
            if bottom is not None and z < bottom:
                continue
            kept.append(k)
        keys = kept
        if not keys:
            raise ValueError(
                f"No depth nodes fall inside z_interest.range {list(z_range)} "
                f"in {path.name}. Check the bounds - they are negative depths, "
                f"top first (e.g. [-400.01, -522.51])."
            )

    if z_min_variance is not None:
        varying = [k for k in keys if np.asarray(y[k]).var(axis=0).max() > z_min_variance]
        dropped = len(keys) - len(varying)
        if not varying:
            raise ValueError(
                f"Every depth in z_interest.range varies less than "
                f"min_variance={z_min_variance:g}, so none can be fitted. "
                f"Lower min_variance, widen the range, or pick a later "
                f"t_interest - the plume may not have arrived yet."
            )
        if dropped:
            print(f"  z_interest range: kept {len(varying)} depths, "
                  f"dropped {dropped} with variance <= {z_min_variance:g}")
        keys = varying

    return {k: y[k] for k in keys}


def load_and_extract_data(file_path, output_qoi, z_interest=None, t_interest=None,
                          transform_config=None, flux_component=2,
                          param_names=None, qoi_floor=1e-12,
                          z_range=None, z_min_variance=None, keep_keys=None):
    """Load an HDF5 file from the model box, formatted for BayesValidRox.

    Drop-in replacement for the old ogs_bvr_adapter.load_and_extract_data().

    Args:
        param_names: column order for X, from
            prepare_data.get_param_names_from_config(). Always pass it when the
            data feeds a surrogate, so the columns line up with the marginals of
            the input space (see read_design for why this matters).
        qoi_floor: values below this are numerical noise and are set to 0.
            None disables it. Skipped entirely for flux QoIs, which may
            legitimately be tiny or negative.
        z_range: (top, bottom) depth window to keep, used when z_interest is
            None. Either bound may be None for "no limit on that side".
        z_min_variance: drop depths varying less than this across the samples.
            A constant output cannot be fitted - BayesValidRox weights its
            leave-one-out error by that variance and divides by zero - so this
            is what makes "train on the whole column" safe.
        keep_keys: exact depth labels to keep, overriding z_range/z_min_variance.
            Pass the training set's surviving keys when loading validation data,
            so both end up with the same output groups.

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

    # z_interest made of NAMES (not floats) is how Experiment.z_interest signals
    # "this case samples its own geometry" (see Experiment.has_sampled_geometry) -
    # a fixed depth would not mean the same physical location across samples, so
    # each boundary must be resolved per-sample instead of via one shared
    # nearest-node lookup.
    z_list = list(np.atleast_1d(z_interest)) if z_interest is not None else []
    is_moving_boundary = bool(z_list) and all(isinstance(v, str) for v in z_list)

    print(f"Loading samples from: {path}")
    with h5py.File(path, "r") as f:
        X, param_names = read_design(f, param_names=param_names)
        if RESPONSE_KEY not in f:
            y, t_values = None, None
        elif is_moving_boundary:
            y, t_values = read_response_moving_boundary(
                f, output_qoi, z_interest, param_names, X,
                t_interest=t_interest, flux_component=flux_component
            )
        else:
            y, t_values = read_response(
                f, output_qoi, z_interest, t_interest, flux_component=flux_component
            )

    if y is not None:
        # Values below the floor are numerical noise, not physical signal.
        # Fluxes may legitimately be tiny/negative, so leave them alone.
        if qoi_floor is not None and "flux" not in output_qoi.lower():
            for key in y:
                y[key][y[key] < qoi_floor] = 0.0

        # Range mode: keep a depth window, then drop nodes that do not vary.
        # Runs AFTER the floor clamp, so a node the clamp flattens is judged on
        # the values the surrogate would actually be fitted to.
        if keep_keys is not None:
            missing = [k for k in keep_keys if k not in y]
            if missing:
                raise KeyError(
                    f"Depths kept for training are absent from {path.name}: "
                    f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
                )
            y = {k: y[k] for k in keep_keys}
        elif z_range is not None or z_min_variance is not None:
            y = _filter_depths(y, z_range, z_min_variance, path)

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
