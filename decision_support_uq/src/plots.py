"""
plots.py - Reusable plotting functions for OGS surrogate post-processing.

Functions:
    plot_scatter               – surrogate prediction vs OGS output scatter at a given time step
    plot_timeseries            – stratigraphic column + concentration time series with uncertainty bands
    plot_sobol_heatmap         – Sobol sensitivity index heatmap over time
    plot_distribution          – histogram of concentration across samples at a single (z, t) point
    plot_surrogate_uncertainty – surrogate mean ± std for a single input sample over time
    plot_uncertainty_calibration – observed vs nominal coverage of the error bars
"""

from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import seaborn as sns
import pandas as pd

# Shared house style; one file controls the look of every figure (see ogs.mplstyle)
_STYLE_PATH = Path(__file__).resolve().parent / "ogs.mplstyle"


# Default geological layer colours for the stratigraphic column
# Layer colours are no longer hard-coded per rock name: every case has its own
# vocabulary (Case1 has Aptian/Valanginian_Wealden, Case3_Crystalline has
# Zechstein/basement), so a fixed map cannot work. geometry.layer_colors()
# assigns colours by stratigraphic ORDER instead, read from the case's own
# rock_interface.yaml.
#
# This dict is kept only as a fallback for a layer we have no geometry for, and
# for callers that still pass an explicit layers_colors mapping.
LAYERS_COLORS = {}


def units_from_geometry(case_dir):
    """Build the {interface_name: depth} mapping plots expect, from a case folder.

    Replaces the old base_config['units'] block, which no longer exists: the
    stratigraphy now lives in output/{Case}/geometry/rock_interface.yaml.
    """
    from .geometry import read_interfaces
    return read_interfaces(case_dir)


def _units_of(base_config):
    """Get the interface mapping from whatever the caller passed.

    Accepts either the new shape ({'units': {...}} built by units_from_geometry,
    or a bare {interface: depth} dict) so plot functions keep one code path.
    """
    if base_config is None:
        raise ValueError(
            "No geometry provided. Pass base_config=units_from_geometry(case_dir) "
            "or a {interface_name: depth} mapping."
        )
    if 'units' in base_config:
        return base_config['units']
    return base_config


def _source_of(base_config):
    """Normalise the source description into {'type', 'start_loc', 'end_loc'}.

    The model config writes a point source as {'type': 'point', 'loc': -462.5},
    while the plotting code was written against {'start_loc', 'end_loc'}. Accept
    either, and return None when no source is given so a plot can simply skip
    drawing it rather than raising.
    """
    if not base_config:
        return None
    src = base_config.get('source') if isinstance(base_config, dict) else None
    if not src:
        return None

    start = src.get('start_loc', src.get('loc'))
    end = src.get('end_loc', src.get('loc', start))
    if start is None:
        return None
    return {'type': src.get('type', 'point'),
            'start_loc': float(start),
            'end_loc': float(end if end is not None else start)}


def _colors_for(base_config):
    """Colour per layer for this case, assigned by stratigraphic order.

    Derived from the interfaces the caller passed, so a case with rock names we
    have never seen still gets a sensible column. Falls back to LAYERS_COLORS
    for anything the geometry does not cover.
    """
    from .geometry import LAYER_PALETTE
    try:
        units = _units_of(base_config)
    except ValueError:
        return dict(LAYERS_COLORS)

    # deepest interfaces last -> colours run light (surface) to dark (depth)
    ordered = sorted(units.items(), key=lambda kv: kv[1], reverse=True)
    colors = dict(LAYERS_COLORS)
    for i, (name, _z) in enumerate(ordered):
        layer = name.replace("_bottom", "").replace("_top", "")
        colors.setdefault(layer, LAYER_PALETTE[i % len(LAYER_PALETTE)])
    return colors


def _reset_rcparams():
    """Apply the shared OGS house style so every figure looks consistent.

    Resets to matplotlib defaults first (so repeated calls are deterministic),
    then layers ogs.mplstyle on top. LaTeX stays off — it isn't installed on the
    server. If the style file is missing for any reason, plots still render with
    plain defaults rather than crashing.
    """
    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    if _STYLE_PATH.exists():
        try:
            plt.style.use(str(_STYLE_PATH))
        except Exception:
            pass
    matplotlib.rcParams['text.usetex'] = False


def _get_key(z):
    """Get string lookup key, trying float convert first for backward compatibility."""
    try:
        return str(float(z))
    except (ValueError, TypeError):
        return str(z)


def _get_tag(z):
    """Get a short clean string for filenames."""
    try:
        return f"{float(z):.1f}"
    except (ValueError, TypeError):
        return str(z)


def _display_name(z):
    """Human-readable label for a depth: numeric depths as '−225.0 m',
    symbolic boundary names with underscores replaced by spaces."""
    try:
        return f"{float(z):.1f} m"
    except (ValueError, TypeError):
        return str(z).replace("_", " ")


# The old aliases mapped a hard-coded host-rock name (Opalinus_Clay) onto the
# neighbouring layer's interface. Every case now names its repository layer
# Host_rock, and the interfaces are read from the case's rock_interface.yaml, so
# the only aliases still worth keeping are the lower-case spellings.
_BOUNDARY_ALIASES = {
    'host_rock_top':    'Host_rock_top',
    'host_rock_bottom': 'Host_rock_bottom',
}


def _resolve_sampled_key(z_key, sampled_units):
    """Return the key in sampled_units that corresponds to z_key, or None."""
    if sampled_units is None:
        return None
    if z_key in sampled_units:
        return z_key
    alias = _BOUNDARY_ALIASES.get(z_key)
    if alias and alias in sampled_units:
        return alias
    return None


def _draw_boundary_marker(ax, z, base_config, sampled_units=None):
    """Draw the boundary marker on a stratigraphy axis.

    Fixed depth or unsampled boundary: one dashed line at the nominal depth.
    Sampled boundary (varying geometry): hatched band over the sampled range
    protruding slightly beyond the column width, plus a dashed nominal line.
    Returns the resolved numeric depth (for ConnectionPatch callers).
    """
    z_nom = _get_numeric_depth(z, base_config)
    if z_nom is None:
        return z_nom

    ax.axhline(z_nom, color='black', linestyle='--', linewidth=1.2, alpha=0.6)

    sampled_key = _resolve_sampled_key(str(z), sampled_units)
    if sampled_key is not None:
        z_vals = np.asarray(sampled_units[sampled_key], dtype=float)
        z_lo, z_hi = float(z_vals.min()), float(z_vals.max())
        if abs(z_hi - z_lo) > 0.5:
            ax.fill_betweenx([z_lo, z_hi], -1, 1,
                             facecolor='none', edgecolor='dimgrey',
                             hatch='////', linewidth=0.0,
                             alpha=1.0, label='boundary range',
                             zorder=4)

    return z_nom


def _get_numeric_depth(z, base_config):
    """
    Try to convert z to a float. If it's a string, look up its depth in base_config['units'].
    If it ends with '_top' but is not explicitly in units, resolve it as the bottom of the layer above it.
    """
    try:
        return float(z)
    except (ValueError, TypeError):
        pass
    
    if base_config is not None and 'units' in base_config:
        units = _units_of(base_config)
        z_str = str(z)
        if z_str in units:
            return float(units[z_str])
        
        if z_str.endswith('_top'):
            pure_name = z_str[:-4]
            bot_name = pure_name + "_bottom"
            if bot_name in units:
                bot_val = float(units[bot_name])
                depth_vals = sorted([float(v) for v in units.values()], reverse=True)
                larger_vals = [v for v in depth_vals if v > bot_val]
                if larger_vals:
                    return min(larger_vals)
    return None


def plot_scatter(valid_y, y_pred, val_metrics, output_qoi, n_init, output_dir,
                 t_values_array=None, scatter_t=None):
    """
    Scatter plot of surrogate prediction vs OGS output at a single time step.

    Args:
        valid_y        : dict keyed by str(z) — OGS validation outputs, shape (n_val, n_t)
        y_pred         : dict keyed by str(z) — surrogate predictions, shape (n_val, n_t)
        val_metrics    : dict returned by validation.validation_error()
        output_qoi     : str, e.g. 'I-129'
        n_init         : int, number of training points (used in filename)
        output_dir     : Path, directory where PNG is saved
        t_values_array : 1D array of time values (years); used to resolve scatter_t
        scatter_t      : float time value to plot (e.g. 1000000.0); None = last time step

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
    import numpy as _np

    if scatter_t is not None and t_values_array is not None:
        time_idx = int(_np.argmin(_np.abs(t_values_array - scatter_t)))
        t_actual = t_values_array[time_idx]
        t_label  = f"{t_actual:.6g}"
        fname_t  = f"_t{t_actual:.6g}"
    else:
        time_idx = -1
        t_label  = 'last' if t_values_array is None else f"{t_values_array[-1]:.6g}"
        fname_t  = ""

    saved = []
    for key in y_pred:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(valid_y[key][:, time_idx], y_pred[key][:, time_idx],
                   alpha=0.6, edgecolors='k', linewidths=0.4)
        v_min = min(valid_y[key][:, time_idx].min(), y_pred[key][:, time_idx].min())
        v_max = max(valid_y[key][:, time_idx].max(), y_pred[key][:, time_idx].max())
        ax.plot([v_min, v_max], [v_min, v_max], color='red', linestyle='--', label='1:1 line')
        r2_t  = val_metrics['r2'][key][time_idx]
        mse_t = val_metrics['mse'][key][time_idx]
        ax.set_xlabel("OGS output")
        ax.set_ylabel("Surrogate prediction")
        ax.set_title(f"Scatter at t={t_label} yr  |  z={key}  |  R²={r2_t:.3f}  MSE={mse_t:.2e}")
        ax.legend()
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax.yaxis.set_major_locator(plt.MaxNLocator(6))
        ax.ticklabel_format(axis='both', style='sci', scilimits=(0, 0))
        plt.tight_layout()
        path = output_dir / f"scatter_{output_qoi}_z{key}{fname_t}.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
    return saved


def plot_timeseries(valid_y, y_pred, t_values_array, base_config, z_interest,
                    output_qoi, n_init, output_dir, layers_colors=None, t_start=None,
                    qoi_unit="mol/L", sampled_units=None):
    """
    Stratigraphic column + concentration time series with uncertainty bands.

    When valid_y is provided (load_validation path): plots both OGS reference
    and surrogate bands so they can be compared directly.
    When valid_y is None (forward_uq path): plots surrogate band only — the
    function still works, just without an OGS reference line.

    Args:
        valid_y        : dict keyed by str(z) — OGS validation outputs, shape (n_val, n_t);
                         pass None to plot surrogate-only (forward UQ mode)
        y_pred         : dict keyed by str(z) — surrogate predictions, shape (n_val, n_t)
        t_values_array : 1D array of time values
        base_config    : dict loaded from config_python_bc.yaml (needs 'units' and 'source' keys)
        z_interest     : list of float depths to plot
        output_qoi     : str, e.g. 'I-129'
        n_init         : int, number of training points (used in filename)
        output_dir     : Path, directory where PNG is saved
        layers_colors  : dict mapping layer name to colour (defaults to LAYERS_COLORS)
        t_start        : float or None — if given, x-axis starts at this time value
                         (early zero-concentration steps are not plotted)

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
    if layers_colors is None:
        layers_colors = _colors_for(base_config)
    source = _source_of(base_config)
    saved = []

    # apply t_start clip to the time axis and all output arrays
    t_arr = np.asarray(t_values_array)
    if t_start is not None:
        t_mask = t_arr >= t_start
        t_arr  = t_arr[t_mask]
    else:
        t_mask = np.ones(len(t_arr), dtype=bool)

    for z in z_interest:
        key = _get_key(z)
        if key not in y_pred:
            print(f"  plot_timeseries: skipping z={z} — key not in y_pred.")
            continue

        median_surr = np.median(y_pred[key][:, t_mask], axis=0)
        p05_surr    = np.percentile(y_pred[key][:, t_mask], 5,  axis=0)
        p95_surr    = np.percentile(y_pred[key][:, t_mask], 95, axis=0)

        # OGS reference lines are optional — not available after forward_uq()
        has_reference = valid_y is not None and key in valid_y
        if has_reference:
            median_ogs = np.median(valid_y[key][:, t_mask], axis=0)
            p05_ogs    = np.percentile(valid_y[key][:, t_mask], 5,  axis=0)
            p95_ogs    = np.percentile(valid_y[key][:, t_mask], 95, axis=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10),
                                        gridspec_kw={'width_ratios': [1, 3]})

        # Left: stratigraphic column
        units_sorted    = sorted(_units_of(base_config).items(), key=lambda x: x[1], reverse=True)
        unit_names_list = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
        unit_z_list     = [u[1] for u in units_sorted]

        for i in range(len(unit_z_list) - 1):
            name  = unit_names_list[i + 1]
            color = layers_colors.get(name, 'grey')
            z_top, z_bot = unit_z_list[i], unit_z_list[i + 1]
            ax1.fill_betweenx([z_top, z_bot], x1=-1, x2=1,  
                              color=color, alpha=0.6, edgecolor='black')
            if abs(z_top - z_bot) > 15:
                ax1.text(0, (z_top + z_bot) / 2, name,
                         ha='center', va='center', fontsize=9, alpha=0.8)

        if source and source['type'] == 'line' and source['start_loc'] != source['end_loc']:
            ax1.fill_betweenx([source['start_loc'], source['end_loc']], -1, 1,
                              color='red', alpha=0.4, zorder=5, label='Source')
        elif source and source['type'] in ('line', 'point'):
            ax1.plot([-1, 1], [source['start_loc'], source['start_loc']],
                     color='red', linestyle='--', linewidth=2, alpha=0.8,
                     zorder=5, label='Source')

        ax1.set_xlim(-1.5, 1.5)   # must be set before _draw_boundary_marker reads xlim
        ax1.set_xticks([])
        # Draw hatched bands for ALL sampled boundaries so the stratigraphy
        # context is complete regardless of which depth is being time-plotted.
        # Use the raw sampled_units keys (they are config keys and resolve via
        # _get_numeric_depth); then draw the current depth's marker last so its
        # dashed line is always on top.
        if sampled_units:
            for su_key in sampled_units:
                _draw_boundary_marker(ax1, su_key, base_config, sampled_units)
        z_num = _draw_boundary_marker(ax1, z, base_config, sampled_units)
        ax1.set_ylabel("Depth [m]")
        ax1.set_title("Stratigraphy")
        handles, labels = ax1.get_legend_handles_labels()
        seen = {}
        for h, l in zip(handles, labels):
            seen.setdefault(l, h)
        if seen:
            ax1.legend(seen.values(), seen.keys(),
                       loc='upper center', bbox_to_anchor=(0.5, -0.04),
                       fontsize=8, frameon=True)

        # Right: time series
        t_yrs = t_arr
        if has_reference:
            ax2.plot(t_yrs, median_ogs, color='blue', lw=2, linestyle='--', label='OGS median')
            ax2.fill_between(t_yrs, p05_ogs, p95_ogs,
                             color='lightblue', alpha=0.5, label='OGS [5%–95%]')
            ax2.plot(t_yrs, p05_ogs, color='blue', lw=0.8, linestyle='--', alpha=0.6)
            ax2.plot(t_yrs, p95_ogs, color='blue', lw=0.8, linestyle='--', alpha=0.6)
        ax2.plot(t_yrs, median_surr, color='green', lw=2, linestyle='-', label='Surrogate median')
        ax2.fill_between(t_yrs, p05_surr, p95_surr,
                         color='lightgreen', alpha=0.5, label='Surrogate [5%–95%]')
        ax2.set_xlabel("Time [years]")

        if output_qoi == "I-129":
            ax2.set_ylabel(f"Concentration ({qoi_unit})")
        else:
            ax2.set_ylabel(f"Flux ({qoi_unit})")

        ax2.set_title(f"location: {_display_name(z)}", fontsize=13)
        ax2.legend(loc='upper left', fontsize=11)
        ax2.set_xticks(np.arange(0, t_yrs.max() + 1e5, 1e5))
        ax2.grid(True, alpha=0.3)

        if output_qoi == "I-129":
            fig.suptitle(f"{output_qoi} concentration", fontsize=16, y=0.98)
        else:
            fig.suptitle(f"{output_qoi} ", fontsize=16, y=0.98)

        plt.tight_layout(w_pad=2.0, rect=[0, 0, 1, 0.97])
        plt.subplots_adjust(wspace=0.35)

        path = output_dir / f"timeseries_{output_qoi}_z{key}.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
    return saved


def plot_timeseries_grid(valid_y, y_pred, t_values_array, base_config, z_interest,
                         output_qoi, n_init, output_dir, layers_colors=None, t_start=None,
                         qoi_unit="mol/L", sampled_units=None):
    """
    Single figure with the stratigraphic column on the left and one time-series
    panel per depth stacked as a column on the right.

    Args:
        valid_y        : dict keyed by str(z) — OGS validation outputs, shape (n_val, n_t);
                         pass None for surrogate-only (forward UQ) mode
        y_pred         : dict keyed by str(z) — surrogate predictions, shape (n_val, n_t)
        t_values_array : 1D array of time values
        base_config    : dict loaded from config_python_bc.yaml
        z_interest     : list of float depths to plot (top to bottom order recommended)
        output_qoi     : str, e.g. 'I-129'
        n_init         : int, number of training points (used in filename)
        output_dir     : Path, directory where PNG is saved
        layers_colors  : dict mapping layer name to colour (defaults to LAYERS_COLORS)
        t_start        : float or None — if given, x-axis starts at this time value

    Returns:
        list of Path: saved file paths (single element)
    """
    _reset_rcparams()
    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    source = _source_of(base_config)

    t_arr = np.asarray(t_values_array)
    if t_start is not None:
        t_mask = t_arr >= t_start
        t_arr  = t_arr[t_mask]
    else:
        t_mask = np.ones(len(t_arr), dtype=bool)

    # filter to depths that are actually in y_pred
    z_available = [z for z in z_interest if _get_key(z) in y_pred]
    if not z_available:
        print("  plot_timeseries_grid: none of z_interest found in y_pred — skipping.")
        return []

    n_depths = len(z_available)
    fig_height = max(4 * n_depths, 8)

    # One shared stratigraphy column on the left spanning all rows,
    # individual time-series axes stacked on the right.
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(16, fig_height))
    gs  = GridSpec(n_depths, 2, figure=fig,
                   width_ratios=[1, 3], wspace=0.35, hspace=0.25)

    ax_strat = fig.add_subplot(gs[:, 0])   # spans all rows

    # ── Left: single stratigraphic column with one marker per depth ──────────
    units_sorted    = sorted(_units_of(base_config).items(), key=lambda x: x[1], reverse=True)
    unit_names_list = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z_list     = [u[1] for u in units_sorted]

    for i in range(len(unit_z_list) - 1):
        name  = unit_names_list[i + 1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z_list[i], unit_z_list[i + 1]
        ax_strat.fill_betweenx([z_top, z_bot], x1=-1, x2=1,
                               color=color, alpha=0.6, edgecolor='black')
        if abs(z_top - z_bot) > 15:
            ax_strat.text(0, (z_top + z_bot) / 2, name,
                          ha='center', va='center', fontsize=8, alpha=0.8)

    if source and source['type'] == 'line' and source['start_loc'] != source['end_loc']:
        ax_strat.fill_betweenx([source['start_loc'], source['end_loc']], -1, 1,
                               color='red', alpha=0.4, zorder=5, label='Source')
    elif source and source['type'] in ('line', 'point'):
        ax_strat.plot([-1, 1], [source['start_loc'], source['start_loc']],
                      color='red', linestyle='--', linewidth=2, alpha=0.8,
                      zorder=5, label='Source')

    ax_strat.set_xlim(-1.5, 1.5)   # must be set before _draw_boundary_marker reads xlim
    ax_strat.set_xticks([])
    for z in z_available:
        _draw_boundary_marker(ax_strat, z, base_config, sampled_units)
    ax_strat.set_ylabel("Depth [m]")
    ax_strat.set_title("Stratigraphy")
    handles, labels = ax_strat.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    if seen:
        ax_strat.legend(seen.values(), seen.keys(),
                        loc='upper center', bbox_to_anchor=(0.5, -0.04),
                        fontsize=8, frameon=True)

    # ── Right: one time-series panel per depth ───────────────────────────────
    ts_axes = [fig.add_subplot(gs[row, 1]) for row in range(n_depths)]

    for row, z in enumerate(z_available):
        ax_ts = ts_axes[row]
        key   = _get_key(z)

        median_surr = np.median(y_pred[key][:, t_mask], axis=0)
        p05_surr    = np.percentile(y_pred[key][:, t_mask], 5,  axis=0)
        p95_surr    = np.percentile(y_pred[key][:, t_mask], 95, axis=0)

        has_reference = valid_y is not None and key in valid_y
        if has_reference:
            median_ogs = np.median(valid_y[key][:, t_mask], axis=0)
            p05_ogs    = np.percentile(valid_y[key][:, t_mask], 5,  axis=0)
            p95_ogs    = np.percentile(valid_y[key][:, t_mask], 95, axis=0)
            ax_ts.plot(t_arr, median_ogs, color='blue', lw=2, linestyle='--', label='OGS median')
            ax_ts.fill_between(t_arr, p05_ogs, p95_ogs,
                               color='lightblue', alpha=0.5, label='OGS [5%–95%]')
            ax_ts.plot(t_arr, p05_ogs, color='blue', lw=0.8, linestyle='--', alpha=0.6)
            ax_ts.plot(t_arr, p95_ogs, color='blue', lw=0.8, linestyle='--', alpha=0.6)

        ax_ts.plot(t_arr, median_surr, color='green', lw=2, linestyle='-', label='Surrogate median')
        ax_ts.fill_between(t_arr, p05_surr, p95_surr,
                           color='lightgreen', alpha=0.5, label='Surrogate [5%–95%]')

        if output_qoi == "I-129":
            ax_ts.set_ylabel(f"Concentration ({qoi_unit})")
        else:
            ax_ts.set_ylabel(f"Flux ({qoi_unit})")

        ax_ts.set_title(f"location: {_display_name(z)}")
        ax_ts.legend(loc='upper left', fontsize=9)
        ax_ts.set_xticks(np.arange(0, t_arr.max() + 1e5, 1e5))
        ax_ts.grid(True, alpha=0.3)

        if row == n_depths - 1:
            ax_ts.set_xlabel("Time [years]")
        else:
            ax_ts.set_xticklabels([])

        z_num = _get_numeric_depth(z, base_config)

    z_tag = "_".join(_get_tag(z) for z in z_available)
    if output_qoi == "I-129":
        fig.suptitle(f"{output_qoi} concentration", fontsize=16, y=0.98)
    else:
        fig.suptitle(f"{output_qoi} ", fontsize=16, y=0.98)
    plt.tight_layout(w_pad=2.0, rect=[0, 0, 1, 0.97])
    plt.subplots_adjust(wspace=0.35, hspace=0.25)

    path = output_dir / f"timeseries_grid_{output_qoi}_z{z_tag}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return [path]


def plot_sobol_heatmap(indices, z_interest, output_qoi, n_init, output_dir,
                       index_types=('ST', 'S1'), min_sensitivity=0.1, t_start=None):
    """
    Sobol sensitivity index heatmap over time for each depth in z_interest.

    Args:
        indices         : dict returned by Sobol.calc_indices(), keyed by str(z)
        z_interest      : list of float depths to plot
        output_qoi      : str, e.g. 'I-129'
        n_init          : int, number of training points (used in filename)
        output_dir      : Path, directory where PNG is saved
        index_types     : tuple of index types to plot, e.g. ('ST', 'S1')
        min_sensitivity : float, parameters with max index below this are dropped
        t_start         : float or None — if given, time steps (columns) before this
                          value are dropped from the heatmap

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
    saved = []

    for z in z_interest:
        key = _get_key(z)
        if key not in indices:
            print(f"  plot_sobol_heatmap: skipping z={z} — key not in indices.")
            continue

        for idx_type in index_types:
            if idx_type not in indices[key]:
                continue

            df_dict = {
                param: values.flatten()
                for param, values in indices[key][idx_type].items()
            }
            df      = pd.DataFrame(df_dict).T
            df_filt = df.dropna(how='all').fillna(0).clip(lower=0)
            df_filt = df_filt[df_filt.max(axis=1) > min_sensitivity]

            # drop early time-step columns if t_start is set
            if t_start is not None and len(df_filt.columns) > 0:
                try:
                    col_vals = pd.to_numeric(df_filt.columns, errors='coerce')
                    keep_cols = col_vals >= t_start
                    if keep_cols.any():
                        df_filt = df_filt.loc[:, keep_cols]
                except Exception:
                    pass  # column labels aren't numeric — skip filtering silently

            fig, ax = plt.subplots(figsize=(14, max(6, len(df_filt) * 0.5 + 2)))
            sns.heatmap(df_filt, cmap='magma', ax=ax,
                        cbar_kws={'label': f'Sobol {idx_type} index'},
                        linewidths=0.1, linecolor='grey')
            try:
                z_label = f"z={float(z):.1f} m"
            except ValueError:
                z_label = f"location: {z}"
            ax.set_title(f'Temporal evolution of {idx_type} Sobol indices  [{z_label}]', fontsize=14)
            ax.set_xlabel('Time step')
            ax.set_ylabel('Input parameter')

            # show every Nth x-tick so labels don't crowd each other
            n_cols = len(df_filt.columns)
            step = max(1, n_cols // 10)
            ax.set_xticks(np.arange(0, n_cols, step) + 0.5)
            ax.set_xticklabels(df_filt.columns[::step], rotation=45, ha='right', fontsize=9)

            plt.tight_layout()

            path = output_dir / f"sobol_{idx_type}_{output_qoi}_z{key}.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            saved.append(path)

            # Print top-5 parameters by time-averaged index
            means = df_filt.mean(axis=1).sort_values(ascending=False)
            top_n = min(5, len(means))
            print(f"\n  Top {top_n} parameters ({idx_type}, {z_label}, time-averaged):")
            for rank, (param, val) in enumerate(means.iloc[:top_n].items(), 1):
                print(f"    {rank}. {param:<30s}  {val:.4f}")

    return saved


def plot_distribution(valid_y, y_pred, t_values_array, z, t, output_qoi, n_init, output_dir,
                      qoi_unit="mol/L"):
    """
    Histogram grid comparing OGS output and surrogate predictions.

    When z and/or t are lists the function builds a subplot grid with one panel
    per (z, t) combination: rows = depths, columns = time steps.  Scalar inputs
    are promoted to one-element lists so the same code path is always used.

    Args:
        valid_y        : dict keyed by str(z) — OGS validation outputs, shape (n_val, n_t)
        y_pred         : dict keyed by str(z) — surrogate predictions, shape (n_val, n_t)
        t_values_array : 1D array of time values
        z              : float or list of float — depth(s) of interest
        t              : float or list of float — time(s) of interest (years)
        output_qoi     : str, e.g. 'I-129'
        n_init         : int, number of training points (used in filename)
        output_dir     : Path, directory where PNG is saved

    Returns:
        Path: saved file path, or None if no valid (z, t) panels were found
    """
    _reset_rcparams()

    z_list = [z] if not isinstance(z, (list, tuple, np.ndarray)) else list(z)
    t_list = [t] if not isinstance(t, (list, tuple, np.ndarray)) else list(t)

    n_rows = len(z_list)
    n_cols = len(t_list)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5 * n_cols, 4 * n_rows),
                             squeeze=False)

    any_panel = False
    for ri, z_val in enumerate(z_list):
        key = _get_key(z_val)
        if key not in y_pred:
            print(f"  plot_distribution: skipping z={z_val} — key not in y_pred.")
            for ci in range(n_cols):
                axes[ri][ci].set_visible(False)
            continue
        for ci, t_val in enumerate(t_list):
            t_idx    = int(np.argmin(np.abs(t_values_array - t_val)))
            t_actual = t_values_array[t_idx]
            ax = axes[ri][ci]
            if valid_y is not None and key in valid_y:
                ax.hist(valid_y[key][:, t_idx], bins=30, alpha=0.6, color='blue',
                        label='OGS output', density=True)
            ax.hist(y_pred[key][:, t_idx], bins=30, alpha=0.6, color='steelblue',
                    label='Surrogate prediction', density=True)
            ax.set_xlim(left=0)
            ax.xaxis.set_major_locator(plt.MaxNLocator(6))
            ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
            ax.set_xlabel(f"Concentration ({qoi_unit})")
            ax.set_ylabel("Density")
            try:
                z_label = f"z = {float(z_val):.1f} m"
            except ValueError:
                z_label = f"location: {z_val}"
            ax.set_title(f"{z_label},  t = {t_actual:.0f} yr")
            ax.legend(fontsize=7)
            any_panel = True

    if not any_panel:
        plt.close(fig)
        return None

    fig.suptitle(f"Distribution — {output_qoi}", fontsize=12)
    plt.tight_layout()

    # build a compact filename that lists all z and t values
    z_tag = "_".join(_get_tag(zv) for zv in z_list)
    t_tag = "_".join(str(int(tv)) for tv in t_list)
    path = output_dir / f"distribution_{output_qoi}_z{z_tag}_t{t_tag}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_depth_profile(valid_y, y_pred, t_values_array, base_config, z_interest,
                       output_qoi, n_init, output_dir, t=None,
                       layers_colors=None, t_start=None, qoi_unit="mol/L"):
    """
    Concentration vs depth at a fixed time — the inverse of plot_timeseries.

    For each requested time point, plots surrogate mean ± 1σ and (if available)
    OGS mean ± 1σ as horizontal error bars, with the geological column overlaid
    on the background so the reader can see which layer each depth sits in.

    Args:
        valid_y        : dict keyed by str(z) — OGS outputs, shape (n_val, n_t);
                         pass None for surrogate-only (forward UQ) mode
        y_pred         : dict keyed by str(z) — surrogate predictions, shape (n_val, n_t)
        t_values_array : 1D array of time values (years)
        base_config    : dict loaded from config_python_bc.yaml
        z_interest     : list of float depths — must be a subset of the trained depths
        output_qoi     : str, e.g. 'I-129'
        n_init         : int, number of training points (used in filename)
        output_dir     : Path, directory where PNG is saved
        t              : float, list of float, or None — time(s) to plot;
                         None = last time step; a list produces one file per time
        layers_colors  : dict mapping layer name → colour (defaults to LAYERS_COLORS)
        t_start        : float or None — passed for consistency; not used here because
                         the plot is already at a fixed t (not a time range)

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    t_arr = np.asarray(t_values_array)

    # normalise t argument to a list of floats
    if t is None:
        t_list = [t_arr[-1]]
    elif np.isscalar(t):
        t_list = [float(t)]
    else:
        t_list = [float(v) for v in t]

    # filter to depths that are in y_pred, sorted shallowest → deepest (most negative last)
    z_available = [z for z in z_interest if _get_key(z) in y_pred]
    z_available = sorted(
        z_available,
        key=lambda z: _get_numeric_depth(z, base_config) or 0.0,
        reverse=True   # shallowest (least negative) at top of plot
    )
    if not z_available:
        print("  plot_depth_profile: none of z_interest found in y_pred — skipping.")
        return []

    saved = []
    for t_val in t_list:
        t_idx    = int(np.argmin(np.abs(t_arr - t_val)))
        t_actual = t_arr[t_idx]

        stats = _depth_profile_stats(valid_y, y_pred, z_available, t_idx, base_config)

        # zoom out x-axis by 50% beyond this frame's data maximum
        x_max = max(stats['p95_surr'].max(),
                    stats['p95_ogs'].max() if stats['has_reference'] else 0)

        fig, ax = plt.subplots(figsize=(8, 10))
        _draw_depth_profile_frame(
            ax, stats, base_config, z_available, output_qoi, qoi_unit,
            t_actual, x_lim=(0, x_max * 1.5), layers_colors=layers_colors,
        )
        plt.tight_layout()

        path = output_dir / f"depth_profile_{output_qoi}_t{int(t_actual)}.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
        print(f"  plot_depth_profile: saved {path.name}")

    return saved


def _depth_profile_stats(valid_y, y_pred, z_available, t_idx, base_config):
    """Median / 5% / 95% across samples for every depth at a single time index.

    Returns a dict with depths + surrogate bands and (if available) OGS bands.
    Used by both plot_depth_profile and the animated GIF so they stay identical.
    """
    depths      = np.array([_get_numeric_depth(z, base_config) or 0.0 for z in z_available], dtype=float)
    median_surr = np.array([np.median(y_pred[_get_key(z)][:, t_idx]) for z in z_available])
    p05_surr    = np.array([np.percentile(y_pred[_get_key(z)][:, t_idx], 5)  for z in z_available])
    p95_surr    = np.array([np.percentile(y_pred[_get_key(z)][:, t_idx], 95) for z in z_available])

    has_reference = valid_y is not None and all(_get_key(z) in valid_y for z in z_available)
    median_ogs = p05_ogs = p95_ogs = None
    if has_reference:
        median_ogs = np.array([np.median(valid_y[_get_key(z)][:, t_idx]) for z in z_available])
        p05_ogs    = np.array([np.percentile(valid_y[_get_key(z)][:, t_idx], 5)  for z in z_available])
        p95_ogs    = np.array([np.percentile(valid_y[_get_key(z)][:, t_idx], 95) for z in z_available])

    return {
        'depths': depths,
        'median_surr': median_surr, 'p05_surr': p05_surr, 'p95_surr': p95_surr,
        'has_reference': has_reference,
        'median_ogs': median_ogs, 'p05_ogs': p05_ogs, 'p95_ogs': p95_ogs,
    }


def _draw_depth_profile_frame(ax, stats, base_config, z_available,
                              output_qoi, qoi_unit, t_actual, x_lim,
                              layers_colors):
    """Draw one depth-profile frame onto ax. Shared by the static plot and GIF.

    stats : dict from _depth_profile_stats()
    x_lim : (left, right) tuple — fixed so frames don't jump in a GIF
    """
    depths = stats['depths']
    source = _source_of(base_config)
    units_sorted    = sorted(_units_of(base_config).items(), key=lambda x: x[1], reverse=True)
    unit_names_list = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z_list     = [u[1] for u in units_sorted]

    # geological layer background
    for i in range(len(unit_z_list) - 1):
        name  = unit_names_list[i + 1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z_list[i], unit_z_list[i + 1]
        ax.axhspan(z_bot, z_top, color=color, alpha=0.25, linewidth=0)
        if abs(z_top - z_bot) > 15:
            # x=0.98 in axes-fraction coords so the label always sits at the right edge
            # regardless of when the data limits are finalised
            ax.text(0.98, (z_top + z_bot) / 2, name,
                    ha='right', va='center', fontsize=9, color='black', alpha=0.85,
                    transform=ax.get_yaxis_transform())

    # source zone indicator
    if source and source['type'] in ('line', 'point'):
        ax.axhspan(source['end_loc'], source['start_loc'],
                   color='red', alpha=0.25, linewidth=0, label='_nolegend_')
        for spine_y in (source['start_loc'], source['end_loc']):
            ax.axhline(spine_y, color='red', linewidth=1.2, linestyle='--', alpha=0.7)
        ax.annotate('Source zone',
                    xy=(0.02, (source['start_loc'] + source['end_loc']) / 2),
                    xycoords=('axes fraction', 'data'),
                    fontsize=8, color='red', va='center', fontstyle='italic')

    # depth marker lines for sampled depths
    for z in z_available:
            z_num = _get_numeric_depth(z, base_config)
            if z_num is not None:
                ax.axhline(z_num, color='grey', linewidth=0.4, linestyle=':', alpha=0.5)

    # OGS reference band — orange solid fill + median line
    if stats['has_reference']:
        ax.fill_betweenx(depths, stats['p05_ogs'], stats['p95_ogs'],
                         color='darkorange', alpha=0.35, zorder=2)
        ax.plot(stats['median_ogs'], depths,
                'o-', color='darkorange', lw=2, alpha=0.9,
                label='OGS median [5%–95%]', zorder=4)

    # surrogate band — purple solid fill + median line
    ax.fill_betweenx(depths, stats['p05_surr'], stats['p95_surr'],
                     color='purple', alpha=0.30, zorder=2)
    ax.plot(stats['median_surr'], depths,
            's--', color='purple', lw=2, alpha=0.9,
            label='Surrogate median [5%–95%]', zorder=5)

    ax.set_xlim(x_lim)
    ax.set_xlabel(f"{output_qoi} Concentration ({qoi_unit})")
    ax.set_ylabel("Depth [m]")
    ax.set_title(f"Depth profile at t = {t_actual:.3g} yr  ({output_qoi})")
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)


def plot_depth_profile_gif(valid_y, y_pred, t_values_array, base_config, z_interest,
                           output_qoi, n_init, output_dir, t=None,
                           layers_colors=None, qoi_unit="mol/L",
                           n_interp=8, fps=15, t_start=None):
    """
    Animated depth profile: the plume evolving over time as a smooth GIF.

    Same visual style as plot_depth_profile. Consecutive requested time steps
    are linearly interpolated (n_interp blended frames between each pair) so the
    plume morphs smoothly rather than jumping. Axis limits are held fixed across
    all frames.

    Args:
        t         : list of float, or None — time steps (years) to animate through;
                    None = all available time steps. Frames are drawn in the given
                    order, so pass an increasing list (e.g. profile_t).
        n_interp  : int — interpolation frames inserted between each pair of time
                    steps. Higher = smoother but slower / longer GIF.
        fps       : int — playback frames per second. ~15 = medium speed.
        t_start   : float or None — drop time steps before this value (used when
                    t is None to skip early all-zero steps).

    Returns:
        list of Path: [gif_path] (single element), or [] if nothing to animate.
    """
    _reset_rcparams()
    from matplotlib.animation import FuncAnimation, PillowWriter

    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    t_arr = np.asarray(t_values_array)

    # resolve the list of key time steps to animate through
    if t is None:
        key_times = list(t_arr)
        if t_start is not None:
            key_times = [tv for tv in key_times if tv >= t_start]
    elif np.isscalar(t):
        key_times = [float(t)]
    else:
        key_times = [float(v) for v in t]

    if len(key_times) < 2:
        print("  plot_depth_profile_gif: need at least 2 time steps to animate — skipping.")
        return []

    z_available = [z for z in z_interest if _get_key(z) in y_pred]
    z_available = sorted(
        z_available,
        key=lambda z: _get_numeric_depth(z, base_config) or 0.0,
        reverse=True
    )
    if not z_available:
        print("  plot_depth_profile_gif: none of z_interest found in y_pred — skipping.")
        return []

    # snap each requested time to the nearest available index, then compute stats
    key_idx   = [int(np.argmin(np.abs(t_arr - tv))) for tv in key_times]
    key_stats = [_depth_profile_stats(valid_y, y_pred, z_available, ti, base_config) for ti in key_idx]
    key_tact  = [float(t_arr[ti]) for ti in key_idx]

    # global x limit so the axis never jumps between frames
    x_max = 0.0
    for s in key_stats:
        x_max = max(x_max, s['p95_surr'].max())
        if s['has_reference']:
            x_max = max(x_max, s['p95_ogs'].max())
    x_lim = (0, x_max * 1.5)

    # build the full interpolated frame list: between each consecutive key pair
    # we blend stats and the displayed time by a fraction f in [0, 1)
    def _blend(a, b, f):
        out = {'depths': a['depths'], 'has_reference': a['has_reference'] and b['has_reference']}
        for k in ('median_surr', 'p05_surr', 'p95_surr'):
            out[k] = (1 - f) * a[k] + f * b[k]
        if out['has_reference']:
            for k in ('median_ogs', 'p05_ogs', 'p95_ogs'):
                out[k] = (1 - f) * a[k] + f * b[k]
        else:
            out['median_ogs'] = out['p05_ogs'] = out['p95_ogs'] = None
        return out

    frames = []   # list of (stats, t_actual)
    for i in range(len(key_stats) - 1):
        for j in range(n_interp):
            f = j / n_interp
            frames.append((_blend(key_stats[i], key_stats[i + 1], f),
                           (1 - f) * key_tact[i] + f * key_tact[i + 1]))
    frames.append((key_stats[-1], key_tact[-1]))   # final exact key frame

    fig, ax = plt.subplots(figsize=(8, 10))

    def _render(frame):
        ax.clear()
        stats, t_actual = frame
        _draw_depth_profile_frame(
            ax, stats, base_config, z_available, output_qoi, qoi_unit,
            t_actual, x_lim=x_lim, layers_colors=layers_colors,
        )
        return ax.get_children()

    anim = FuncAnimation(fig, _render, frames=frames, blit=False)

    t_tag = f"{int(key_tact[0])}_{int(key_tact[-1])}"
    path  = output_dir / f"depth_profile_anim_{output_qoi}_t{t_tag}.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(fig)
    print(f"  plot_depth_profile_gif: saved {path.name} "
          f"({len(frames)} frames @ {fps} fps)")
    return [path]


def plot_surrogate_uncertainty(y_mean, y_std, t_values_array, z_interest,
                               output_qoi, n_init, output_dir, qoi_unit="mol/L"):
    """
    Plots the predicted mean concentration ± std (epistemic uncertainty from PCE) over time.

    Args:
        y_mean         : dict, predicted mean values
        y_std          : dict, predicted standard deviations
        t_values_array : 1D array of time values
        z_interest     : list of float depths to plot
        output_qoi     : str, e.g. 'I-129'
        n_init         : int, number of training points (used in filename)
        output_dir     : Path, directory where PNG is saved

    Returns:
        list of Path: saved file paths
    """
    saved = []
    for z in z_interest:
        # Get correct lookup key matching how it is stored in output dict (can be float or named boundary string)
        try:
            key = str(float(z))
        except ValueError:
            key = str(z)
            
        if key not in y_mean:
            print(f"  plot_surrogate_uncertainty: skipping z={z} — key not in prediction.")
            continue

        mean = y_mean[key][0]   # shape (n_t,)
        std  = y_std[key][0]    # shape (n_t,)
        t_yrs = t_values_array

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_yrs, mean, color='black', lw=2, label='Surrogate mean')
        ax.fill_between(t_yrs, mean - std, mean + std,
                        color='black', alpha=0.15, label='Surrogate ±1σ')
        ax.fill_between(t_yrs, mean - 2*std, mean + 2*std,
                        color='black', alpha=0.07, label='Surrogate ±2σ')
        ax.set_xlabel("Time [years]")
        ax.set_ylabel(f"Concentration ({qoi_unit})")
        try:
            z_label = f"z={float(z):.1f} m"
        except ValueError:
            z_label = f"location: {z}"
        ax.set_title(f"Surrogate prediction uncertainty at {z_label}  ({output_qoi})")
        ax.legend()
        ax.set_xticks(np.arange(0, t_yrs.max() + 1e5, 1e5))
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        path = output_dir / f"surrogate_uncertainty_{output_qoi}_z{key}.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
    return saved


# --------------------------------------------------------------------------- #
#  Uncertainty-quality plots (work for BOTH PCE and GP)                        #
#                                                                              #
#  Both surrogate families return (mean, std) from eval_metamodel(), so both    #
#  plots below run unchanged for either. They are most INTERESTING for a GP:    #
#  a GP's sigma is distance-based, so it grows away from the training design,   #
#  while a PCE's sigma comes from coefficient uncertainty and stays flatter.    #
# --------------------------------------------------------------------------- #
def plot_uncertainty_calibration(valid_y, y_pred, y_std, output_qoi, n_init,
                                 output_dir, z_interest=None, t_start_idx=0):
    """Are the surrogate's error bars trustworthy?

    For a well-calibrated surrogate ~68% of true values fall within +-1 sigma of
    the prediction and ~95% within +-2 sigma. This plots observed coverage against
    those nominal levels, pooled over all validation samples and time steps.

    Points BELOW the diagonal = overconfident (sigma too small: the surrogate
    claims more precision than it has). ABOVE = underconfident (sigma too wide).
    This is the objective test of whether the uncertainty bands in the other
    plots can be believed, and it works for PCE and GP alike.

    Args:
        valid_y     : dict of true values,     {z_key: (n_samples, n_t)}
        y_pred      : dict of predicted means, same shape
        y_std       : dict of predicted stds,  same shape
        output_qoi  : str, e.g. 'I-129'
        n_init      : int, training points (used in the filename)
        output_dir  : Path, directory where the PNG is saved
        z_interest  : list of depths to include; None -> all keys in y_pred
        t_start_idx : skip this many leading time steps (dead early steps)

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
    keys = [_get_key(z) for z in z_interest] if z_interest is not None \
        else list(y_pred.keys())
    keys = [k for k in keys if k in y_pred and k in valid_y and k in y_std]
    if not keys:
        print("  plot_uncertainty_calibration: no matching depths - skipped.")
        return []

    levels = np.array([0.50, 0.68, 0.80, 0.90, 0.95, 0.99])
    from scipy.stats import norm
    mults = norm.ppf(0.5 + levels / 2.0)     # two-sided normal multipliers

    fig, ax = plt.subplots(figsize=(7, 6.5))
    all_obs = []
    for k in keys:
        t = np.asarray(valid_y[k])[:, t_start_idx:]
        p = np.asarray(y_pred[k])[:, t_start_idx:]
        s = np.asarray(y_std[k])[:, t_start_idx:]
        good = np.isfinite(t) & np.isfinite(p) & np.isfinite(s) & (s > 0)
        if not good.any():
            continue
        err = np.abs(t[good] - p[good]) / s[good]        # |z-score| per point
        obs = [(err <= m).mean() for m in mults]
        all_obs.append(obs)
        ax.plot(levels, obs, marker='o', ms=4, lw=1, alpha=0.45,
                label=_display_name(k) if len(keys) <= 8 else None)

    if not all_obs:
        plt.close(fig)
        print("  plot_uncertainty_calibration: no finite sigma>0 - skipped.")
        return []

    mean_obs = np.mean(all_obs, axis=0)
    ax.plot(levels, mean_obs, color='crimson', lw=2.5, marker='s', ms=6,
            label='mean over depths', zorder=5)
    ax.plot([0, 1], [0, 1], 'k--', lw=1.2, label='perfect calibration')
    ax.set_xlabel("Nominal coverage (expected fraction inside the interval)")
    ax.set_ylabel("Observed coverage (actual fraction inside)")
    ax.set_title(f"Uncertainty calibration - {output_qoi} ({n_init} TP)\n"
                 "below diagonal = overconfident, above = underconfident")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    plt.tight_layout()

    path = Path(output_dir) / f"uncertainty_calibration_{output_qoi}_{n_init}TP.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # The headline numbers are often more useful than the figure itself.
    i68 = int(np.argmin(np.abs(levels - 0.68)))
    i95 = int(np.argmin(np.abs(levels - 0.95)))
    print(f"  Calibration: observed {mean_obs[i68]*100:.1f}% inside +-1sigma "
          f"(expected 68%), {mean_obs[i95]*100:.1f}% inside +-2sigma (expected 95%)")
    return [path]
