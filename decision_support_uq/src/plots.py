"""
plots.py - Plotting functions for the decision-support box.

    plot_scatter               – surrogate vs OGS at one time step
    plot_timeseries            – stratigraphic column + time series with bands
    plot_sobol_heatmap         – Sobol indices over time
    plot_distribution          – histograms at chosen (z, t)
    plot_surrogate_uncertainty – surrogate mean ± std for one sample
"""

import re
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator, FuncFormatter
import seaborn as sns
import pandas as pd

# Style shared by all figures
_STYLE_PATH = Path(__file__).resolve().parent / "ogs.mplstyle"
_STYLE_WIDE_PATH = Path(__file__).resolve().parent / "ogs_widescreen.mplstyle"


# Fallback layer colours. Normally geometry.layer_colors() assigns them by
# layer order from the case's rock_interface.yaml.
LAYERS_COLORS = {}


def units_from_geometry(case_dir):
    """Return {'units': {interface: depth}} from output/{Case}/geometry/."""
    from src_surrogates.geometry import read_interfaces
    return read_interfaces(case_dir)


def _units_of(base_config):
    """Return {interface: depth} from either {'units': {...}} or a plain dict."""
    if base_config is None:
        raise ValueError(
            "No geometry provided. Pass base_config=units_from_geometry(case_dir) "
            "or a {interface_name: depth} mapping."
        )
    if 'units' in base_config:
        return base_config['units']
    return base_config


def _source_of(base_config):
    """Return the source as {'type', 'start_loc', 'end_loc'}, or None.

    Accepts the point form {'type': 'point', 'loc': ...} too.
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
    """Colour per layer, by layer order. Falls back to LAYERS_COLORS."""
    from src_surrogates.geometry import LAYER_PALETTE
    try:
        units = _units_of(base_config)
    except ValueError:
        return dict(LAYERS_COLORS)

    # deepest last -> light at the top, dark at depth
    ordered = sorted(units.items(), key=lambda kv: kv[1], reverse=True)
    colors = dict(LAYERS_COLORS)
    for i, (name, _z) in enumerate(ordered):
        layer = name.replace("_bottom", "").replace("_top", "")
        colors.setdefault(layer, LAYER_PALETTE[i % len(LAYER_PALETTE)])
    return colors



def _apply_xscale(ax, xscale, xlinthresh=None, t_arr=None):
    """Apply x-axis scaling ('linear', 'log', 'symlog')."""
    if not xscale or str(xscale).lower() == "linear":
        ax.set_xscale("linear")
        if t_arr is not None and len(t_arr) > 0:
            ax.set_xticks(np.arange(0, t_arr.max() + 1e5, 2e5))
        return

    xs = str(xscale).lower()
    if xs in ("symlog", "log"):
        has_zero_or_neg = t_arr is not None and np.any(t_arr <= 0)
        if has_zero_or_neg or xs == "symlog":
            lt = xlinthresh
            if lt is None:
                if t_arr is not None:
                    pos = t_arr[t_arr > 0]
                    if len(pos) > 0:
                        first_pos = float(pos.min())
                        lt = max(10.0, 10.0 ** np.floor(np.log10(first_pos)))
                    else:
                        lt = 100.0
                else:
                    lt = 100.0
            ax.set_xscale("symlog", linthresh=lt)
            if t_arr is not None and len(t_arr) > 0:
                ax.set_xlim(left=-lt * 0.1, right=t_arr.max() * 1.05)
        else:
            ax.set_xscale("log")
            if t_arr is not None and len(t_arr) > 0:
                pos = t_arr[t_arr > 0]
                if len(pos) > 0:
                    ax.set_xlim(left=pos.min(), right=t_arr.max() * 1.05)


def _reset_rcparams(paper_mode=True):
    """Load ogs.mplstyle (or ogs_widescreen.mplstyle) on top of matplotlib defaults.
    No LaTeX (not on the server).
    """
    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    style_file = _STYLE_PATH if paper_mode else _STYLE_WIDE_PATH
    if not style_file.exists():
        style_file = _STYLE_PATH
    if style_file.exists():
        try:
            plt.style.use(str(style_file))
        except Exception:
            pass
    matplotlib.rcParams['text.usetex'] = False


def _save_figure(fig, base_path: Path, formats=('png',), dpi=300) -> list[Path]:
    """Save a figure in one or more formats (e.g. png, svg, pdf).
    base_path can include an extension (which will be stripped) or not."""
    if isinstance(formats, str):
        formats = [formats]
    formats = [str(f).lower().lstrip('.') for f in (formats or ['png'])]
    saved = []
    base = Path(base_path)
    base_no_ext = base.parent / base.stem
    for fmt in formats:
        p = base_no_ext.with_suffix(f".{fmt}")
        fig.savefig(p, dpi=dpi, bbox_inches='tight')
        saved.append(p)
    return saved


def _get_key(z, available_keys=None, base_config=None):
    """Lookup key for z: str(float(z)) for numbers, else the name.
    If available_keys is provided and z is numeric or a boundary name,
    snaps to the nearest available key within tolerance."""
    base_key = str(z)
    z_num = None
    try:
        z_num = float(z)
        base_key = str(z_num)
    except (ValueError, TypeError):
        pass

    if available_keys is not None:
        if base_key in available_keys:
            return base_key
        if str(z) in available_keys:
            return str(z)

        # Case-insensitive match in available_keys
        for k in available_keys:
            if str(k).lower() == str(z).lower():
                return k

        # If z is a boundary name (e.g. host_rock_top) and available_keys are numeric, resolve depth
        if z_num is None and base_config is not None:
            z_num = _get_numeric_depth(z, base_config)

        # Snap numeric depth to nearest key in available_keys
        if z_num is not None:
            best_k, best_dist = None, float("inf")
            for k in available_keys:
                try:
                    dist = abs(float(k) - z_num)
                    if dist < best_dist:
                        best_dist = dist
                        best_k = k
                except (ValueError, TypeError):
                    continue
            if best_k is not None and best_dist <= 2.0:
                return best_k

    return base_key


def _get_tag(z):
    """Get a short clean string for filenames."""
    try:
        return f"{float(z):.1f}"
    except (ValueError, TypeError):
        return str(z)


def _display_name(z):
    """Label for a depth: '-225.0 m', or the name with spaces."""
    try:
        return f"{float(z):.1f} m"
    except (ValueError, TypeError):
        return str(z).replace("_", " ")


def _format_layer_name(name, max_line_len=16):
    """Clean layer name and wrap long multi-word names across two lines."""
    clean = str(name).replace("_bottom", "").replace("_top", "").replace("_", " ")
    words = clean.split()
    if len(words) > 1 and len(clean) > max_line_len:
        mid = len(words) // 2
        return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
    return clean


def _resolve_qoi_label(output_qoi, qoi_unit=None, multiline=False):
    """Return the QoI axis label.

    What is written in 'target' in the config is used directly as is.
    If no unit/target is specified, falls back to the native QoI and its default unit.
    """
    if qoi_unit:
        lbl = str(qoi_unit).strip()
    else:
        qoi_type = "Flux" if "flux" in str(output_qoi).lower() else "Concentration"
        default_unit = "mol/(m²·year)" if qoi_type == "Flux" else "mol/L"
        lbl = f"{qoi_type} ({default_unit})"

    if multiline:
        for ob, cb in (("(", ")"), ("[", "]")):
            if ob in lbl and lbl.endswith(cb):
                idx = lbl.rfind(ob)
                prefix = lbl[:idx].strip()
                unit = lbl[idx:].strip()
                if prefix and not any(op in prefix for op in ("/", "*", "·", "^")):
                    return f"{prefix}\n{unit}"
    return lbl


# Lower-case spellings of the boundary names
_BOUNDARY_ALIASES = {
    'host_rock_top':    'Host_rock_top',
    'host_rock_bottom': 'Host_rock_bottom',
}


def _resolve_sampled_key(z_key, sampled_units, base_config=None):
    """Return the key in sampled_units that corresponds to z_key, or None."""
    if sampled_units is None:
        return None
    if z_key in sampled_units:
        return z_key
    alias = _BOUNDARY_ALIASES.get(z_key)
    if alias and alias in sampled_units:
        return alias
    # If z_key is e.g. "Host_rock_top", find the layer boundary above it
    if base_config and "units" in base_config:
        z_str = str(z_key)
        if z_str.endswith('_top'):
            units = _units_of(base_config)
            bot_name = z_str[:-4] + "_bottom"
            if bot_name in units:
                bot_val = float(units[bot_name])
                depth_vals = sorted([float(v) for v in units.values()], reverse=True)
                larger_vals = [v for v in depth_vals if v > bot_val]
                if larger_vals:
                    target_val = min(larger_vals)
                    for uname, uval in units.items():
                        if float(uval) == target_val and uname in sampled_units:
                            return uname
    return None


def _draw_boundary_marker(ax, z, base_config, sampled_units=None):
    """Draw a boundary on the stratigraphy axis and return its depth.

    Fixed boundary: dashed line. Sampled boundary: hatched band over the
    sampled range plus a dashed line at the nominal depth.
    """
    z_nom = _get_numeric_depth(z, base_config)
    if z_nom is None:
        return z_nom

    ax.axhline(z_nom, color='black', linestyle='--', linewidth=1.2, alpha=0.6)

    sampled_key = _resolve_sampled_key(str(z), sampled_units, base_config)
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
    """Depth of z as a float. Names are looked up in base_config['units'];
    '<Layer>_top' falls back to the bottom of the layer above.
    """
    try:
        return float(z)
    except (ValueError, TypeError):
        pass
    
    if base_config is not None and 'units' in base_config:
        units = _units_of(base_config)
        z_str = str(z).strip()

        # 1. Exact or case-insensitive match in units
        for k, v in units.items():
            if k.lower() == z_str.lower():
                return float(v)

        # 2. Check alias map
        alias = _BOUNDARY_ALIASES.get(z_str.lower())
        if alias and alias in units:
            return float(units[alias])

        # 3. Handle <layer>_top
        if z_str.lower().endswith('_top'):
            pure_name = z_str[:-4]
            bot_val = None
            for k, v in units.items():
                if k.lower() == (pure_name + '_bottom').lower():
                    bot_val = float(v)
                    break
            if bot_val is not None:
                depth_vals = sorted([float(v) for v in units.values()], reverse=True)
                larger_vals = [v for v in depth_vals if v > bot_val]
                if larger_vals:
                    return min(larger_vals)
    return None


def plot_scatter(valid_y, y_pred, val_metrics, output_qoi, n_init, output_dir=None,
                 t_values_array=None, scatter_t=None, z_interest=None, mode=None, base_config=None,
                 formats=('png',), dpi=300, paper_mode=True, qoi_unit=None, ax=None):
    """Scatter of surrogate vs OGS at one time step.

    scatter_t: time to plot (years); None = last time step.
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns the saved file paths or [ax].
    """
    _reset_rcparams(paper_mode=paper_mode)
    import numpy as _np

    if scatter_t is not None and t_values_array is not None:
        scatter_t = float(scatter_t)
        time_idx = int(_np.argmin(_np.abs(t_values_array - scatter_t)))
        t_actual = t_values_array[time_idx]
        t_label  = f"{t_actual:.6g}"
        fname_t  = f"_t{int(t_actual)}" if float(t_actual).is_integer() else f"_t{t_actual:.6g}"
    else:
        time_idx = -1
        t_actual = t_values_array[-1] if t_values_array is not None else None
        t_label  = 'last' if t_actual is None else f"{t_actual:.6g}"
        fname_t  = (f"_t{int(t_actual)}" if float(t_actual).is_integer() else f"_t{t_actual:.6g}") if t_actual is not None else ""

    keys_to_plot = (
        [_get_key(z, y_pred, base_config) for z in z_interest if _get_key(z, y_pred, base_config) in y_pred]
        if z_interest is not None else list(y_pred.keys())
    )

    if ax is not None:
        for key in keys_to_plot:
            if valid_y is not None and key in valid_y:
                ax.scatter(valid_y[key][:, time_idx], y_pred[key][:, time_idx],
                           alpha=0.6, edgecolors='k', linewidths=0.4)
                v_min = min(valid_y[key][:, time_idx].min(), y_pred[key][:, time_idx].min())
                v_max = max(valid_y[key][:, time_idx].max(), y_pred[key][:, time_idx].max())
                ax.plot([v_min, v_max], [v_min, v_max], color='red', linestyle='--', label='1:1 line')
                r2_t  = val_metrics['r2'][key][time_idx] if val_metrics and 'r2' in val_metrics and key in val_metrics['r2'] else 0.0
                mse_t = val_metrics['mse'][key][time_idx] if val_metrics and 'mse' in val_metrics and key in val_metrics['mse'] else 0.0
                unit_lbl = _resolve_qoi_label(output_qoi, qoi_unit) if qoi_unit else ""
                if unit_lbl:
                    ax.set_xlabel(f"OGS ref ({unit_lbl})", fontsize=7.5)
                    ax.set_ylabel(f"Surr pred ({unit_lbl})", fontsize=7.5)
                else:
                    ax.set_xlabel("OGS ref", fontsize=7.5)
                    ax.set_ylabel("Surr pred", fontsize=7.5)
                ax.set_title(f"t={t_label} yr | z={_display_name(key)}\nR²={r2_t:.3f}  MSE={mse_t:.2e}", fontsize=8)
                ax.legend(loc='best', fontsize=7, framealpha=0.85)
                ax.tick_params(axis='both', labelsize=7)
                ax.xaxis.set_major_locator(plt.MaxNLocator(5))
                ax.yaxis.set_major_locator(plt.MaxNLocator(5))
                ax.ticklabel_format(axis='both', style='sci', scilimits=(0, 0))
                return [ax]
        return [ax]

    saved = []
    for key in keys_to_plot:
        if valid_y is None or key not in valid_y:
            continue
        figsize = (3.8, 3.5) if paper_mode else (7, 6)
        fig, ax = plt.subplots(figsize=figsize)

        ax.scatter(valid_y[key][:, time_idx], y_pred[key][:, time_idx],
                   alpha=0.6, edgecolors='k', linewidths=0.4)
        v_min = min(valid_y[key][:, time_idx].min(), y_pred[key][:, time_idx].min())
        v_max = max(valid_y[key][:, time_idx].max(), y_pred[key][:, time_idx].max())
        ax.plot([v_min, v_max], [v_min, v_max], color='red', linestyle='--', label='1:1 line')
        r2_t  = val_metrics['r2'][key][time_idx] if val_metrics and 'r2' in val_metrics and key in val_metrics['r2'] else 0.0
        mse_t = val_metrics['mse'][key][time_idx] if val_metrics and 'mse' in val_metrics and key in val_metrics['mse'] else 0.0
        unit_lbl = _resolve_qoi_label(output_qoi, qoi_unit) if qoi_unit else ""
        if unit_lbl:
            ax.set_xlabel(f"OGS reference ({unit_lbl})")
            ax.set_ylabel(f"Surrogate prediction ({unit_lbl})")
        else:
            ax.set_xlabel("OGS reference")
            ax.set_ylabel("Surrogate prediction")
        if paper_mode:
            ax.set_title(f"t={t_label} yr  |  z={key}\nR²={r2_t:.3f}  MSE={mse_t:.2e}")
        else:
            ax.set_title(f"Scatter at t={t_label} yr  |  z={key}  |  R²={r2_t:.3f}  MSE={mse_t:.2e}")
        ax.legend(loc='best', framealpha=0.85)
        ax.tick_params(axis='both')
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax.yaxis.set_major_locator(plt.MaxNLocator(6))
        ax.ticklabel_format(axis='both', style='sci', scilimits=(0, 0))
        plt.tight_layout()
        prefix = f"{mode}_scatter" if mode else "scatter"
        base_p = output_dir / f"{prefix}_{output_qoi}_z{key}{fname_t}"
        saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
        plt.close(fig)
        saved.extend(saved_paths)
    return saved


def plot_timeseries(valid_y, y_pred, t_values_array, base_config, z_interest,
                    output_qoi, n_init, output_dir, layers_colors=None, t_start=None,
                    qoi_unit="mol/L", sampled_units=None, mode=None, threshold=None,
                    formats=('png',), dpi=300, paper_mode=True, yscale="linear", linthresh=None,
                    xscale="linear", xlinthresh=None, share_ylabel=False):
    """Stratigraphic column + time series with 5-95% bands, one figure per depth.

    valid_y=None (forward UQ) plots the surrogate only.
    t_start: x-axis starts here, to skip the early all-zero steps.
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns the saved file paths.
    """
    _reset_rcparams(paper_mode=paper_mode)
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"
    if layers_colors is None:
        layers_colors = _colors_for(base_config)
    source = _source_of(base_config)
    saved = []

    # cut everything before t_start
    t_arr = np.asarray(t_values_array)
    if t_start is not None:
        t_mask = t_arr >= t_start
        t_arr  = t_arr[t_mask]
    else:
        t_mask = np.ones(len(t_arr), dtype=bool)

    for z in z_interest:
        key = _get_key(z, y_pred, base_config)
        if key not in y_pred:
            print(f"  plot_timeseries: skipping z={z} — key not in y_pred.")
            continue

        median_surr = np.median(y_pred[key][:, t_mask], axis=0)
        p05_surr    = np.percentile(y_pred[key][:, t_mask], 5,  axis=0)
        p95_surr    = np.percentile(y_pred[key][:, t_mask], 95, axis=0)

        # no OGS lines in forward UQ
        is_forward = (mode is not None and str(mode).lower() in ("forwarduq", "forward_uq", "predictive"))
        has_reference = (not is_forward) and (valid_y is not None) and (key in valid_y)
        if has_reference:
            median_ogs = np.median(valid_y[key][:, t_mask], axis=0)
            p05_ogs    = np.percentile(valid_y[key][:, t_mask], 5,  axis=0)
            p95_ogs    = np.percentile(valid_y[key][:, t_mask], 95, axis=0)

        if paper_mode:
            figsize = (7.8, 4.2)
            width_ratios = [1, 2.0]
            wspace = 0.28
        else:
            figsize = (16, 10)
            width_ratios = [1, 2.2]
            wspace = 0.35
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize,
                                        gridspec_kw={'width_ratios': width_ratios})

        # Left: stratigraphic column
        units_sorted    = sorted(_units_of(base_config).items(), key=lambda x: x[1], reverse=True)
        unit_names_list = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
        unit_z_list     = [u[1] for u in units_sorted]
        z_span          = abs(unit_z_list[0] - unit_z_list[-1]) if len(unit_z_list) > 1 else 1.0

        for i in range(len(unit_z_list) - 1):
            name  = unit_names_list[i + 1]
            color = layers_colors.get(name, 'grey')
            z_top, z_bot = unit_z_list[i], unit_z_list[i + 1]
            ax1.fill_betweenx([z_top, z_bot], x1=-1, x2=1,  
                              color=color, alpha=0.6, edgecolor='black',
                              lw=matplotlib.rcParams.get('axes.linewidth', 0.7))
            thick = abs(z_top - z_bot)
            rel_h = thick / z_span if z_span > 0 else 0
            display_name = _format_layer_name(name)
            min_rel = 0.055 if "\n" in display_name else 0.035
            font_size = max(matplotlib.rcParams.get('font.size', 8.5) - 2.0, 5.5)
            if rel_h >= min_rel:
                layer_fs = font_size if rel_h > 0.07 else max(font_size - 1.0, 5.5)
                ax1.text(0, (z_top + z_bot) / 2, display_name,
                         ha='center', va='center', fontsize=layer_fs, fontweight='normal',
                         color='#111111', alpha=0.9, clip_on=True)

        if source and source['type'] == 'line' and source['start_loc'] != source['end_loc']:
            ax1.fill_betweenx([source['start_loc'], source['end_loc']], -1, 1,
                              color='red', alpha=0.4, zorder=5, label='Source')
        elif source and source['type'] in ('line', 'point'):
            ax1.plot([-1, 1], [source['start_loc'], source['start_loc']],
                     color='red', linestyle='--', alpha=0.8,
                     zorder=5, label='Source')

        ax1.set_xlim(-1.5, 1.5)   # before _draw_boundary_marker
        ax1.set_xticks([])
        # Hatch every sampled boundary, then draw this depth's marker last so it
        # sits on top.
        if sampled_units:
            for su_key in sampled_units:
                _draw_boundary_marker(ax1, su_key, base_config, sampled_units)
        z_num = _draw_boundary_marker(ax1, z, base_config, sampled_units)
        ax1.set_ylabel("Depth [m]")
        ax1.set_title("Stratigraphy")
        ax1.tick_params(axis='y')
        handles, labels = ax1.get_legend_handles_labels()
        seen = {}
        for h, l in zip(handles, labels):
            seen.setdefault(l, h)
        if seen:
            ax1.legend(seen.values(), seen.keys(),
                       loc='upper center', bbox_to_anchor=(0.5, -0.05),
                       frameon=True)

        # Right: time series
        t_yrs = t_arr
        handles = []
        labels = []
        if has_reference:
            line_ogs, = ax2.plot(t_yrs, median_ogs, color='blue', linestyle='--')
            band_ogs   = ax2.fill_between(t_yrs, p05_ogs, p95_ogs,
                                          color='lightblue', alpha=0.5)
            ax2.plot(t_yrs, p05_ogs, color='blue', linestyle='--', alpha=0.6)
            ax2.plot(t_yrs, p95_ogs, color='blue', linestyle='--', alpha=0.6)
            handles.append((band_ogs, line_ogs))
            labels.append('OGS Reference (5%–95%)')

        line_surr, = ax2.plot(t_yrs, median_surr, color='green', linestyle='-')
        band_surr  = ax2.fill_between(t_yrs, p05_surr, p95_surr,
                                      color='lightgreen', alpha=0.5)
        handles.append((band_surr, line_surr))
        labels.append('Surrogate Model (5%–95%)')

        is_symlog = yscale and str(yscale).lower() in ("symlog", "log")
        lo = min(p05_surr.min(), 0.0)
        hi = max(p95_surr.max(), 0.0)
        if has_reference:
            lo = min(lo, p05_ogs.min())
            hi = max(hi, p95_ogs.max())

        if is_symlog:
            panel_linthresh = linthresh
            if panel_linthresh is None:
                all_abs = np.abs(np.concatenate([p05_surr, p95_surr]))
                if has_reference:
                    all_abs = np.concatenate([all_abs, np.abs(p05_ogs), np.abs(p95_ogs)])
                peak = np.max(all_abs) if len(all_abs) > 0 else 1.0
                active = all_abs[all_abs > 0.005 * peak]
                if len(active) > 0:
                    min_active = np.min(active)
                    panel_linthresh = 10.0 ** (np.floor(np.log10(min_active)) - 1)
                    panel_linthresh = min(panel_linthresh, 1e-8)
                else:
                    panel_linthresh = 1e-8

            ax2.set_yscale("symlog", linthresh=panel_linthresh)

            if threshold is not None:
                thresh_val = float(threshold)
                signed = -abs(thresh_val) if ('bottom' in str(z).lower() or median_surr.mean() < 0) else abs(thresh_val)
                line_thresh = ax2.axhline(signed, color='crimson', linestyle='--', label='Threshold value')
                handles.append(line_thresh)
                labels.append('Threshold value')
                if signed > 0:
                    top_lim = max(hi, signed) * 1.5
                    bot_lim = -panel_linthresh * 0.2
                else:
                    bot_lim = min(lo, signed) * 1.5
                    top_lim = panel_linthresh * 0.2
                ax2.set_ylim(bot_lim, top_lim)
            else:
                if hi > 0 and lo >= 0:
                    ax2.set_ylim(-panel_linthresh * 0.2, hi * 1.5)
                elif lo < 0 and hi <= 0:
                    ax2.set_ylim(lo * 1.5, panel_linthresh * 0.2)
                else:
                    ax2.set_ylim(lo * 1.5, hi * 1.5)
        else:
            if threshold is not None:
                thresh_val = float(threshold)
                signed = -abs(thresh_val) if ('bottom' in str(z).lower() or median_surr.mean() < 0) else abs(thresh_val)
                line_thresh = ax2.axhline(signed, color='crimson', linestyle='--', label='Threshold value')
                handles.append(line_thresh)
                labels.append('Threshold value')
                if signed > 0:
                    hi = max(hi, signed)
                else:
                    lo = min(lo, signed)

            span = hi - lo
            if span <= 0:
                span = abs(hi) or 1.0
            ax2.set_ylim(lo - 0.10 * span, hi + 0.15 * span)

        ax2.set_xlabel("Time [years]")
        ax2.set_ylabel(_resolve_qoi_label(output_qoi, qoi_unit))
        ax2.set_title(f"location: {_display_name(z)}")
        ax2.legend(
            handles=handles,
            labels=labels,
            handler_map={tuple: HandlerTuple(ndivide=1)},
            loc='best',
            framealpha=0.85
        )
        _apply_xscale(ax2, xscale, xlinthresh, t_yrs)
        ax2.grid(True, alpha=0.3)

        # Lines from the depth on the column to the panel
        if z_num is not None:
            for corner in ((0, 1), (0, 0)):
                fig.add_artist(ConnectionPatch(
                    xyA=(1, z_num), xyB=corner,
                    coordsA="data", coordsB="axes fraction",
                    axesA=ax1, axesB=ax2,
                    color="black", linestyle="--", alpha=0.5))

        if output_qoi == "I-129":
            fig.suptitle(f"{output_qoi} concentration", y=0.98)
        else:
            fig.suptitle(f"{output_qoi} ", y=0.98)

        plt.tight_layout(w_pad=1.5)
        plt.subplots_adjust(wspace=wspace)

        prefix = f"{mode}_timeseries" if mode else "timeseries"
        base_p = output_dir / f"{prefix}_{output_qoi}_z{key}"
        saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
        plt.close(fig)
        saved.extend(saved_paths)
    return saved


def plot_timeseries_grid(valid_y, y_pred, t_values_array, base_config, z_interest,
                         output_qoi, n_init, output_dir, layers_colors=None, t_start=None,
                         qoi_unit="mol/L", sampled_units=None, mode=None, threshold=None,
                         formats=('png',), dpi=300, paper_mode=True, yscale="linear", linthresh=None,
                         xscale="linear", xlinthresh=None, share_ylabel=False):
    """Like plot_timeseries, but one figure: a shared column on the left and
    one panel per depth on the right.
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns [path].
    """
    _reset_rcparams(paper_mode=paper_mode)
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"
    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    source = _source_of(base_config)

    t_arr = np.asarray(t_values_array)
    if t_start is not None:
        t_mask = t_arr >= t_start
        t_arr  = t_arr[t_mask]
    else:
        t_mask = np.ones(len(t_arr), dtype=bool)

    # only depths that are in y_pred
    z_available = [z for z in z_interest if _get_key(z, y_pred, base_config) in y_pred]
    if not z_available:
        print("  plot_timeseries_grid: none of z_interest found in y_pred — skipping.")
        return []

    n_depths = len(z_available)
    if paper_mode:
        fig_height = max(2.3 * n_depths, 4.2)
        fig = plt.figure(figsize=(7.8, fig_height))
        wspace = 0.28
        hspace = 0.22
        width_ratios = [1, 2.0]
    else:
        fig_height = max(4.0 * n_depths, 8.0)
        fig = plt.figure(figsize=(16, fig_height))
        wspace = 0.35
        hspace = 0.25
        width_ratios = [1, 2.2]

    gs = GridSpec(n_depths, 2, figure=fig,
                  width_ratios=width_ratios, wspace=wspace, hspace=hspace)

    ax_strat = fig.add_subplot(gs[:, 0])   # spans all rows

    # ── Left: single stratigraphic column with one marker per depth ──────────
    units_sorted    = sorted(_units_of(base_config).items(), key=lambda x: x[1], reverse=True)
    unit_names_list = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z_list     = [u[1] for u in units_sorted]
    z_span          = abs(unit_z_list[0] - unit_z_list[-1]) if len(unit_z_list) > 1 else 1.0

    for i in range(len(unit_z_list) - 1):
        name  = unit_names_list[i + 1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z_list[i], unit_z_list[i + 1]
        ax_strat.fill_betweenx([z_top, z_bot], x1=-1, x2=1,
                               color=color, alpha=0.6, edgecolor='black',
                               lw=matplotlib.rcParams.get('axes.linewidth', 0.7))
        thick = abs(z_top - z_bot)
        rel_h = thick / z_span if z_span > 0 else 0
        display_name = _format_layer_name(name)
        min_rel = 0.055 if "\n" in display_name else 0.035
        font_size = max(matplotlib.rcParams.get('font.size', 8.5) - 2.0, 5.5)
        if rel_h >= min_rel:
            layer_fs = font_size if rel_h > 0.07 else max(font_size - 1.0, 5.5)
            ax_strat.text(0, (z_top + z_bot) / 2, display_name,
                          ha='center', va='center', fontsize=layer_fs, fontweight='normal',
                          color='#111111', alpha=0.9, clip_on=True)

    if source and source['type'] == 'line' and source['start_loc'] != source['end_loc']:
        ax_strat.fill_betweenx([source['start_loc'], source['end_loc']], -1, 1,
                               color='red', alpha=0.4, zorder=5, label='Source')
    elif source and source['type'] in ('line', 'point'):
        ax_strat.plot([-1, 1], [source['start_loc'], source['start_loc']],
                      color='red', linestyle='--', alpha=0.8,
                      zorder=5, label='Source')

    ax_strat.set_xlim(-1.5, 1.5)   # before _draw_boundary_marker
    ax_strat.set_xticks([])
    if sampled_units:
        for su_key in sampled_units:
            _draw_boundary_marker(ax_strat, su_key, base_config, sampled_units)
    for z in z_available:
        _draw_boundary_marker(ax_strat, z, base_config, sampled_units)
    ax_strat.set_ylabel("Depth [m]")
    ax_strat.set_title("Stratigraphy")
    ax_strat.tick_params(axis='y')
    handles, labels = ax_strat.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    if seen:
        ax_strat.legend(seen.values(), seen.keys(),
                        loc='upper center', bbox_to_anchor=(0.5, -0.04),
                        frameon=True)

    # ── Right: one panel per depth ───────────────────────────────────────────
    ts_axes = [fig.add_subplot(gs[row, 1]) for row in range(n_depths)]

    for row, z in enumerate(z_available):
        ax_ts = ts_axes[row]
        key   = _get_key(z, y_pred, base_config)

        median_surr = np.median(y_pred[key][:, t_mask], axis=0)
        p05_surr    = np.percentile(y_pred[key][:, t_mask], 5,  axis=0)
        p95_surr    = np.percentile(y_pred[key][:, t_mask], 95, axis=0)

        is_forward = (mode is not None and str(mode).lower() in ("forwarduq", "forward_uq", "predictive"))
        has_reference = (not is_forward) and (valid_y is not None) and (key in valid_y)
        handles = []
        labels = []
        if has_reference:
            median_ogs = np.median(valid_y[key][:, t_mask], axis=0)
            p05_ogs    = np.percentile(valid_y[key][:, t_mask], 5,  axis=0)
            p95_ogs    = np.percentile(valid_y[key][:, t_mask], 95, axis=0)
            line_ogs, = ax_ts.plot(t_arr, median_ogs, color='blue', linestyle='--')
            band_ogs   = ax_ts.fill_between(t_arr, p05_ogs, p95_ogs,
                                            color='lightblue', alpha=0.5)
            ax_ts.plot(t_arr, p05_ogs, color='blue', linestyle='--', alpha=0.6)
            ax_ts.plot(t_arr, p95_ogs, color='blue', linestyle='--', alpha=0.6)
            handles.append((band_ogs, line_ogs))
            labels.append('OGS Reference (5%–95%)')

        line_surr, = ax_ts.plot(t_arr, median_surr, color='green', linestyle='-')
        band_surr  = ax_ts.fill_between(t_arr, p05_surr, p95_surr,
                                        color='lightgreen', alpha=0.5)
        handles.append((band_surr, line_surr))
        labels.append('Surrogate Model (5%–95%)')

        is_symlog = yscale and str(yscale).lower() in ("symlog", "log")
        lo = min(p05_surr.min(), 0.0)
        hi = max(p95_surr.max(), 0.0)
        if has_reference:
            lo = min(lo, p05_ogs.min())
            hi = max(hi, p95_ogs.max())

        if is_symlog:
            panel_linthresh = linthresh
            if panel_linthresh is None:
                all_abs = np.abs(np.concatenate([p05_surr, p95_surr]))
                if has_reference:
                    all_abs = np.concatenate([all_abs, np.abs(p05_ogs), np.abs(p95_ogs)])
                peak = np.max(all_abs) if len(all_abs) > 0 else 1.0
                active = all_abs[all_abs > 0.005 * peak]
                if len(active) > 0:
                    min_active = np.min(active)
                    panel_linthresh = 10.0 ** (np.floor(np.log10(min_active)) - 1)
                    panel_linthresh = min(panel_linthresh, 1e-8)
                else:
                    panel_linthresh = 1e-8

            ax_ts.set_yscale("symlog", linthresh=panel_linthresh)

            if threshold is not None:
                thresh_val = float(threshold)
                signed = -abs(thresh_val) if ('bottom' in str(z).lower() or median_surr.mean() < 0) else abs(thresh_val)
                line_thresh = ax_ts.axhline(signed, color='crimson', linestyle='--', label='Threshold value')
                handles.append(line_thresh)
                labels.append('Threshold value')
                if signed > 0:
                    top_lim = max(hi, signed) * 1.5
                    bot_lim = -panel_linthresh * 0.2
                else:
                    bot_lim = min(lo, signed) * 1.5
                    top_lim = panel_linthresh * 0.2
                ax_ts.set_ylim(bot_lim, top_lim)
            else:
                if hi > 0 and lo >= 0:
                    ax_ts.set_ylim(-panel_linthresh * 0.2, hi * 1.5)
                elif lo < 0 and hi <= 0:
                    ax_ts.set_ylim(lo * 1.5, panel_linthresh * 0.2)
                else:
                    ax_ts.set_ylim(lo * 1.5, hi * 1.5)
        else:
            if threshold is not None:
                thresh_val = float(threshold)
                signed = -abs(thresh_val) if ('bottom' in str(z).lower() or median_surr.mean() < 0) else abs(thresh_val)
                line_thresh = ax_ts.axhline(signed, color='crimson', linestyle='--', label='Threshold value')
                handles.append(line_thresh)
                labels.append('Threshold value')
                if signed > 0:
                    hi = max(hi, signed)
                else:
                    lo = min(lo, signed)

            span = hi - lo
            if span <= 0:
                span = abs(hi) or 1.0
            ax_ts.set_ylim(lo - 0.10 * span, hi + 0.15 * span)

        ax_ts.set_ylabel(_resolve_qoi_label(output_qoi, qoi_unit))
        ax_ts.set_title(_display_name(z))
        ax_ts.tick_params(axis='both')
        if row == 0:
            ax_ts.legend(
                handles=handles,
                labels=labels,
                handler_map={tuple: HandlerTuple(ndivide=1)},
                loc='best',
                framealpha=0.85
            )
        _apply_xscale(ax_ts, xscale, xlinthresh, t_arr)
        ax_ts.grid(True, alpha=0.3)

        if row == n_depths - 1:
            ax_ts.set_xlabel("Time [years]")
        else:
            ax_ts.set_xticklabels([])

        # Line from this depth on the column to its panel
        z_num = _get_numeric_depth(z, base_config)
        if z_num is not None:
            for corner in ((0, 1), (0, 0)):
                fig.add_artist(ConnectionPatch(
                    xyA=(1, z_num), xyB=corner,
                    coordsA="data", coordsB="axes fraction",
                    axesA=ax_strat, axesB=ax_ts,
                    color="black", linestyle="--", alpha=0.5,
                    lw=matplotlib.rcParams.get('axes.linewidth', 0.8)))

    z_tag = "_".join(_get_tag(z) for z in z_available)
    if output_qoi == "I-129":
        fig.suptitle(f"{output_qoi} concentration", y=0.98)
    else:
        fig.suptitle(f"{output_qoi} ", y=0.98)
    plt.tight_layout(w_pad=1.5)
    plt.subplots_adjust(wspace=wspace, hspace=hspace)

    prefix = f"{mode}_timeseries_grid" if mode else "timeseries_grid"
    base_p = output_dir / f"{prefix}_{output_qoi}_z{z_tag}"
    saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
    plt.close(fig)
    return saved_paths


def _clean_param_name(param: str) -> str:
    """Clean parameter name for display.

    For nuclide-related parameters (e.g. nuclide_water_diffusivity_data_Host_rock_I-129),
    extracts the property type from the folder name (diffusivity, sorption, species, energy)
    and formats nicely as '{layer} {property}'. Also handles geometry and rock_data prefixes.
    """
    s = str(param)

    # 1. Nuclide property folders where parameter type is in the folder prefix
    if s.startswith("nuclide_"):
        nuclide_prop_map = [
            ("water_diffusivity", "diffusivity"),
            ("diffusivity", "diffusivity"),
            ("sorption", "sorption"),
            ("species", "species"),
            ("emitted_energy", "energy"),
            ("energy", "energy"),
        ]
        matched_prop = None
        remainder = None
        for keyword, display_prop in nuclide_prop_map:
            prefix_data = f"nuclide_{keyword}_data_"
            prefix_nodata = f"nuclide_{keyword}_"
            if s.startswith(prefix_data):
                matched_prop = display_prop
                remainder = s[len(prefix_data):]
                break
            elif s.startswith(prefix_nodata):
                matched_prop = display_prop
                remainder = s[len(prefix_nodata):]
                break

        if matched_prop and remainder:
            parts = remainder.rsplit("_", 1)
            # If the trailing part looks like a nuclide (e.g. 'I-129', has digits or hyphen)
            if len(parts) == 2 and any(char.isdigit() for char in parts[1]):
                layer_part = parts[0]
            else:
                layer_part = remainder

            clean_layer = layer_part.replace("_", " ").strip()
            if matched_prop in clean_layer.lower():
                return clean_layer
            else:
                return f"{clean_layer} {matched_prop}"

    # 2. Standard technical prefixes
    for prefix in [
        "geometry_rock_interface_",
        "geometry_units_",
        "geometry_",
        "rock_data_",
    ]:
        if s.startswith(prefix):
            s = s[len(prefix):]
            break

    # 3. Fallback backup for unprefixed nuclide strings like 'Host_rock_I-129'
    if re.search(r"[A-Za-z]+-\d+", s) and not any(
        kw in s.lower()
        for kw in ["diffusiv", "porosity", "density", "sorption", "species", "energy"]
    ):
        s_clean = re.sub(r"_?[A-Za-z]+-\d+", "", s).replace("_", " ").strip()
        if s_clean:
            return f"{s_clean} diffusivity"

    return s.replace("_", " ")


def _draw_sobol_ranking_frame(ax, indices, output_qoi, min_sensitivity=0.01,
                              t_interest=None, t_values=None, paper_mode=True):
    """Render Sobol sensitivity ranking bar chart onto the provided ax."""
    params = set()
    for k in indices:
        if isinstance(indices[k], dict) and 'ST' in indices[k]:
            params.update(indices[k]['ST'].keys())
    if not params:
        ax.text(0.5, 0.5, "No Sobol parameters found", ha="center", va="center")
        return False

    # Determine time slice indices if t_interest and t_values are provided
    t_idx_slice = None
    time_label_str = None
    if t_values is not None and t_interest is not None:
        t_arr = np.asarray(t_values, dtype=float)
        t_targets = [float(t) for t in (t_interest if isinstance(t_interest, (list, tuple)) else [t_interest])]
        matched_indices = []
        for target in t_targets:
            idx = int(np.argmin(np.abs(t_arr - target)))
            if idx not in matched_indices:
                matched_indices.append(idx)
        if matched_indices:
            t_idx_slice = sorted(matched_indices)
            formatted_times = [_format_time_tick(t_arr[i]) for i in t_idx_slice]
            time_label_str = ", ".join(formatted_times) + " yr"

    stats = []
    for p in params:
        st_vals = []
        s1_vals = []
        for k in indices:
            if not isinstance(indices[k], dict):
                continue
            if 'ST' in indices[k] and p in indices[k]['ST']:
                arr = np.asarray(indices[k]['ST'][p])
                if t_idx_slice is not None and arr.ndim > 0:
                    arr = arr[:, t_idx_slice] if arr.ndim > 1 else arr[t_idx_slice]
                st_vals.extend(arr.flatten())
            if 'S1' in indices[k] and p in indices[k]['S1']:
                arr = np.asarray(indices[k]['S1'][p])
                if t_idx_slice is not None and arr.ndim > 0:
                    arr = arr[:, t_idx_slice] if arr.ndim > 1 else arr[t_idx_slice]
                s1_vals.extend(arr.flatten())
        st_mean = float(np.nanmean(st_vals)) if st_vals else 0.0
        st_max  = float(np.nanmax(st_vals)) if st_vals else 0.0
        s1_mean = float(np.nanmean(s1_vals)) if s1_vals else 0.0
        if st_max >= min_sensitivity or st_mean >= min_sensitivity:
            stats.append({
                'param': p,
                'st_mean': max(0.0, st_mean),
                'st_max': max(0.0, st_max),
                's1_mean': max(0.0, s1_mean)
            })

    if not stats:
        ax.text(0.5, 0.5, f"No parameters >= {min_sensitivity}", ha="center", va="center")
        return False

    stats.sort(key=lambda d: d['st_mean'])  # ascending for horizontal bar chart
    names = [_clean_param_name(d['param']) for d in stats]
    st = [d['st_mean'] for d in stats]
    s1 = [d['s1_mean'] for d in stats]

    y_pos = np.arange(len(names))
    height = 0.35

    ax.barh(y_pos + height/2, st, height, label='Total effect (ST)', color='#1f77b4', alpha=0.85)
    ax.barh(y_pos - height/2, s1, height, label='First-order (S1)', color='#2ca02c', alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.tick_params(axis='both')
    ax.set_ylabel("Input parameter")
    
    if time_label_str:
        ax.set_xlabel(f"Domain-Averaged Sobol Index [t = {time_label_str}]")
        ax.set_title(f"Global Parameter Sensitivity Ranking — {output_qoi}\n[t = {time_label_str}]")
    else:
        ax.set_xlabel("Time- & Domain-Averaged Sobol Index")
        ax.set_title(f"Global Parameter Sensitivity Ranking — {output_qoi}")

    ax.set_xlim(0, 1.0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.legend(loc='lower right', framealpha=0.85)
    ax.grid(True, alpha=0.3, axis='x')
    return True


def plot_sobol_ranking(indices, output_qoi, n_init, output_dir=None, mode="forwardUQ",
                       min_sensitivity=0.01, ax=None, t_interest=None, t_values=None,
                       formats=('png',), dpi=300, paper_mode=True):
    """Single horizontal bar chart ranking parameters by overall Sobol sensitivity."""
    _reset_rcparams(paper_mode=paper_mode)
    if ax is not None:
        _draw_sobol_ranking_frame(ax, indices, output_qoi, min_sensitivity=min_sensitivity,
                                  t_interest=t_interest, t_values=t_values, paper_mode=paper_mode)
        return [ax]

    params = set()
    for k in indices:
        if isinstance(indices[k], dict) and 'ST' in indices[k]:
            params.update(indices[k]['ST'].keys())
    if not params:
        print("  plot_sobol_ranking: no Sobol parameters found.")
        return []

    if paper_mode:
        fig_h = max(2.6, min(4.5, len(params) * 0.28 + 1.0))
        fig, ax = plt.subplots(figsize=(5.2, fig_h))
    else:
        fig_h = max(3.2, min(5.0, len(params) * 0.35 + 1.3))
        fig, ax = plt.subplots(figsize=(6.0, fig_h))

    ok = _draw_sobol_ranking_frame(ax, indices, output_qoi, min_sensitivity=min_sensitivity,
                                  t_interest=t_interest, t_values=t_values, paper_mode=paper_mode)
    if not ok:
        plt.close(fig)
        return []
    plt.tight_layout()

    prefix_mode = "sensitivity" if mode in ("forwardUQ", "sensitivity", None) else mode
    prefix = f"{prefix_mode}_sobol_ranking"
    base_p = output_dir / f"{prefix}_{output_qoi}"
    saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
    plt.close(fig)
    for p in saved_paths:
        print(f"  plot_sobol_ranking: saved {p.name}")
    return saved_paths


def _format_time_tick(val):
    """Format time values for plot tick labels (e.g. 1e5, 5e5, 1e6, or integer years)."""
    try:
        t = float(val)
    except (ValueError, TypeError):
        return str(val)
    if t == 0:
        return "0"
    if abs(t) >= 1e4 or (0 < abs(t) < 0.1):
        s = f"{t:.2e}".replace("+0", "").replace("+", "").replace("-0", "-")
        parts = s.split("e")
        base = parts[0].rstrip("0").rstrip(".")
        return f"{base}e{parts[1]}"
    elif t == int(t):
        return str(int(t))
    else:
        return f"{t:.2g}"


def plot_sobol_heatmap(indices, z_interest, output_qoi, n_init, output_dir,
                       index_types=('ST', 'S1'), min_sensitivity=0, t_start=None,
                       mode="sensitivity", base_config=None, t_values=None, t_interest=None,
                       formats=('png',), dpi=300, paper_mode=True):
    """Heatmap of Sobol indices over time, one per depth and index type.

    min_sensitivity: drop parameters whose max index is below this.
    t_start: drop the time steps before this.
    t_values: array/list of actual time step values in years.
    t_interest: filter columns to these time snapshot(s).
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns the saved file paths.
    """
    _reset_rcparams(paper_mode=paper_mode)
    saved = []

    if t_values is None and hasattr(indices, 't_values'):
        t_values = indices.t_values

    z_list = [z_interest] if isinstance(z_interest, (str, int, float, np.number)) else list(z_interest)
    for z in z_list:
        key = _get_key(z, indices, base_config)
        if key not in indices:
            print(f"  plot_sobol_heatmap: skipping z={z} — key not in indices.")
            continue

        for idx_type in index_types:
            if idx_type not in indices[key]:
                continue

            df_dict = {
                _clean_param_name(param): values.flatten()
                for param, values in indices[key][idx_type].items()
            }
            df      = pd.DataFrame(df_dict).T
            if t_values is not None and len(t_values) == df.shape[1]:
                df.columns = [float(t) for t in t_values]
            df_filt = df.dropna(how='all').fillna(0).clip(lower=0)
            df_filt = df_filt[df_filt.max(axis=1) > min_sensitivity]

            # drop time steps before t_start
            if t_start is not None and len(df_filt.columns) > 0:
                try:
                    col_vals = pd.to_numeric(df_filt.columns, errors='coerce')
                    keep_cols = col_vals >= t_start
                    if keep_cols.any():
                        df_filt = df_filt.loc[:, keep_cols]
                except Exception:
                    pass  # labels are not numbers, keep all

            # filter columns by t_interest if provided
            if t_interest is not None and len(df_filt.columns) > 0:
                try:
                    col_vals = pd.to_numeric(df_filt.columns, errors='coerce').values
                    t_targets = [float(t) for t in (t_interest if isinstance(t_interest, (list, tuple)) else [t_interest])]
                    keep_indices = []
                    for target in t_targets:
                        idx = int(np.argmin(np.abs(col_vals - target)))
                        if idx not in keep_indices:
                            keep_indices.append(idx)
                    keep_cols = df_filt.columns[sorted(keep_indices)]
                    df_filt = df_filt.loc[:, keep_cols]
                except Exception:
                    pass

            if df_filt.empty:
                print(f"  plot_sobol_heatmap: skipping z={z} [{idx_type}] — no sensitivity above {min_sensitivity}.")
                continue

            n_params = len(df_filt)
            if paper_mode:
                fig_h = max(2.6, min(4.5, n_params * 0.28 + 1.1))
                fig, ax = plt.subplots(figsize=(4.8, fig_h))
            else:
                fig_h = max(3.0, min(5.0, n_params * 0.35 + 1.4))
                fig, ax = plt.subplots(figsize=(6.0, fig_h))

            cbar_kws = {'label': f'Sobol {idx_type} index', 'pad': 0.02, 'shrink': 0.9}
            sns.heatmap(df_filt, cmap='magma', ax=ax,
                        cbar_kws=cbar_kws,
                        linewidths=0.1, linecolor='grey')

            # Format colorbar font size
            if ax.collections and ax.collections[0].colorbar:
                cbar = ax.collections[0].colorbar
                cbar.set_label(f'Sobol {idx_type} index')

            try:
                z_label = f"z = {float(z):.1f} m"
            except ValueError:
                z_label = f"location: {str(z).replace('_', ' ')}"
            ax.set_title(f'{idx_type} Sobol indices\n[{z_label}]', fontweight='bold')
            if t_values is not None:
                ax.set_xlabel('Time [years]', labelpad=5)
            else:
                ax.set_xlabel('Time step', labelpad=5)
            ax.set_ylabel('Input parameter', labelpad=5)
            ax.tick_params(axis='both')

            # only every Nth tick label
            n_cols = len(df_filt.columns)
            step = max(1, n_cols // (6 if paper_mode else 10))
            ax.set_xticks(np.arange(0, n_cols, step) + 0.5)
            tick_cols = df_filt.columns[::step]
            formatted_labels = [_format_time_tick(c) for c in tick_cols]
            rot = 0 if n_cols <= 5 else 40
            ha = 'center' if n_cols <= 5 else 'right'
            ax.set_xticklabels(formatted_labels, rotation=rot, ha=ha)

            plt.tight_layout()

            prefix_mode = "sensitivity" if mode in ("forwardUQ", "sensitivity", None) else mode
            prefix = f"{prefix_mode}_sobol"
            base_p = output_dir / f"{prefix}_{idx_type}_{output_qoi}_z{key}"
            saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
            plt.close(fig)
            saved.extend(saved_paths)

            # print the top 5 parameters
            means = df_filt.mean(axis=1).sort_values(ascending=False)
            top_n = min(5, len(means))
            print(f"\n  Top {top_n} parameters ({idx_type}, {z_label}, time-averaged):")
            for rank, (param, val) in enumerate(means.iloc[:top_n].items(), 1):
                print(f"    {rank}. {param:<30s}  {val:.4f}")

    return saved


def plot_distribution(valid_y, y_pred, t_values_array, z, t, output_qoi, n_init, output_dir,
                      qoi_unit="mol/L", mode=None, base_config=None, formats=('png',), dpi=300,
                      paper_mode=True):
    """Histograms of OGS vs surrogate, one panel per (z, t).

    z and t can be single values or lists (rows = depths, columns = times).
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns the saved path, or None if no panel could be drawn.
    """
    _reset_rcparams(paper_mode=paper_mode)
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"

    z_list = [z] if not isinstance(z, (list, tuple, np.ndarray)) else list(z)
    t_raw = t if isinstance(t, (list, tuple, np.ndarray)) else [t]
    t_list = [float(tv) for tv in t_raw]

    n_rows = len(z_list)
    n_cols = len(t_list)

    if paper_mode:
        fig_w = min(6.8, max(2.2 * n_cols + 0.4, 4.0))
        fig_h = max(2.2 * n_rows, 3.0)
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(fig_w, fig_h),
                                 squeeze=False)
    else:
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(5 * n_cols, 4 * n_rows),
                                 squeeze=False)

    any_panel = False
    for ri, z_val in enumerate(z_list):
        key = _get_key(z_val, y_pred, base_config)
        if key not in y_pred:
            print(f"  plot_distribution: skipping z={z_val} — key not in y_pred.")
            for ci in range(n_cols):
                axes[ri][ci].set_visible(False)
            continue
        for ci, t_val in enumerate(t_list):
            t_idx    = int(np.argmin(np.abs(t_values_array - t_val)))
            t_actual = t_values_array[t_idx]
            ax = axes[ri][ci]
            is_forward = (mode is not None and str(mode).lower() in ("forwarduq", "forward_uq", "predictive"))
            if not is_forward and valid_y is not None and key in valid_y:
                ax.hist(valid_y[key][:, t_idx], bins=30, alpha=0.6, color='blue',
                        label='OGS Reference', density=True)
            ax.hist(y_pred[key][:, t_idx], bins=30, alpha=0.6, color='steelblue',
                    label='Surrogate Model', density=True)
            if "flux" not in output_qoi.lower():
                ax.set_xlim(left=0)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.set_xlabel(_resolve_qoi_label(output_qoi, qoi_unit))
            ax.set_ylabel("Density")
            try:
                z_label = f"z = {float(z_val):.1f} m"
            except ValueError:
                z_label = f"location: {str(z_val).replace('_', ' ')}"
            ax.set_title(f"{z_label},  t = {t_actual:.0f} yr")
            ax.tick_params(axis='both')
            ax.legend(loc='best', framealpha=0.85)
            any_panel = True

    if not any_panel:
        plt.close(fig)
        return None

    fig.suptitle(f"Distribution — {output_qoi}")
    plt.tight_layout()

    # filename lists all z and t
    z_tag = "_".join(_get_tag(zv) for zv in z_list)
    t_tag = "_".join(str(int(tv)) for tv in t_list)
    prefix = f"{mode}_distribution" if mode else "distribution"
    base_p = output_dir / f"{prefix}_{output_qoi}_z{z_tag}_t{t_tag}"
    saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
    plt.close(fig)
    return saved_paths


def plot_depth_profile(valid_y, y_pred, t_values_array, base_config, z_interest,
                       output_qoi, n_init, output_dir=None, t=None,
                       layers_colors=None, t_start=None, qoi_unit="mol/L", mode=None, ax=None,
                       formats=('png',), dpi=300, paper_mode=True):
    """Concentration vs depth at fixed times, with the layers in the background.

    t: time or list of times (one file each); None = last time step.
    t_start is accepted but not used here.
    If ax is provided, renders the depth profile at the specified time directly on ax and returns [ax].
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns the saved file paths or [ax].
    """
    _reset_rcparams(paper_mode=paper_mode)
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"
    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    t_arr = np.asarray(t_values_array)

    # t as a list of floats
    if t is None:
        t_list = [t_arr[-1]]
    elif np.isscalar(t):
        t_list = [float(t)]
    else:
        t_list = [float(v) for v in t]

    # depths in y_pred, top to bottom
    z_available = [z for z in z_interest if _get_key(z, y_pred, base_config) in y_pred]
    z_available = sorted(
        z_available,
        key=lambda z: _get_numeric_depth(z, base_config) or 0.0,
        reverse=True   # shallowest first
    )
    if not z_available:
        print("  plot_depth_profile: none of z_interest found in y_pred — skipping.")
        return []

    if ax is not None:
        t_val = t_list[0]
        t_idx = int(np.argmin(np.abs(t_arr - t_val)))
        t_actual = t_arr[t_idx]
        stats = _depth_profile_stats(valid_y, y_pred, z_available, t_idx, base_config, mode=mode)
        x_max = max(stats['p95_surr'].max(),
                    stats['p95_ogs'].max() if stats['has_reference'] else 0)
        x_hi = x_max * 1.5 if x_max > 0 else 1.0
        _draw_depth_profile_frame(
            ax, stats, base_config, z_available, output_qoi, qoi_unit,
            t_actual, x_lim=(0, x_hi), layers_colors=layers_colors, paper_mode=paper_mode,
        )
        return [ax]

    saved = []
    for t_val in t_list:
        t_idx    = int(np.argmin(np.abs(t_arr - t_val)))
        t_actual = t_arr[t_idx]

        stats = _depth_profile_stats(valid_y, y_pred, z_available, t_idx, base_config, mode=mode)

        # x-axis 50% past the max
        x_max = max(stats['p95_surr'].max(),
                    stats['p95_ogs'].max() if stats['has_reference'] else 0)
        x_hi = x_max * 1.5 if x_max > 0 else 1.0

        if paper_mode:
            fig, ax = plt.subplots(figsize=(4.5, 5.5))
        else:
            fig, ax = plt.subplots(figsize=(8, 10))
        _draw_depth_profile_frame(
            ax, stats, base_config, z_available, output_qoi, qoi_unit,
            t_actual, x_lim=(0, x_hi), layers_colors=layers_colors, paper_mode=paper_mode,
        )
        plt.tight_layout()

        prefix = f"{mode}_profile" if mode else "depth_profile"
        base_p = output_dir / f"{prefix}_{output_qoi}_t{int(t_actual)}"
        saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
        plt.close(fig)
        saved.extend(saved_paths)
        for p in saved_paths:
            print(f"  plot_depth_profile: saved {p.name}")

    return saved


def _depth_profile_stats(valid_y, y_pred, z_available, t_idx, base_config, mode=None):
    """Median, 5% and 95% over samples at every depth, for one time index.
    Used by the static plot and the GIF.
    """
    depths      = np.array([_get_numeric_depth(z, base_config) or 0.0 for z in z_available], dtype=float)
    median_surr = np.array([np.median(y_pred[_get_key(z, y_pred, base_config)][:, t_idx]) for z in z_available])
    p05_surr    = np.array([np.percentile(y_pred[_get_key(z, y_pred, base_config)][:, t_idx], 5)  for z in z_available])
    p95_surr    = np.array([np.percentile(y_pred[_get_key(z, y_pred, base_config)][:, t_idx], 95) for z in z_available])

    is_forward = (mode is not None and str(mode).lower() in ("forwarduq", "forward_uq", "predictive"))
    valid_keys = set(valid_y.keys()) if (valid_y is not None and not is_forward) else set()
    ref_keys = [_get_key(z, valid_keys, base_config) for z in z_available] if valid_keys else []
    valid_indices = [i for i, k in enumerate(ref_keys) if k in valid_keys]
    has_reference = len(valid_indices) > 0

    median_ogs = p05_ogs = p95_ogs = depths_ogs = None
    if has_reference:
        depths_ogs = depths[valid_indices]
        matched_keys = [ref_keys[i] for i in valid_indices]

        # Bound t_idx to the number of time steps in valid_y
        first_key = matched_keys[0]
        n_t_val = valid_y[first_key].shape[1] if valid_y[first_key].ndim > 1 else 1
        t_idx_val = min(t_idx, n_t_val - 1)

        median_ogs = np.array([np.median(valid_y[k][:, t_idx_val]) for k in matched_keys])
        p05_ogs    = np.array([np.percentile(valid_y[k][:, t_idx_val], 5)  for k in matched_keys])
        p95_ogs    = np.array([np.percentile(valid_y[k][:, t_idx_val], 95) for k in matched_keys])

    return {
        'depths': depths,
        'depths_ogs': depths_ogs,
        'median_surr': median_surr, 'p05_surr': p05_surr, 'p95_surr': p95_surr,
        'has_reference': has_reference,
        'median_ogs': median_ogs, 'p05_ogs': p05_ogs, 'p95_ogs': p95_ogs,
    }


def _draw_depth_profile_frame(ax, stats, base_config, z_available,
                              output_qoi, qoi_unit, t_actual, x_lim,
                              layers_colors, paper_mode=True):
    """Draw one depth-profile frame (static plot and GIF).

    x_lim is fixed so GIF frames don't jump.
    """
    depths = stats['depths']
    source = _source_of(base_config)
    units_sorted    = sorted(_units_of(base_config).items(), key=lambda x: x[1], reverse=True)
    unit_names_list = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z_list     = [u[1] for u in units_sorted]

    base_fs = matplotlib.rcParams.get('font.size', 8.5)
    fs_layer = max(base_fs - 2.0, 6.5)
    fs_source = max(base_fs - 1.5, 7.0)
    lw_main = matplotlib.rcParams.get('lines.linewidth', 1.5)
    lw_bound = lw_main * 0.5

    # layer background
    z_span = abs(unit_z_list[0] - unit_z_list[-1]) if len(unit_z_list) > 1 else (abs(depths.max() - depths.min()) if len(depths) > 1 else 1.0)
    for i in range(len(unit_z_list) - 1):
        name  = unit_names_list[i + 1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z_list[i], unit_z_list[i + 1]
        ax.axhspan(z_bot, z_top, color=color, alpha=0.25, linewidth=0)
        thick = abs(z_top - z_bot)
        rel_h = thick / z_span if z_span > 0 else 0
        display_name = _format_layer_name(name, max_line_len=16)
        min_rel = 0.055 if "\n" in display_name else 0.035
        if rel_h >= min_rel:
            # x in axes fraction: label stays at the right edge
            font_size = fs_layer if rel_h > 0.07 else max(fs_layer - 1.0, 5.5)
            ax.text(0.98, (z_top + z_bot) / 2, display_name,
                    ha='right', va='center', fontsize=font_size, color='#333333', alpha=0.85,
                    transform=ax.get_yaxis_transform(), clip_on=True)

    # source zone
    if source and source['type'] in ('line', 'point'):
        ax.axhspan(source['end_loc'], source['start_loc'],
                   color='red', alpha=0.25, linewidth=0, label='_nolegend_')
        for spine_y in (source['start_loc'], source['end_loc']):
            ax.axhline(spine_y, color='red', linewidth=1.2, linestyle='--', alpha=0.7)
        ax.annotate('Source zone',
                    xy=(0.02, (source['start_loc'] + source['end_loc']) / 2),
                    xycoords=('axes fraction', 'data'),
                    fontsize=fs_source, color='red', va='center', fontstyle='italic')

    # OGS reference: filled band + median line + confidence bounds (no markers)
    if stats['has_reference']:
        depths_ref = stats.get('depths_ogs')
        if depths_ref is None:
            depths_ref = depths
        ax.fill_betweenx(depths_ref, stats['p05_ogs'], stats['p95_ogs'],
                         color='darkorange', alpha=0.30, zorder=2)
        ax.plot(stats['p05_ogs'], depths_ref, color='darkorange', lw=lw_bound, linestyle=':', alpha=0.7, zorder=3)
        ax.plot(stats['p95_ogs'], depths_ref, color='darkorange', lw=lw_bound, linestyle=':', alpha=0.7, zorder=3)
        ax.plot(stats['median_ogs'], depths_ref,
                '-', color='darkorange', lw=lw_main, alpha=0.9,
                label='OGS Reference (5%–95%)', zorder=4)

    # surrogate band — purple solid fill + median dashed line (no markers)
    ax.fill_betweenx(depths, stats['p05_surr'], stats['p95_surr'],
                     color='purple', alpha=0.25, zorder=2)
    ax.plot(stats['median_surr'], depths,
            '--', dashes=(6, 3), color='purple', lw=lw_main, alpha=0.95,
            label='Surrogate Model (5%–95%)', zorder=5)

    ax.set_xlabel(_resolve_qoi_label(output_qoi, qoi_unit))
    ax.set_ylabel("Depth [m]")
    ax.set_title(f"Depth profile at t = {t_actual:.3g} yr  ({output_qoi})")
    ax.tick_params(axis='both')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)


def plot_depth_profile_gif(valid_y, y_pred, t_values_array, base_config, z_interest,
                           output_qoi, n_init, output_dir, t=None,
                           layers_colors=None, qoi_unit="mol/L",
                           n_interp=8, fps=15, t_start=None, mode=None):
    """Animated depth profile over time (GIF), same style as plot_depth_profile.

    t: times to animate, in order; None = all (after t_start).
    n_interp: blended frames between two time steps.
    fps: frames per second.
    Returns [gif_path], or [] if there is nothing to animate.
    """
    _reset_rcparams()
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"
    from matplotlib.animation import FuncAnimation, PillowWriter

    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    t_arr = np.asarray(t_values_array)

    # time steps to animate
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

    z_available = [z for z in z_interest if _get_key(z, y_pred, base_config) in y_pred]
    z_available = sorted(
        z_available,
        key=lambda z: _get_numeric_depth(z, base_config) or 0.0,
        reverse=True
    )
    if not z_available:
        print("  plot_depth_profile_gif: none of z_interest found in y_pred — skipping.")
        return []

    # nearest available time step, then stats
    key_idx   = [int(np.argmin(np.abs(t_arr - tv))) for tv in key_times]
    key_stats = [_depth_profile_stats(valid_y, y_pred, z_available, ti, base_config, mode=mode) for ti in key_idx]
    key_tact  = [float(t_arr[ti]) for ti in key_idx]

    # one x limit for all frames
    x_max = 0.0
    for s in key_stats:
        x_max = max(x_max, s['p95_surr'].max())
        if s['has_reference']:
            x_max = max(x_max, s['p95_ogs'].max())
    x_lim = (0, x_max * 1.5)

    # blend each pair of key frames with f in [0, 1)
    def _blend(a, b, f):
        out = {'depths': a['depths'], 'has_reference': a['has_reference'] and b['has_reference']}
        if 'depths_ogs' in a:
            out['depths_ogs'] = a['depths_ogs']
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
    frames.append((key_stats[-1], key_tact[-1]))   # last key frame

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

def plot_profile_evolution(valid_y, y_pred, t_values_array, base_config, z_interest,
                           output_qoi, n_init, output_dir, t=None, layers_colors=None,
                           qoi_unit="mol/L", mode=None, scale="linear", sharex=True,
                           z_min=None, z_max=None, formats=('png',), dpi=300, paper_mode=True,
                           xscale=None, xlinthresh=None):
    """Multi-timestep depth profiles in a single figure:
    Stratigraphy column on the left (Panel 1), and clean depth profiles (no background
    shading) across timesteps on the right.

    scale / xscale: 'linear' (default) or 'log' (can be toggled in code/config).
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns list of saved file paths [path].
    """
    if xscale is not None and (scale == "linear" or not scale):
        scale = xscale
    _reset_rcparams(paper_mode=paper_mode)
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"
    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    t_arr = np.asarray(t_values_array)
    if t is None:
        if len(t_arr) <= 4:
            key_times = list(t_arr)
        else:
            indices = [0, len(t_arr) // 2, len(t_arr) - 1]
            key_times = [float(t_arr[i]) for i in indices]
    elif np.isscalar(t):
        key_times = [float(t)]
    else:
        key_times = [float(v) for v in t]

    if not key_times:
        print("  plot_profile_evolution: no timesteps specified — skipping.")
        return []

    # Filter and sort depths
    z_available = [z for z in z_interest if _get_key(z, y_pred, base_config) in y_pred]
    z_available = sorted(
        z_available,
        key=lambda z: _get_numeric_depth(z, base_config) or 0.0,
        reverse=True
    )
    if not z_available:
        print("  plot_profile_evolution: none of z_interest found in y_pred — skipping.")
        return []

    depths_numeric = [_get_numeric_depth(z, base_config) for z in z_available]
    depths_numeric = [d for d in depths_numeric if d is not None]
    if depths_numeric:
        pad = abs(max(depths_numeric) - min(depths_numeric)) * 0.05
        if z_min is None:
            z_min = min(depths_numeric) - pad
        if z_max is None:
            z_max = max(depths_numeric) + pad
    else:
        z_min = z_min if z_min is not None else -1800.0
        z_max = z_max if z_max is not None else 0.0

    # Nearest available timesteps and stats
    key_idx = [int(np.argmin(np.abs(t_arr - tv))) for tv in key_times]
    key_stats = [_depth_profile_stats(valid_y, y_pred, z_available, ti, base_config, mode=mode) for ti in key_idx]
    key_tact = [float(t_arr[ti]) for ti in key_idx]

    from matplotlib.ticker import MaxNLocator, FuncFormatter
    n_cols = len(key_tact) + 1
    if paper_mode:
        fig_width = min(6.8, max(1.35 * n_cols + 0.8, 5.0))
        fig = plt.figure(figsize=(fig_width, 4.2))
        wspace = 0.24
    else:
        fig_width = max(3.4 * n_cols + 1.0, 11.0)
        fig = plt.figure(figsize=(fig_width, 8.5))
        wspace = 0.22

    base_fs = matplotlib.rcParams.get('font.size', 8.5)
    fs_layer = max(base_fs - 2.0, 6.5)
    lw_main = matplotlib.rcParams.get('lines.linewidth', 1.5)
    lw_bound = lw_main * 0.5

    width_ratios = [0.85] + [1.2] * len(key_tact)
    gs = GridSpec(1, n_cols, figure=fig, width_ratios=width_ratios, wspace=wspace)

    # ── Panel 1: Stratigraphy Column ─────────────────────────────────────────
    ax_strat = fig.add_subplot(gs[0, 0])
    units_sorted = sorted(_units_of(base_config).items(), key=lambda x: x[1], reverse=True)
    unit_names_list = [u[0].replace("_bottom", "").replace("_top", "") for u in units_sorted]
    unit_z_list = [u[1] for u in units_sorted]
    source = _source_of(base_config)
    z_span = abs(z_max - z_min) if (z_max is not None and z_min is not None) else (abs(unit_z_list[0] - unit_z_list[-1]) if unit_z_list else 1.0)

    for i in range(len(unit_z_list) - 1):
        name = unit_names_list[i + 1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z_list[i], unit_z_list[i + 1]
        ax_strat.axhspan(z_bot, z_top, xmin=0.04, xmax=0.96,
                         color=color, alpha=0.65, edgecolor='#333333',
                         lw=matplotlib.rcParams.get('axes.linewidth', 0.8), zorder=2)
        if z_bot < z_max and z_top > z_min:
            vis_bot = max(z_bot, z_min)
            vis_top = min(z_top, z_max)
            z_mid = (vis_bot + vis_top) / 2
            layer_thickness = abs(vis_top - vis_bot)
            rel_h = layer_thickness / z_span if z_span > 0 else 0

            display_name = _format_layer_name(name)
            min_rel = 0.055 if "\n" in display_name else 0.035
            if rel_h >= min_rel:
                font_size = fs_layer if rel_h > 0.07 else max(fs_layer - 1.0, 5.5)
                ax_strat.text(0.5, z_mid, display_name,
                              ha='center', va='center', fontsize=font_size, fontweight='normal',
                              color='#111111', alpha=0.9, zorder=4, clip_on=True)

    if source and source.get("start_loc") is not None:
        s_start = source["start_loc"]
        s_end = source.get("end_loc", s_start)
        if s_start != s_end:
            ax_strat.axhspan(min(s_start, s_end), max(s_start, s_end), xmin=0.04, xmax=0.96,
                             color='red', alpha=0.5, zorder=5, label='Source')
        else:
            ax_strat.axhline(s_start, color='red', linestyle='--', lw=2.0, zorder=5, label='Source')

    ax_strat.set_xlim(0, 1)
    ax_strat.set_xticks([])
    ax_strat.set_ylabel("Depth [m]")
    ax_strat.set_title("Stratigraphy", pad=8)
    ax_strat.set_ylim(z_min, z_max)
    ax_strat.tick_params(axis="y")
    ax_strat.grid(axis="y", linestyle=":", color="gray", alpha=0.5)
    for spine in ax_strat.spines.values():
        spine.set_linewidth(matplotlib.rcParams.get('axes.linewidth', 0.8))
    ax_strat.spines["top"].set_visible(False)
    ax_strat.spines["bottom"].set_visible(False)

    # ── Panels 2..N: Clean Depth Profiles across Timesteps ───────────────────
    qoi_type = "Flux" if "flux" in output_qoi.lower() else "Concentration"
    all_p95 = []
    prof_axes = []

    for i, (stats, t_val) in enumerate(zip(key_stats, key_tact)):
        ax = fig.add_subplot(
            gs[0, i + 1],
            sharey=ax_strat,
            sharex=prof_axes[0] if (sharex and prof_axes) else None
        )
        prof_axes.append(ax)

        depths = stats['depths']
        p05 = stats['p05_surr']
        p95 = stats['p95_surr']
        median = stats['median_surr']
        all_p95.append(float(np.nanmax(p95)))

        # Formation boundary guide lines
        for z_b in unit_z_list:
            if z_min <= z_b <= z_max:
                ax.axhline(z_b, color='gray', linestyle='--', linewidth=0.7, alpha=0.45, zorder=1)

        # OGS reference (validation mode)
        if stats['has_reference']:
            depths_ref = stats.get('depths_ogs', depths)
            p05_ref = stats['p05_ogs']
            p95_ref = stats['p95_ogs']
            med_ref = stats['median_ogs']
            all_p95.append(float(np.nanmax(p95_ref)))

            if scale == "log":
                p05_ref = np.clip(p05_ref, 1e-8, None)
                p95_ref = np.clip(p95_ref, 1e-8, None)
                med_ref = np.clip(med_ref, 1e-8, None)

            ax.fill_betweenx(depths_ref, p05_ref, p95_ref,
                             color='darkorange', alpha=0.30, zorder=2, label='OGS 90% CI (5%–95%)')
            ax.plot(stats['p05_ogs'], depths_ref, color='darkorange', lw=0.8, linestyle=':', alpha=0.7, zorder=3)
            ax.plot(stats['p95_ogs'], depths_ref, color='darkorange', lw=0.8, linestyle=':', alpha=0.7, zorder=3)
            ax.plot(med_ref, depths_ref, '-', color='darkorange', lw=lw_main, alpha=0.9,
                    label='OGS Reference', zorder=4)

        # Surrogate band
        if scale == "log":
            floor_val = 1e-8
            p05_plot = np.clip(p05, floor_val, None)
            p95_plot = np.clip(p95, floor_val, None)
            med_plot = np.clip(median, floor_val, None)
            ax.set_xscale("log")
        else:
            p05_plot = p05
            p95_plot = p95
            med_plot = median

        ax.fill_betweenx(depths, p05_plot, p95_plot,
                         color='#8e44ad', alpha=0.25, zorder=2, label='Surrogate 90% CI (5%–95%)')
        ax.plot(med_plot, depths, '--', dashes=(6, 3), color='#6c3483', lw=lw_main, alpha=0.95,
                label='Surrogate Median', zorder=5)

        # Clean timestep title
        if t_val >= 1e4:
            t_str = f"t = {t_val:.1e} yr".replace("e+0", "e").replace("e+", "e").replace(".0e", "e")
        else:
            t_str = f"t = {t_val:g} yr"
        ax.set_title(t_str, pad=8)
        xlabel_str = _resolve_qoi_label(output_qoi, qoi_unit, multiline=paper_mode)
        ax.set_xlabel(xlabel_str, labelpad=5)
        ax.grid(True, which="both" if scale == "log" else "major", linestyle=":", alpha=0.4, zorder=1)
        ax.tick_params(labelleft=False)
        ax.set_ylabel("")

        # Clean x-tick styling
        if scale == "log":
            ax.tick_params(axis='x', pad=4)
        else:
            nb_bins = 2 if paper_mode else 3
            ax.xaxis.set_major_locator(MaxNLocator(nbins=nb_bins, prune=None))
            def _clean_x_fmt(val, pos):
                if abs(val) < 1e-12:
                    return "0"
                s = f"{val:g}"
                return s.replace("e-0", "e-").replace("e+", "e")
            ax.xaxis.set_major_formatter(FuncFormatter(_clean_x_fmt))
            ax.tick_params(axis='x', pad=4)

        for spine in ax.spines.values():
            spine.set_linewidth(matplotlib.rcParams.get('axes.linewidth', 0.8))

    # Standardize x limits if sharex
    if sharex and prof_axes:
        if scale == "log":
            x_min = 1e-7
            x_max = max(all_p95) * 2.0 if (all_p95 and max(all_p95) > 0) else 1e-2
            for ax in prof_axes:
                ax.set_xlim(x_min, x_max)
        else:
            global_max = max(all_p95) if (all_p95 and max(all_p95) > 0) else 1.0
            max_x = global_max * 1.15
            for ax in prof_axes:
                ax.set_xlim(0, max_x)

    # Legend in the last panel
    prof_axes[-1].legend(loc='lower right', framealpha=0.9)

    plt.tight_layout()

    prefix = f"{mode}_profile_evolution" if mode else "profile_evolution"
    base_p = output_dir / f"{prefix}_{output_qoi}"
    saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
    plt.close(fig)
    for p in saved_paths:
        print(f"  plot_profile_evolution: saved {p.name}")
    return saved_paths


# Aliases
plot_depth_profile_grid = plot_profile_evolution
plot_profile_grid = plot_profile_evolution


def plot_surrogate_uncertainty(y_mean, y_std, t_values_array, z_interest,
                               output_qoi, n_init, output_dir=None, qoi_unit="mol/L", base_config=None,
                               formats=('png',), dpi=300, paper_mode=True,
                               xscale="linear", xlinthresh=None, ax=None):
    """Surrogate mean ± std over time for one input sample, per depth.
    paper_mode: True -> normal paper size (Overleaf publication-ready); False -> widescreen.
    Returns the saved file paths or [ax].
    """
    _reset_rcparams(paper_mode=paper_mode)
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"
    saved = []
    z_list = [z_interest] if isinstance(z_interest, (str, int, float, np.number)) else list(z_interest)

    if ax is not None:
        for z in z_list:
            key = _get_key(z, y_mean, base_config)
            if key not in y_mean:
                continue
            mean = y_mean[key][0]   # shape (n_t,)
            std  = y_std[key][0]    # shape (n_t,)
            t_yrs = t_values_array
            ax.plot(t_yrs, mean, color='black', lw=1.5, label='Surrogate mean')
            ax.fill_between(t_yrs, mean - std, mean + std,
                            color='black', alpha=0.15, label='Surrogate ±1σ')
            ax.fill_between(t_yrs, mean - 2*std, mean + 2*std,
                            color='black', alpha=0.07, label='Surrogate ±2σ')
            ax.set_xlabel("Time [years]", fontsize=7.5)
            ax.set_ylabel(_resolve_qoi_label(output_qoi, qoi_unit), fontsize=7.5)
            try:
                z_label = f"z = {float(z):.1f} m"
            except ValueError:
                z_label = _display_name(z)
            ax.set_title(f"Uncertainty at {z_label}", fontsize=8.5)
            ax.legend(loc='best', fontsize=7, framealpha=0.85)
            ax.tick_params(axis='both', labelsize=7)
            _apply_xscale(ax, xscale, xlinthresh=xlinthresh, t_arr=t_yrs)
            ax.grid(True, alpha=0.3)
            return [ax]
        return [ax]
    for z in z_list:
        key = _get_key(z, y_mean, base_config)
        if key not in y_mean:
            print(f"  plot_surrogate_uncertainty: skipping z={z} — key not in prediction.")
            continue

        mean = y_mean[key][0]   # shape (n_t,)
        std  = y_std[key][0]    # shape (n_t,)
        t_yrs = t_values_array

        figsize = (4.8, 3.5) if paper_mode else (10, 5)
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(t_yrs, mean, color='black', label='Surrogate mean')
        ax.fill_between(t_yrs, mean - std, mean + std,
                        color='black', alpha=0.15, label='Surrogate ±1σ')
        ax.fill_between(t_yrs, mean - 2*std, mean + 2*std,
                        color='black', alpha=0.07, label='Surrogate ±2σ')
        ax.set_xlabel("Time [years]")
        ax.set_ylabel(_resolve_qoi_label(output_qoi, qoi_unit))
        try:
            z_label = f"z = {float(z):.1f} m"
        except ValueError:
            z_label = _display_name(z)
        ax.set_title(f"Surrogate prediction uncertainty at {z_label}  ({output_qoi})")
        ax.legend(loc='best', framealpha=0.85)
        ax.tick_params(axis='both')
        _apply_xscale(ax, xscale, xlinthresh=xlinthresh, t_arr=t_yrs)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        base_p = output_dir / f"surrogate_uncertainty_{output_qoi}_z{key}"
        saved_paths = _save_figure(fig, base_p, formats=formats, dpi=dpi)
        plt.close(fig)
        saved.extend(saved_paths)
    return saved


def _draw_map_panel(target, valid_y, y_pred, t_values_array, base_config,
                    z_interest, output_qoi, layers_colors=None, t_start=None,
                    qoi_unit="mol/L", sampled_units=None, mode=None,
                    threshold=None, show_legend=True, show_stratigraphy=True,
                    title=None, yscale="linear", linthresh=None,
                    xscale="linear", xlinthresh=None, share_ylabel=False):
    """Draw one site's panel into target (Figure or SubFigure).

    Stratigraphic column on the left, one time series per depth on the right.
    Used by plot_map_panel and directly by the map comparison figure.
    Returns the depths drawn ([] if none found).
    """
    if qoi_unit is None or (qoi_unit == "mol/L" and "flux" in output_qoi.lower()):
        qoi_unit = "mol/(m²·year)" if "flux" in output_qoi.lower() else "mol/L"
    if layers_colors is None:
        layers_colors = _colors_for(base_config)

    t_arr = np.asarray(t_values_array)
    if t_start is not None:
        t_mask = t_arr >= t_start
        t_arr = t_arr[t_mask]
    else:
        t_mask = np.ones(len(t_arr), dtype=bool)

    z_available = [z for z in z_interest if _get_key(z, y_pred, base_config) in y_pred]
    if not z_available:
        print("  map panel: none of z_interest found in y_pred — skipping.")
        return []

    n_depths = len(z_available)
    is_forward = (mode is not None
                  and str(mode).lower() in ("forwarduq", "forward_uq", "predictive"))

    if show_stratigraphy:
        gs = target.add_gridspec(n_depths, 2, width_ratios=[1, 3.2],
                                 wspace=0.25, hspace=0.55)
        ax_strat = target.add_subplot(gs[:, 0])
        axes = [target.add_subplot(gs[r, 1]) for r in range(n_depths)]
        _draw_strat_column(ax_strat, base_config, layers_colors, z_available,
                           sampled_units)
    else:
        gs = target.add_gridspec(n_depths, 1, hspace=0.55)
        axes = [target.add_subplot(gs[r, 0]) for r in range(n_depths)]
        ax_strat = None

    is_symlog = yscale and str(yscale).lower() in ("symlog", "log")

    for row, z in enumerate(z_available):
        ax = axes[row]
        key = _get_key(z, y_pred, base_config)

        median_surr = np.median(y_pred[key][:, t_mask], axis=0)
        p05_surr = np.percentile(y_pred[key][:, t_mask], 5, axis=0)
        p95_surr = np.percentile(y_pred[key][:, t_mask], 95, axis=0)

        handles, labels = [], []
        has_reference = (not is_forward) and (valid_y is not None) and (key in valid_y)
        if has_reference:
            median_ogs = np.median(valid_y[key][:, t_mask], axis=0)
            p05_ogs = np.percentile(valid_y[key][:, t_mask], 5, axis=0)
            p95_ogs = np.percentile(valid_y[key][:, t_mask], 95, axis=0)
            line_ogs, = ax.plot(t_arr, median_ogs, color='blue', lw=1.0, linestyle='--')
            band_ogs = ax.fill_between(t_arr, p05_ogs, p95_ogs,
                                        color='lightblue', alpha=0.5)
            handles.append((band_ogs, line_ogs))
            labels.append('OGS reference (5%–95%)')

        line_surr, = ax.plot(t_arr, median_surr, color='green', lw=1.0)
        band_surr = ax.fill_between(t_arr, p05_surr, p95_surr,
                                    color='lightgreen', alpha=0.5)
        handles.append((band_surr, line_surr))
        labels.append('Surrogate (5%–95%)')

        # per-panel y range: sites differ by orders of magnitude
        lo = min(p05_surr.min(), 0.0)
        hi = max(p95_surr.max(), 0.0)
        if has_reference:
            lo = min(lo, p05_ogs.min())
            hi = max(hi, p95_ogs.max())

        if is_symlog:
            # Auto-compute linthresh smaller than the minimum active value if not given
            panel_linthresh = linthresh
            if panel_linthresh is None:
                all_abs = np.abs(np.concatenate([p05_surr, p95_surr]))
                if has_reference:
                    all_abs = np.concatenate([all_abs, np.abs(p05_ogs), np.abs(p95_ogs)])
                peak = np.max(all_abs) if len(all_abs) > 0 else 1.0
                active = all_abs[all_abs > 0.005 * peak]
                if len(active) > 0:
                    min_active = np.min(active)
                    panel_linthresh = 10.0 ** (np.floor(np.log10(min_active)) - 1)
                    panel_linthresh = min(panel_linthresh, 1e-8)
                else:
                    panel_linthresh = 1e-8

            ax.set_yscale("symlog", linthresh=panel_linthresh)

            signed = None
            if threshold is not None:
                tv = float(threshold)
                signed = -abs(tv) if ('bottom' in str(z).lower()
                                      or median_surr.mean() < 0) else abs(tv)
                line_thresh = ax.axhline(signed, color='crimson',
                                         linestyle='--', linewidth=1.3)
                handles.append(line_thresh)
                labels.append('Threshold')

                if signed > 0:
                    top_lim = max(hi, signed) * 1.5
                    bot_lim = -panel_linthresh * 0.2
                else:
                    bot_lim = min(lo, signed) * 1.5
                    top_lim = panel_linthresh * 0.2
                ax.set_ylim(bot_lim, top_lim)
            else:
                if hi > 0 and lo >= 0:
                    ax.set_ylim(-panel_linthresh * 0.2, hi * 1.5)
                elif lo < 0 and hi <= 0:
                    ax.set_ylim(lo * 1.5, panel_linthresh * 0.2)
                else:
                    ax.set_ylim(lo * 1.5, hi * 1.5)
        else:
            if threshold is not None:
                tv = float(threshold)
                signed = -abs(tv) if ('bottom' in str(z).lower()
                                      or median_surr.mean() < 0) else abs(tv)
                if signed > 0:
                    hi = max(hi, signed)
                else:
                    lo = min(lo, signed)

            span = hi - lo
            if span <= 0:
                span = abs(hi) or 1.0
            ax.set_ylim(lo - 0.10 * span, hi + 0.15 * span)

            if threshold is not None:
                line_thresh = ax.axhline(signed, color='crimson',
                                         linestyle='--', linewidth=1.3)
                handles.append(line_thresh)
                labels.append('Threshold')

        # Apply xscale (linear, log, symlog)
        _apply_xscale(ax, xscale, xlinthresh=xlinthresh, t_arr=t_arr)

        # a configured unit like "Flux ratio (1/year)" is already a full label
        if qoi_unit and "(" in str(qoi_unit):
            ylabel = str(qoi_unit)
        else:
            qoi_type = "Flux" if "flux" in output_qoi.lower() else "Concentration"
            ylabel = f"{qoi_type} ({qoi_unit})"
        if not (share_ylabel and n_depths > 1):
            ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_title(_display_name(z), fontsize=9, pad=3)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7.5)
        ax.yaxis.get_offset_text().set_fontsize(7)

        # legend on the first row only, placed inside the axes
        if show_legend and row == 0:
            ax.legend(handles=handles, labels=labels,
                      handler_map={tuple: HandlerTuple(ndivide=1)},
                      loc='best',
                      fontsize=7, framealpha=0.85)

        # link this depth on the column to its row
        if show_stratigraphy and ax_strat is not None:
            z_num = _get_numeric_depth(z, base_config)
            if z_num is not None:
                for corner in ((0, 1), (0, 0)):
                    target.add_artist(ConnectionPatch(
                        xyA=(1, z_num), xyB=corner,
                        coordsA="data", coordsB="axes fraction",
                        axesA=ax_strat, axesB=ax,
                        color="black", linestyle="--", alpha=0.35, lw=0.8))
        if row < n_depths - 1:
            ax.set_xticklabels([])

    axes[-1].set_xlabel("Time [years]", fontsize=8, labelpad=2)
    if share_ylabel and n_depths > 1:
        col_idx = 1 if show_stratigraphy else 0
        ax_share = target.add_subplot(gs[:, col_idx], frameon=False)
        ax_share.grid(False)
        ax_share.tick_params(left=False, right=False, top=False, bottom=False,
                             labelleft=False, labelright=False,
                             labeltop=False, labelbottom=False)
        ax_share.set_ylabel(ylabel, fontsize=7.5, labelpad=28)
    if title:
        target.suptitle(title, fontsize=12, y=0.99)

    return z_available


def plot_map_panel(valid_y, y_pred, t_values_array, base_config, z_interest,
                   output_qoi, n_init, output_dir, layers_colors=None,
                   t_start=None, qoi_unit="mol/L", sampled_units=None,
                   mode=None, threshold=None, show_legend=True,
                   show_stratigraphy=True, title=None, dpi=150,
                   formats=('png',), yscale="linear", linthresh=None,
                   xscale="linear", xlinthresh=None, share_ylabel=False):
    """Save one site's map panel as a standalone figure. Returns the paths."""
    _reset_rcparams()

    n_depths = max(len([z for z in z_interest
                        if _get_key(z, y_pred, base_config) in y_pred]), 1)
    figsize = (10.0, 2.6 * n_depths) if show_stratigraphy else (8.5, 2.5 * n_depths)
    fig = plt.figure(figsize=figsize)

    z_available = _draw_map_panel(
        fig, valid_y, y_pred, t_values_array, base_config, z_interest,
        output_qoi, layers_colors=layers_colors, t_start=t_start,
        qoi_unit=qoi_unit, sampled_units=sampled_units, mode=mode,
        threshold=threshold, show_legend=show_legend,
        show_stratigraphy=show_stratigraphy, title=title,
        yscale=yscale, linthresh=linthresh,
        xscale=xscale, xlinthresh=xlinthresh,
    )
    if not z_available:
        plt.close(fig)
        return []

    fig.subplots_adjust(left=0.07, right=0.98, top=0.92 if title else 0.95,
                        bottom=0.15)

    z_tag = "_".join(_get_tag(z) for z in z_available)
    prefix = f"{mode}_map_panel" if mode else "map_panel"
    base_p = output_dir / f"{prefix}_{output_qoi}_z{z_tag}"
    saved = _save_figure(fig, base_p, formats=formats, dpi=dpi)
    plt.close(fig)
    return saved


def _draw_strat_column(ax, base_config, layers_colors, z_available,
                       sampled_units=None):
    """Stratigraphic column for one site."""
    units_sorted = sorted(_units_of(base_config).items(),
                          key=lambda x: x[1], reverse=True)
    unit_names = [u[0].replace("_bottom", "").replace("_top", "")
                  for u in units_sorted]
    unit_z = [u[1] for u in units_sorted]
    z_span = abs(unit_z[0] - unit_z[-1]) if len(unit_z) > 1 else 0

    for i in range(len(unit_z) - 1):
        name = unit_names[i + 1]
        color = layers_colors.get(name, 'grey')
        z_top, z_bot = unit_z[i], unit_z[i + 1]
        ax.fill_betweenx([z_top, z_bot], x1=-1, x2=1,
                         color=color, alpha=0.6, edgecolor='black',
                         linewidth=0.5)
        # skip labels on layers too thin to hold them
        rel_h = abs(z_top - z_bot) / z_span if z_span > 0 else 0
        display_name = _format_layer_name(name)
        min_rel = 0.10 if "\n" in display_name else 0.06
        if rel_h >= min_rel:
            ax.text(0, (z_top + z_bot) / 2, display_name, ha='center',
                    va='center', fontsize=6.5, color='#111111', alpha=0.9,
                    clip_on=True)

    source = _source_of(base_config)
    if source and source['type'] == 'line' and source['start_loc'] != source['end_loc']:
        ax.fill_betweenx([source['start_loc'], source['end_loc']], -1, 1,
                         color='red', alpha=0.4, zorder=5, label='Source')
    elif source and source['type'] in ('line', 'point'):
        ax.plot([-1, 1], [source['start_loc'], source['start_loc']],
                color='red', linestyle='--', linewidth=2, alpha=0.8,
                zorder=5, label='Source')

    ax.set_xlim(-1.5, 1.5)
    ax.set_xticks([])
    if sampled_units:
        for su_key in sampled_units:
            _draw_boundary_marker(ax, su_key, base_config, sampled_units)
    for z in z_available:
        _draw_boundary_marker(ax, z, base_config, sampled_units)
    ax.set_ylabel("Depth [m]", fontsize=7.5)
    ax.set_title("Stratigraphy", fontsize=9)
    ax.tick_params(labelsize=7)
