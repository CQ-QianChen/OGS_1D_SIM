"""
plots.py - Reusable plotting functions for OGS surrogate post-processing.

Functions:
    plot_scatter        – surrogate prediction vs OGS output scatter at a given time step
    plot_timeseries     – stratigraphic column + concentration time series with uncertainty bands
    plot_sobol_heatmap  – Sobol sensitivity index heatmap over time
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import seaborn as sns
import pandas as pd


# Default geological layer colours for the stratigraphic column
LAYERS_COLORS = {
    'Quaternary': 'peru',
    'Tertiary': 'tan',
    'Jurassic_Upper': 'seagreen',
    'Jurassic_Middle_sequence1': 'mediumaquamarine',
    'Jurassic_Middle_sequence2': 'turquoise',
    'Opalinus_Clay': 'lemonchiffon',
    'Jurassic_Lower_sequence1': 'steelblue',
    'Jurassic_Lower_sequence2': 'cornflowerblue',
    'Keuper_sequence3': 'rosybrown',
    'Muschelkalk_Lower': 'lightsteelblue',
}


def _reset_rcparams():
    """Reset matplotlib rcParams to defaults and disable LaTeX rendering."""
    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    matplotlib.rcParams['text.usetex'] = False


def plot_scatter(valid_y, y_pred, val_metrics, output_qoi, n_init, output_dir, time_idx=-1):
    """
    Scatter plot of surrogate prediction vs OGS output at a single time step.

    Args:
        valid_y     : dict keyed by str(z) — OGS validation outputs, shape (n_val, n_t)
        y_pred      : dict keyed by str(z) — surrogate predictions, shape (n_val, n_t)
        val_metrics : dict returned by validation.validation_error()
        output_qoi  : str, e.g. 'I-129'
        n_init      : int, number of training points (used in filename)
        output_dir  : Path, directory where PNG is saved
        time_idx    : int, time step index to plot (default -1 = last)

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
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
        t_label = 'last' if time_idx == -1 else str(time_idx)
        ax.set_xlabel("OGS output")
        ax.set_ylabel("Surrogate prediction")
        ax.set_title(f"Scatter at t={t_label}  |  z={key}  |  R²={r2_t:.3f}  MSE={mse_t:.2e}")
        ax.legend()
        plt.tight_layout()
        path = output_dir / f"scatter_{output_qoi}_z{key}_{n_init}TP.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
    return saved


def plot_timeseries(valid_y, y_pred, t_values_array, base_config, z_interest,
                    output_qoi, n_init, output_dir, layers_colors=None):
    """
    Stratigraphic column + concentration time series with OGS and surrogate uncertainty bands.

    Args:
        valid_y        : dict keyed by str(z) — OGS validation outputs, shape (n_val, n_t)
        y_pred         : dict keyed by str(z) — surrogate predictions, shape (n_val, n_t)
        t_values_array : 1D array of time values
        base_config    : dict loaded from config_python_bc.yaml (needs 'units' and 'source' keys)
        z_interest     : list of float depths to plot
        output_qoi     : str, e.g. 'I-129'
        n_init         : int, number of training points (used in filename)
        output_dir     : Path, directory where PNG is saved
        layers_colors  : dict mapping layer name to colour (defaults to LAYERS_COLORS)

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
    if layers_colors is None:
        layers_colors = LAYERS_COLORS
    source = base_config['source']
    saved = []

    for z in z_interest:
        key = str(float(z))
        if key not in y_pred:
            print(f"  plot_timeseries: skipping z={z} — key not in y_pred.")
            continue

        mean_surr = np.mean(y_pred[key], axis=0)
        std_surr  = np.std(y_pred[key], axis=0)
        mean_ogs  = np.mean(valid_y[key], axis=0)
        std_ogs   = np.std(valid_y[key], axis=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10),
                                        gridspec_kw={'width_ratios': [1, 3]})

        # Left: stratigraphic column
        units_sorted    = sorted(base_config['units'].items(), key=lambda x: x[1], reverse=True)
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

        if source['type'] == 'line':
            ax1.plot([0, 0], [source['start_loc'], source['end_loc']],
                     lw=4, color='red', alpha=0.5, label='Source')

        ax1.axhline(z, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax1.set_xlim(-1.5, 1.5)
        ax1.set_xticks([])
        ax1.set_ylabel("Depth [m]")
        ax1.set_title("Stratigraphy")

        # Right: time series
        t_yrs = t_values_array
        ax2.plot(t_yrs, mean_ogs, color='blue', lw=2, label='OGS mean')
        ax2.fill_between(t_yrs, mean_ogs - std_ogs, mean_ogs + std_ogs,
                         color='blue', alpha=0.15, label='OGS ±1σ')
        ax2.plot(t_yrs, mean_surr, color='black', lw=2, linestyle='--', label='Surrogate mean')
        ax2.fill_between(t_yrs, mean_surr - std_surr, mean_surr + std_surr,
                         color='black', alpha=0.10, label='Surrogate ±1σ')
        ax2.set_xlabel("Time [years]")
        ax2.set_ylabel("Concentration")
        ax2.set_title(f"Concentration at depth {float(z):.1f} m")
        ax2.legend(loc='upper right', fontsize=11)
        ax2.set_xticks(np.arange(0, t_yrs.max() + 1e5, 1e5))
        ax2.grid(True, alpha=0.3)

        # Connection lines from depth marker to plot edges
        con1 = ConnectionPatch(xyA=(1, z), xyB=(0, 1), coordsA='data', coordsB='axes fraction',
                               axesA=ax1, axesB=ax2, color='black', linestyle='--', alpha=0.4)
        con2 = ConnectionPatch(xyA=(1, z), xyB=(0, 0), coordsA='data', coordsB='axes fraction',
                               axesA=ax1, axesB=ax2, color='black', linestyle='--', alpha=0.4)
        fig.add_artist(con1)
        fig.add_artist(con2)

        plt.tight_layout(w_pad=2.0)
        plt.subplots_adjust(wspace=0.35)

        path = output_dir / f"timeseries_{output_qoi}_z{key}_{n_init}TP.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)
    return saved


def plot_sobol_heatmap(indices, z_interest, output_qoi, n_init, output_dir,
                       index_types=('ST', 'S1'), min_sensitivity=0.01):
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

    Returns:
        list of Path: saved file paths
    """
    _reset_rcparams()
    saved = []

    for z in z_interest:
        key = str(float(z))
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
            df_filt = df.dropna(how='all').fillna(0)
            df_filt = df_filt[df_filt.max(axis=1) > min_sensitivity]

            fig, ax = plt.subplots(figsize=(14, max(6, len(df_filt) * 0.5 + 2)))
            sns.heatmap(df_filt, cmap='magma', ax=ax,
                        cbar_kws={'label': f'Sobol {idx_type} index'},
                        linewidths=0.1, linecolor='grey')
            ax.set_title(f'Temporal evolution of {idx_type} Sobol indices  [z={key} m]', fontsize=14)
            ax.set_xlabel('Time step')
            ax.set_ylabel('Input parameter')
            plt.tight_layout()

            path = output_dir / f"sobol_{idx_type}_{output_qoi}_z{key}_{n_init}TP.png"
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            saved.append(path)
    return saved
