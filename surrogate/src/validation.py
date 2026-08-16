"""File estimates validation criteria for surrogate models, and saves the results in a dictionary. 
"""

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score #, 
try: 
    from sklearn.metrics import root_mean_squared_error
except: 
    pass
import scipy

def validation_error(true_y, sim_y, sim_std=None, std_metrics=False):
    """
    Estimates different evaluation (validation) criteria for a surrogate model, for each output location. Results for
    each output type are saved under different keys in a dictionary.
    Args:
        true_y: array [mc_valid, n_obs]
            simulator outputs for valid_samples
        sim_y: dict, with an array [mc_valid, n_obs] for each output type.
            surrogate/emulator's outputs for valid_samples.
        sim_std: dict, with an array [mc_valid, n_obs] for each output type.
            Surrogate/emulator standar deviation
        std_metrics: bool
            True to estimate error-based validation criteria. Default is False

    Returns: dict
        with validation criteria, a key for each criteria, and a subkey for each output type

    ToDo: add as part of MyGeneralGPR class, and the outputs are a dictionary, with output type as a key.
    """
    criteria_dict = {'rmse': dict(),
                        'mse': dict(),
                        'nse': dict(),
                        'r2': dict(),
                        'pearson_r': dict(),
                        'mean_error': dict(),
                        'std_error': dict()}

    if std_metrics:
        criteria_dict['norm_error'] = dict()
        criteria_dict['P95'] = dict()
        criteria_dict['DS'] = dict()

    for i, key in enumerate(sim_y):
        sm_out = sim_y[key]
        try:
            sm_std = sim_std[key]
        except: 
            sim_std = None
            std_metrics = False

        # RMSE
        try: 
            criteria_dict['rmse'][key] = root_mean_squared_error(y_true=true_y[key],
                                                                            y_pred=sm_out,
                                                                            multioutput='raw_values')
        except: 
            criteria_dict['rmse'][key] = mean_squared_error(y_true=true_y[key],
                                                            y_pred=sm_out,
                                                            multioutput='raw_values', 
                                                            squared=False)
        # MSE
        criteria_dict['mse'][key] = mean_squared_error(y_true=true_y[key],
                                                                        y_pred=sm_out,
                                                                        multioutput='raw_values')
        # NSE
        criteria_dict['nse'][key] = r2_score(y_true=true_y[key],
                                                                y_pred=sm_out,
                                                                multioutput='raw_values')
        # Mean errors
        criteria_dict['mean_error'][key] = np.abs(
            np.mean(true_y[key], axis=0) - np.mean(sm_out, axis=0)) / np.mean(true_y[key], axis=0)

        criteria_dict['std_error'][key] = np.abs(
            np.std(true_y[key], axis=0) - np.std(sm_out, axis=0)) / np.std(true_y[key], axis=0)

        # R2 score (coefficient of determination)
        criteria_dict['r2'][key] = r2_score(y_true=true_y[key],
                                            y_pred=sm_out,
                                            multioutput='raw_values')

        # Pearson correlation coefficient R
        criteria_dict['pearson_r'][key] = np.zeros(sm_out.shape[1])
        for j in range(sm_out.shape[1]):
            criteria_dict['pearson_r'][key][j] = np.corrcoef(true_y[key][:, j], sm_out[:, j])[0, 1]

        # Norm error
        if std_metrics and sim_std is not None:
            upper_ci = sm_out + (1.96 * sm_std)
            lower_ci = sm_out - (1.96 * sm_std)

            # Normalized error
            ind_val = np.divide(np.subtract(sm_out, true_y[key]), sm_std)
            criteria_dict['norm_error'][key] = np.mean(ind_val ** 2, axis=0)

            # P95
            p95 = np.where((true_y[key] <= upper_ci) & (
                    true_y[key] >= lower_ci), 1, 0)
            criteria_dict['P95'][key] = np.mean(p95, axis=0)

            # Dawid Score (https://www.jstor.org/stable/120118)
            criteria_dict['DS'][key] = np.mean(((np.subtract(sm_out, true_y[key]) ** 2) / (sm_std ** 2)) + np.log(sm_std ** 2), axis=0)

    return criteria_dict

def pooled_validation_error(true_y, sim_y):
    """
    Pooled (micro-averaged) counterpart to validation_error(). Instead of computing a ratio-based
    criterion independently per output location/time step and then averaging the finished ratios
    (which lets a near-zero denominator at one location dominate the average), this sums the
    numerator and denominator separately across all locations and divides once. Every location is
    still included, but a location with no variance/signal (e.g. an early time step where the true
    value is exactly zero everywhere) can no longer explode the result — it contributes ~0 to both
    the numerator and denominator instead of being weighted equally with informative locations.
    Args:
        true_y: dict, with an array [mc_valid, n_obs] for each output type.
        sim_y: dict, with an array [mc_valid, n_obs] for each output type.

    Returns: dict
        with pooled validation criteria, a key for each criterion, and a subkey for each output type.
        Each value is a single scalar (unlike validation_error, which returns one value per n_obs).
    """
    criteria_dict = {'r2_pooled': dict(), 'rmse_pooled': dict(), 'nrmse_range': dict(),
                      'mean_error_pooled': dict(), 'std_error_pooled': dict()}

    for key in sim_y:
        t = np.asarray(true_y[key])
        p = np.asarray(sim_y[key])
        res = t - p
        ss_res = np.sum(res ** 2, axis=0)
        ss_tot = np.sum((t - t.mean(axis=0)) ** 2, axis=0)

        criteria_dict['r2_pooled'][key] = 1.0 - ss_res.sum() / ss_tot.sum()
        criteria_dict['rmse_pooled'][key] = np.sqrt(np.mean(res ** 2))

        field_range = t.max() - t.min()
        criteria_dict['nrmse_range'][key] = criteria_dict['rmse_pooled'][key] / field_range

        mean_t, mean_p = t.mean(axis=0), p.mean(axis=0)
        std_t, std_p = t.std(axis=0), p.std(axis=0)
        criteria_dict['mean_error_pooled'][key] = np.abs(mean_t - mean_p).sum() / np.abs(mean_t).sum()
        criteria_dict['std_error_pooled'][key] = np.abs(std_t - std_p).sum() / std_t.sum()

    return criteria_dict

def save_valid_criteria(new_dict, old_dict, x_):
    """
    Saves the validation criteria for the current iteration (n_tp) to an existing dictionary, so we can have the
    results for all iterations in the same file. Each dictionary has a dictionary for each validation criteria.
    Each validation criteria has a key for each output type, which corresponds to a vector with n_loc, one value for
    each output value.
    Args:
        new_dict: Dict
            with the validation criteria for the current iteration
        old_dict: Dict
            With the validation criteria for all the previous iterations, including a key for N_tp, which saves
            the number of iteration.
        x_: int
            number associated to the current iteration (e.g. number of TP in sequential sampling, number of KL coefficients considered)

    Returns: dict, with the old dictionary, with the
    """

    if len(old_dict) == 0:
        old_dict = dict(new_dict)
        old_dict['X'] = [x_]
    else:
        for key in old_dict:
            if key == 'X':
                old_dict[key].append(x_)
            else:
                for out_type in old_dict[key]:
                    old_dict[key][out_type] = np.vstack((old_dict[key][out_type], new_dict[key][out_type]))

    return old_dict