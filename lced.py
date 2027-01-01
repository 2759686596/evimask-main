import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde


def KDE(kde_data, default_thr=None, minimal_pos=None, min_thr=None, max_thr=None):
    if np.ptp(kde_data) == 0:
        return default_thr
    kde = gaussian_kde(kde_data)
    x_vals = np.linspace(min(kde_data), max(kde_data), 10000)
    kde_vals = kde(x_vals)
    inverted_kde = -kde_vals
    peaks, _ = find_peaks(inverted_kde)
    minima_x = x_vals[peaks]
    minima_x = [x for x in minima_x if min_thr < x < max_thr]
    thr = minima_x[minimal_pos] if len(minima_x) > 0 else default_thr
    return thr


def fuse_global_local(global_response, local_response, global_weight, local_weight):
    """Fuse LCED branches in their shared response scale."""
    weight_sum = float(global_weight) + float(local_weight)
    if weight_sum <= 0:
        raise ValueError("LCED global/local weights must have a positive sum")
    return (
        float(global_weight) * np.asarray(global_response, dtype=np.float32)
        + float(local_weight) * np.asarray(local_response, dtype=np.float32)
    ) / weight_sum
