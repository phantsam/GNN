# src/utils/derivative.py

import numpy as np


def poly_derivative(T_pts, ZT_pts, deg=2):
    assert len(T_pts) == len(ZT_pts)

    if len(T_pts) >= deg + 1:
        coeffs = np.polyfit(T_pts, ZT_pts, deg=deg)
        return np.polyval(np.polyder(coeffs), T_pts)
    else:
        slope = ((ZT_pts[-1] - ZT_pts[0]) /
                 (T_pts[-1] - T_pts[0] + 1e-6))
        return np.full_like(T_pts, slope, dtype=float)


def compute_dZT_loss_weight(num_T):
    if num_T < 2:
        return 0.0
    return min(1.0, num_T / 5.0)


def has_dense_T_coverage(T_pts, max_gap=100.0):
    if len(T_pts) < 2:
        return False

    T_sorted = np.sort(T_pts)
    gaps = np.diff(T_sorted)
    return bool(gaps.min() <= max_gap)