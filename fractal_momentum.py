"""Experimental persistence-adjusted, volatility-normalized momentum."""
import numpy as np
import pandas as pd


def compute_fmi(features, horizons, annualization=252):
    """horizons: (momentum days, Hurst lookback days) pairs.

    Uses matching trailing volatility window and smoothed H. Missing or
    out-of-range H and zero volatility yield NaN; no clipping or imputation.
    """
    out = pd.DataFrame(index=features.index)
    for w, h in horizons:
        if w < 2 or h < 1 or annualization <= 0:
            raise ValueError('Invalid FMI parameters')
        suffix = f'{w}_{h}'
        sigma = features[f'volatility_{w}'] / np.sqrt(annualization)
        z = features[f'price_velocity_{w}'] * np.sqrt(w) / sigma.where(sigma > 1e-12)
        hurst = features[f'hurst_smoothed_{h}']
        valid = hurst.between(0, 1)
        out[f'momentum_z_{suffix}'] = z
        out[f'fmi_{suffix}'] = z * (2 * hurst.where(valid) - 1)
    return out
