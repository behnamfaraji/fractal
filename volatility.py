"""Trailing realized volatility and volatility persistence features."""
import numpy as np
import pandas as pd
from persistence import compute_persistence


def compute_volatility(log_return, windows, step=5, annualization=252,
                       persistence_windows=(), lags=(1, 2, 3, 5, 7, 10, 15),
                       smoothing=5):
    """Return date-aligned annualized volatility, derivatives and optional H.

    Volatility is expressed as a decimal (0.20 = 20% annualized).
    Derivatives are per trading observation. Volatility H is estimated
    on cumulative centered-in-difference absolute returns: the cumulative
    sum of |r|, with the existing estimator removing mean increments via
    standard deviation. This measures scaling of aggregated magnitudes,
    not the roughness of the absolute-return level itself.
    """
    if step < 1 or not np.isfinite(annualization) or annualization <= 0:
        raise ValueError('step and annualization must be positive')
    if any(w < 2 for w in windows):
        raise ValueError('Volatility windows must contain at least two returns')
    out = pd.DataFrame(index=log_return.index)
    for w in windows:
        sigma = log_return.rolling(w, min_periods=w).std(ddof=1) * np.sqrt(annualization)
        velocity = sigma.diff(step) / step
        out[f'volatility_{w}'] = sigma
        out[f'volatility_velocity_{w}'] = velocity
        out[f'volatility_acceleration_{w}'] = velocity.diff(step) / step
    if persistence_windows:
        # Integrate magnitudes separately within uninterrupted valid segments.
        # A missing return resets the profile; no missing value is imputed.
        magnitude = log_return.abs().where(np.isfinite(log_return))
        profile = magnitude.groupby(magnitude.isna().cumsum()).cumsum()
        features = compute_persistence(profile, persistence_windows, lags, step, smoothing)
        out = pd.concat([out, features.add_prefix('volatility_')], axis=1,
                        verify_integrity=True)
    return out
