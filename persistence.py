import numpy as np
import pandas as pd


def estimate_hurst(log_prices, lags):
    """Fit log(std of lagged log-price differences) versus log(lag).
    Returns (H, scaling R²). Does not clip estimates or imply significance.
    """
    x = np.asarray(log_prices, dtype=float)
    lags = np.asarray(lags, dtype=int)
    if len(lags) < 3 or len(set(lags)) != len(lags) or min(lags) < 1 or max(lags) > len(x)//4:
        raise ValueError('Use >=3 unique positive lags, max <= window//4')
    if not np.isfinite(x).all():
        return np.nan, np.nan
    s = np.array([np.std(x[k:] - x[:-k], ddof=1) for k in lags])
    if np.any(s <= 1e-12) or not np.isfinite(s).all():
        return np.nan, np.nan
    u, y = np.log(lags), np.log(s)
    h, intercept = np.polyfit(u, y, 1)
    ss = np.sum((y-y.mean())**2)
    r2 = 1 - np.sum((y-(h*u+intercept))**2)/ss if ss > 1e-20 else np.nan
    return float(h), float(r2)


def compute_persistence(log_price, windows, lags, step=5, smoothing=5):
    if step < 1 or smoothing < 1:
        raise ValueError('step and smoothing must be positive')
    out = pd.DataFrame(index=log_price.index)
    values = log_price.to_numpy(dtype=float)
    for w in windows:
        if w < 4 or max(lags) > w//4:
            raise ValueError(f'Lags too large for window {w}')
        h = np.full(len(values), np.nan)
        r2 = h.copy()
        for i in range(w-1, len(values)):
            h[i], r2[i] = estimate_hurst(values[i-w+1:i+1], lags)
        raw = pd.Series(h, index=out.index)
        smooth = raw.rolling(smoothing, min_periods=smoothing).mean()
        velocity = smooth.diff(step)/step
        out[f'hurst_{w}'] = raw
        out[f'hurst_r2_{w}'] = r2
        out[f'hurst_smoothed_{w}'] = smooth
        out[f'hurst_velocity_{w}'] = velocity
        out[f'hurst_acceleration_{w}'] = velocity.diff(step)/step
    return out
