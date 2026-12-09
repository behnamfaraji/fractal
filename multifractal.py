"""Generalized Hurst exponent and simple multifractal diagnostics."""
import numpy as np
import pandas as pd


def _q_label(q):
    s = str(q).replace('.', 'p')
    return s


def estimate_generalized_hurst(log_prices, lags, q_values):
    """Return {q: (H(q), R2(q))} using the generalized Hurst method.

    For each q and lag tau, compute
        S_q(tau) = (mean(|x(t+tau)-x(t)|^q))^(1/q)
    and fit log S_q(tau) versus log tau.
    """
    x = np.asarray(log_prices, dtype=float)
    lags = np.asarray(lags, dtype=int)
    q_values = np.asarray(q_values, dtype=float)
    if len(lags) < 3 or len(set(lags)) != len(lags) or min(lags) < 1 or max(lags) > len(x)//4:
        raise ValueError('Use >=3 unique positive lags, max <= window//4')
    if np.any(q_values <= 0) or len(q_values) < 2:
        raise ValueError('Use at least two positive q values')
    if not np.isfinite(x).all():
        return {float(q): (np.nan, np.nan) for q in q_values}
    increments = [np.abs(x[k:] - x[:-k]) for k in lags]
    out = {}
    u = np.log(lags)
    for q in q_values:
        s = np.array([(np.mean(inc**q))**(1.0/q) for inc in increments], dtype=float)
        if np.any(s <= 1e-12) or not np.isfinite(s).all():
            out[float(q)] = (np.nan, np.nan)
            continue
        y = np.log(s)
        h, intercept = np.polyfit(u, y, 1)
        ss = np.sum((y-y.mean())**2)
        r2 = 1 - np.sum((y-(h*u+intercept))**2)/ss if ss > 1e-20 else np.nan
        out[float(q)] = (float(h), float(r2))
    return out


def compute_multifractal(log_price, windows, lags, q_values=(0.5, 1, 2, 3, 4, 5), step=5):
    if step < 1:
        raise ValueError('step must be positive')
    out = pd.DataFrame(index=log_price.index)
    values = log_price.to_numpy(dtype=float)
    q_values = tuple(float(q) for q in q_values)
    for w in windows:
        if w < 8 or max(lags) > w//4:
            raise ValueError(f'Lags too large for multifractal window {w}')
        H = {q: np.full(len(values), np.nan) for q in q_values}
        R = {q: np.full(len(values), np.nan) for q in q_values}
        width = np.full(len(values), np.nan)
        slope = np.full(len(values), np.nan)
        curvature = np.full(len(values), np.nan)
        mean_h = np.full(len(values), np.nan)
        for i in range(w-1, len(values)):
            stats = estimate_generalized_hurst(values[i-w+1:i+1], lags, q_values)
            hs = []
            for q in q_values:
                hq, r2 = stats[q]
                H[q][i] = hq
                R[q][i] = r2
                hs.append(hq)
            hs = np.asarray(hs, dtype=float)
            if np.isfinite(hs).all():
                width[i] = float(np.max(hs) - np.min(hs))
                mean_h[i] = float(np.mean(hs))
                slope[i] = float(np.polyfit(q_values, hs, 1)[0])
                coeff = np.polyfit(q_values, hs, 2)
                curvature[i] = float(coeff[0])
        for q in q_values:
            label = _q_label(q)
            out[f'mf_hq_{w}_q{label}'] = H[q]
            out[f'mf_hq_r2_{w}_q{label}'] = R[q]
        width_s = pd.Series(width, index=out.index)
        velocity = width_s.diff(step)/step
        out[f'mf_mean_h_{w}'] = mean_h
        out[f'mf_width_{w}'] = width
        out[f'mf_width_velocity_{w}'] = velocity
        out[f'mf_width_acceleration_{w}'] = velocity.diff(step)/step
        out[f'mf_slope_{w}'] = slope
        out[f'mf_curvature_{w}'] = curvature
    return out
