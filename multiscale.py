"""Cross-lookback agreement and dispersion, using complete sets only."""
import numpy as np
import pandas as pd


def compute_multiscale(features, persistence_windows, momentum_windows, fmi_horizons):
    out = pd.DataFrame(index=features.index)
    def stats(prefix, columns, center):
        if not columns:
            return
        x = features[columns]
        complete = x.notna().all(axis=1)
        out[f'{prefix}_mean'] = x.mean(axis=1).where(complete)
        out[f'{prefix}_dispersion'] = x.std(axis=1, ddof=0).where(complete)
        # Signed agreement: +1 all positive, -1 all negative, 0 balanced/neutral.
        out[f'{prefix}_alignment'] = np.sign(x-center).mean(axis=1).where(complete)
        out[f'{prefix}_spread'] = (x.iloc[:,0]-x.iloc[:,-1]).where(complete)
    p = sorted(persistence_windows)
    m = sorted(momentum_windows)
    f = sorted(fmi_horizons)
    stats('multiscale_hurst', [f'hurst_smoothed_{w}' for w in p], .5)
    stats('multiscale_momentum', [f'price_velocity_{w}' for w in m], 0)
    stats('multiscale_fmi', [f'fmi_{w}_{h}' for w,h in f], 0)
    return out
