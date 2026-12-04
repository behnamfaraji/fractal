
import numpy as np
import pandas as pd

def hurst_exponent(prices, lags=None):
    """
    Estimate H using log-price increment scaling.
    Returns H, R-squared, and scaling data.
    """
    prices = pd.Series(prices).dropna()
    prices = prices[prices > 0]
    x = np.log(prices.to_numpy())

    if lags is None:
        lags = np.arange(2, 51)

    lags = np.asarray(lags, dtype=int)
    lags = lags[(lags > 0) & (lags < len(x))]

    fluctuations = []
    valid_lags = []

    for lag in lags:
        differences = x[lag:] - x[:-lag]
        sigma = np.std(differences, ddof=1)

        if sigma > 0 and np.isfinite(sigma):
            valid_lags.append(lag)
            fluctuations.append(sigma)

    if len(valid_lags) < 3:
        raise ValueError("Insufficient data for estimation")

    log_lags = np.log(valid_lags)
    log_fluctuations = np.log(fluctuations)

    slope, intercept = np.polyfit(
        log_lags, log_fluctuations, 1
    )

    fitted = slope * log_lags + intercept
    ss_res = np.sum((log_fluctuations - fitted)**2)
    ss_tot = np.sum(
        (log_fluctuations - log_fluctuations.mean())**2
    )
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return slope, r_squared, valid_lags, fluctuations
