import numpy as np
import pandas as pd

def hurst_exponent(prices, lags=None):
    x = np.log(np.asarray(prices, dtype=float))
    lags = np.arange(2, 51) if lags is None else np.asarray(lags)
    pairs = [(k, np.std(x[k:]-x[:-k], ddof=1)) for k in lags if 0 < k < len(x)-1]
    pairs = [(k,s) for k,s in pairs if np.isfinite(s) and s > 0]
    if len(pairs) < 3: return np.nan, np.nan
    a,b = np.log(np.asarray(pairs).T)
    h,c = np.polyfit(a,b,1)
    total = np.sum((b-b.mean())**2)
    return h, 1-np.sum((b-h*a-c)**2)/total if total > 0 else np.nan

def rolling_hurst(prices, config):
    result = {}
    for w in config.windows:
        lags = np.arange(2, min(51, (min(config.windows) if config.common_lags else w)//5+1))
        result[w] = prices.rolling(w).apply(lambda x: hurst_exponent(x,lags)[0], raw=True)
    return pd.DataFrame(result)
