"""Finite-sample Gaussian random-walk reference, not a confidence interval for H."""
from functools import lru_cache
import numpy as np
import pandas as pd

@lru_cache(maxsize=64)
def null_distribution(window, lags, simulations, seed):
    if simulations < 200 or len(lags)<3 or min(lags)<1 or max(lags)>window//4 or len(set(lags))!=len(lags):
        raise ValueError('Invalid confidence settings')
    rng = np.random.default_rng(np.random.SeedSequence([seed, window]))
    u = np.log(lags); u = u-u.mean()
    slopes=[]
    for start in range(0, simulations, 256):
        x=np.cumsum(rng.standard_normal((min(256,simulations-start),window)),axis=1)
        y=np.log(np.stack([np.std(x[:,k:]-x[:,:-k],axis=1,ddof=1) for k in lags],axis=1))
        slopes.extend(y@u/(u@u))
    return np.sort(slopes)


def compute_confidence(features, windows, lags, simulations=4000, seed=42, alpha=.05, min_r2=.85, prefix=''):
    if not 0<alpha<1 or not 0<=min_r2<=1:
        raise ValueError('Invalid alpha or fit threshold')
    out={}
    for w in windows:
        ref=null_distribution(w,tuple(lags),simulations,seed)
        h=features[f'{prefix}hurst_{w}']; fit=features[f'{prefix}hurst_r2_{w}']
        valid=np.isfinite(h)
        lower=(np.searchsorted(ref,h,side='right')+1)/(len(ref)+1)
        upper=(len(ref)-np.searchsorted(ref,h,side='left')+1)/(len(ref)+1)
        p=pd.Series(np.minimum(1,2*np.minimum(lower,upper)),index=h.index).where(valid)
        lo,hi=np.quantile(ref,[alpha/2,1-alpha/2])
        status=pd.Series('Unavailable',index=h.index)
        status.loc[valid]='Inconclusive'
        status.loc[valid & ((fit<min_r2)|~np.isfinite(fit))]='Weak scaling fit'
        eligible=valid & (fit>=min_r2) & h.between(0,1)
        status.loc[valid & ~h.between(0,1)]='Outside model range'
        status.loc[eligible & (p<=alpha) & (h>hi) & (h>.5)]='Persistent evidence'
        status.loc[eligible & (p<=alpha) & (h<lo) & (h<.5)]='Anti-persistent evidence'
        for key,val in [('null_low',pd.Series(lo,index=h.index).where(valid)),('null_high',pd.Series(hi,index=h.index).where(valid)),('null_p',p),('evidence',status)]:
            out[f'{prefix}hurst_{key}_{w}']=val
    return pd.DataFrame(out,index=features.index)
