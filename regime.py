"""Trailing descriptive regime rules; labels are not predictions or probabilities."""
import numpy as np
import pandas as pd


def compute_regimes(features, horizons, persistence_windows, annualization=252, neutral_z=.25, derivative_step=5, change_fraction=.10):
    if annualization<=0 or neutral_z<0 or derivative_step<1 or change_fraction<0:
        raise ValueError('Invalid regime settings')
    out={}
    for w in horizons:
        v=features[f'price_velocity_{w}']; a=features[f'price_acceleration_{w}']
        sigma=features.get(f'volatility_{w}',pd.Series(np.nan,index=v.index)) / np.sqrt(annualization)
        vv=features.get(f'volatility_velocity_{w}',pd.Series(np.nan,index=v.index))
        z=v*np.sqrt(w)/sigma.where(sigma>1e-12)
        az=a*derivative_step*np.sqrt(w)/sigma.where(sigma>1e-12)
        valid=np.isfinite(z)&np.isfinite(az)
        label=pd.Series('Insufficient data',index=v.index)
        label.loc[valid & (z.abs()<=neutral_z)]='Weak / sideways momentum'
        for direction,mask,sgn in [('Bullish',z>neutral_z,1),('Bearish',z<-neutral_z,-1)]:
            label.loc[valid & mask]=direction+' — steady'
            label.loc[valid & mask & (sgn*az>change_fraction)]=direction+' — strengthening'
            label.loc[valid & mask & (sgn*az<-change_fraction)]=direction+' — weakening'
        prev=label.shift(); changed=(label!=prev)&(label!='Insufficient data')&(prev!='Insufficient data')&prev.notna()
        volstate=pd.Series('Unavailable',index=v.index)
        volstate.loc[np.isfinite(vv)]='Stable'
        annual=sigma*np.sqrt(annualization)
        volstate.loc[vv*derivative_step>change_fraction*annual]='Increasing'
        volstate.loc[vv*derivative_step<-change_fraction*annual]='Decreasing'
        out.update({f'regime_{w}':label,f'regime_changed_{w}':changed,f'regime_previous_{w}':prev.where(changed),f'regime_volatility_{w}':volstate})
    return pd.DataFrame(out,index=features.index)
