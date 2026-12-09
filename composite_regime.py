"""Transparent composite score; descriptive, not a return forecast."""
import numpy as np
import pandas as pd


def compute_composite(f, cfg):
    w,h,m = cfg.composite_momentum, cfg.composite_hurst, cfg.composite_multifractal
    def col(k):
        return f.get(k, pd.Series(np.nan,index=f.index))
    z=col(f'momentum_z_{w}_{h}'); H=col(f'hurst_smoothed_{h}'); fmi=col(f'fmi_{w}_{h}')
    sigma=col(f'volatility_{w}'); a=col(f'price_acceleration_{w}')
    az=a*cfg.derivative_step*np.sqrt(w*cfg.annualization)/sigma.where(sigma>1e-12)
    alignment=col('multiscale_momentum_alignment'); width=col(f'mf_width_{m}')
    evidence=col(f'hurst_evidence_{h}'); hv=col(f'hurst_velocity_{h}')
    # Only confirmed persistence increases weight; anti-persistence never flips direction here.
    persistence=(2*(H-.5)).clip(0,1).where(evidence=='Persistent evidence',0)
    score=(.5*np.tanh(z)+.2*np.tanh(az)+.2*alignment+.1*np.tanh(fmi))*(.75+.25*persistence)
    valid=np.isfinite(z)&np.isfinite(az)&np.isfinite(alignment)&np.isfinite(fmi)&np.isfinite(H)&np.isfinite(width)
    score=score.where(valid)
    label=pd.Series('Insufficient data',index=f.index)
    label.loc[valid]='Mixed / neutral'
    label.loc[score>cfg.composite_threshold]='Bullish'
    label.loc[score< -cfg.composite_threshold]='Bearish'
    # Risk overlay, relative to own trailing history (not an absolute risk threshold).
    vol_rank=sigma.rolling(126,min_periods=60).apply(lambda x: np.mean(x<=x[-1]),raw=True)
    risk=pd.Series('Unavailable',index=f.index)
    risk.loc[vol_rank.notna()]='Normal relative volatility'
    risk.loc[vol_rank>=.8]='Elevated relative volatility'
    risk.loc[vol_rank<=.2]='Low relative volatility'
    # Complexity overlay uses rolling historical reference; never interpreted as direction.
    width_rank=width.rolling(126,min_periods=60).apply(lambda x: np.mean(x<=x[-1]),raw=True)
    prev=label.shift(); changed=valid & prev.notna() & (prev!='Insufficient data') & (prev!=label)
    return pd.DataFrame(dict(composite_score=score,composite_regime=label,composite_changed=changed,
        composite_risk=risk,composite_volatility_rank=vol_rank,composite_complexity_rank=width_rank,
        composite_hurst_velocity=hv),index=f.index)
