import numpy as np

def classify_hurst(h, v, a, config):
    if not np.isfinite(h): return 'Unavailable', 'Insufficient Hurst history'
    regime = 'Persistent' if h > config.upper else 'Anti-persistent' if h < config.lower else 'Neutral'
    if not np.isfinite([v,a]).all(): return regime, 'Insufficient derivative history'
    d = 1 if v > config.v_tol else -1 if v < -config.v_tol else 0
    c = 1 if a > config.a_tol else -1 if a < -config.a_tol else 0
    labels = {'Persistent': ('Persistence weakening','Stable persistent regime','Persistence strengthening'), 'Neutral': ('Moving toward anti-persistence','Stable neutral regime','Moving toward higher persistence'), 'Anti-persistent': ('Anti-persistence strengthening','Stable anti-persistent regime','Anti-persistence weakening')}
    suffix = ('; upward curvature emerging' if c>0 else '; downward curvature emerging' if c<0 else '') if d==0 else (' at a relatively steady rate' if c==0 else ' at an increasing rate' if c==d else ' but slowing down')
    return regime, labels[regime][d+1]+suffix
