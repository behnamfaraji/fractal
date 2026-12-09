import numpy as np
import pandas as pd
from multifractal import estimate_generalized_hurst, compute_multifractal


def test_ghe_random_walk_is_finite_and_nearly_monofractal():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal(1200))
    stats = estimate_generalized_hurst(x, (1,2,5,10,15), (0.5,1,2,3,4,5))
    hs = np.array([stats[q][0] for q in (0.5,1,2,3,4,5)])
    assert np.isfinite(hs).all()
    assert np.nanmax(hs) - np.nanmin(hs) < 0.25


def test_compute_multifractal_columns_and_width():
    rng = np.random.default_rng(1)
    dates = pd.date_range('2020-01-01', periods=900, freq='B')
    log_price = pd.Series(np.cumsum(rng.standard_normal(len(dates))*0.01), index=dates)
    out = compute_multifractal(log_price, (252,), (1,2,5,10,15), (0.5,1,2,3,4,5), step=5)
    cols = {'mf_hq_252_q0p5','mf_hq_252_q1p0','mf_hq_252_q2p0','mf_hq_252_q3p0','mf_hq_252_q4p0','mf_hq_252_q5p0','mf_width_252','mf_slope_252','mf_curvature_252'}
    assert cols.issubset(out.columns)
    assert np.isfinite(out['mf_width_252'].dropna().iloc[-1])
