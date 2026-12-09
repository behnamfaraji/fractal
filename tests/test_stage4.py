import numpy as np
import pandas as pd
from statistical_tests import null_distribution, compute_confidence
from persistence import estimate_hurst
from regime import compute_regimes


def test_reference_matches_estimator():
    w=60; lags=(1,2,5,10); seed=42
    ref=null_distribution(w,lags,200,seed)
    x=np.cumsum(np.random.default_rng(np.random.SeedSequence([seed,w])).standard_normal((200,w)),axis=1)
    expected=sorted(estimate_hurst(a,lags)[0] for a in x)
    np.testing.assert_allclose(ref,expected)


def test_evidence_and_missing():
    f=pd.DataFrame({'hurst_252':[.95,.05,.48,.95,np.nan,1.2], 'hurst_r2_252':[.99,.99,.99,.2,.99,.99]})
    r=compute_confidence(f,(252,),(1,2,5,10),simulations=2000)
    assert list(r.hurst_evidence_252)==['Persistent evidence','Anti-persistent evidence','Inconclusive','Weak scaling fit','Unavailable','Outside model range']
    assert np.isnan(r.hurst_null_p_252.iloc[4])


def test_regime_directions_and_transitions():
    f=pd.DataFrame({'price_velocity_20':[.005,.005,-.005,-.005,0,np.nan], 'price_acceleration_20':[.001,-.001,-.001,.001,0,0], 'volatility_20':[.2]*6,'volatility_velocity_20':[.01,-.01,0,0,0,0]})
    r=compute_regimes(f,(20,),(60,))
    assert list(r.regime_20)==['Bullish — strengthening','Bullish — weakening','Bearish — strengthening','Bearish — weakening','Weak / sideways momentum','Insufficient data']
    assert list(r.regime_changed_20)==[False,True,True,True,True,False]
    assert list(r.regime_volatility_20[:3])==['Increasing','Decreasing','Stable']
