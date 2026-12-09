import numpy as np
import pandas as pd
from config import Config
from fractal_momentum import compute_fmi
from multiscale import compute_multiscale
from dashboard import write_dashboard
from main import analyze
from data_loader import prepare_prices


def test_fmi_formula_and_invalid():
    frame = pd.DataFrame({'price_velocity_20':[.002]*5, 'volatility_20':[.2,.2,.2,0,.2], 'hurst_smoothed_60':[.75,.25,.5,.75,1.1]})
    result = compute_fmi(frame, ((20,60),))
    z = .002*np.sqrt(20*252)/.2
    np.testing.assert_allclose(result['fmi_20_60'], [z*.5,-z*.5,0,np.nan,np.nan], equal_nan=True)


def test_multiscale_complete_and_alignment():
    f = pd.DataFrame({'hurst_smoothed_60':[.7,.7,np.nan], 'hurst_smoothed_252':[.6,.3,.6], 'price_velocity_5':[.01,-.01,.02], 'price_velocity_20':[.02,.01,.01]})
    m = compute_multiscale(f,(60,252),(5,20),())
    np.testing.assert_allclose(m.multiscale_hurst_alignment,[1,0,np.nan],equal_nan=True)
    np.testing.assert_allclose(m.multiscale_hurst_spread,[.1,.4,np.nan],equal_nan=True)
    np.testing.assert_allclose(m.multiscale_momentum_alignment,[1,0,1])


def test_dashboard_and_default_pipeline(tmp_path):
    cfg = Config()
    p = prepare_prices(pd.Series(100*np.exp(np.cumsum(np.random.default_rng(14).normal(.0004,.01,650))), index=pd.bdate_range('2022-01-01',periods=650)))
    f = analyze(p,cfg)
    assert f.shape == (650,209)
    assert f['fmi_252_504'].notna().any()
    a = write_dashboard({'TEST':f},tmp_path/'dashboard.html',cfg,source='Synthetic test')
    assert '__PAYLOAD__' not in a.read_text()
    assert 'fmi_252_504' in a.read_text()
