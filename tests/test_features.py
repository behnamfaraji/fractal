import numpy as np
import pandas as pd
from config import Config
from data_loader import prepare_prices
from main import analyze
from persistence import estimate_hurst
from momentum import compute_momentum


def test_momentum_constant_growth():
    x = pd.Series(np.arange(100)*.01)
    result = compute_momentum(x, (20,), 5)
    assert np.allclose(result['price_velocity_20'].dropna(), .01)
    assert np.allclose(result['price_acceleration_20'].dropna(), 0)
    assert result['price_velocity_20'].iloc[:20].isna().all()


def test_hurst_random_walk():
    x = np.cumsum(np.random.default_rng(42).normal(size=20000))
    h, r2 = estimate_hurst(x, (1,2,5,10,20,50))
    assert .45 < h < .55
    assert r2 > .98


def test_pipeline_no_future_leakage():
    prices = prepare_prices(pd.Series(100*np.exp(np.cumsum(np.random.default_rng(5).normal(0,.01,160))), index=pd.bdate_range('2020-01-01', periods=160)))
    cfg = Config(persistence_windows=(60,126), momentum_windows=(5,20))
    a = analyze(prices, cfg)
    b = analyze(prices.iloc[:140], cfg)
    pd.testing.assert_frame_equal(a.iloc[:140], b)
    assert a['hurst_60'].iloc[:59].isna().all()
    assert a['hurst_velocity_60'].iloc[:68].isna().all()


def test_degenerate_hurst():
    h, r2 = estimate_hurst(np.ones(60), (1,2,5))
    assert np.isnan(h) and np.isnan(r2)
