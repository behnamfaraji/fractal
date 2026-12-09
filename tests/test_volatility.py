import numpy as np
import pandas as pd
import pytest
from volatility import compute_volatility
from persistence import compute_persistence


def test_constant_returns():
    result = compute_volatility(pd.Series(np.full(80, .01)), (20,), 5)
    assert result['volatility_20'].iloc[:19].isna().all()
    assert np.allclose(result.dropna(), 0)


def test_volatility_formula_and_derivatives():
    r = pd.Series(np.random.default_rng(7).normal(0, .01, 100))
    result = compute_volatility(r, (20,), 5)
    sigma = r.rolling(20).std() * np.sqrt(252)
    np.testing.assert_allclose(result['volatility_20'], sigma)
    np.testing.assert_allclose(result['volatility_velocity_20'], sigma.diff(5)/5)
    np.testing.assert_allclose(result['volatility_acceleration_20'], sigma.diff(5).diff(5)/25)


def test_volatility_hurst_profile():
    r = pd.Series(np.random.default_rng(3).normal(0,.01,300))
    result = compute_volatility(r, (20,), persistence_windows=(126,))
    expected = compute_persistence(r.abs().cumsum(), (126,), (1,2,3,5,7,10,15))
    pd.testing.assert_frame_equal(result[expected.add_prefix('volatility_').columns], expected.add_prefix('volatility_'))


def test_missing_return_and_invalid_settings():
    r = pd.Series(np.random.default_rng(4).normal(size=150))
    r.iloc[80] = np.nan
    result = compute_volatility(r, (20,), persistence_windows=(60,))
    assert result['volatility_20'].iloc[80:100].isna().all()
    assert result['volatility_hurst_60'].iloc[80:140].isna().all()
    with pytest.raises(ValueError):
        compute_volatility(r, (1,))
    with pytest.raises(ValueError):
        compute_volatility(r, (20,), annualization=0)
