from pathlib import Path
import numpy as np
import pandas as pd


def prepare_prices(close):
    """Return ascending, unique daily adjusted prices and derived log series."""
    close = pd.to_numeric(close, errors='raise').copy()
    close.index = pd.to_datetime(close.index)
    close = close.sort_index().dropna()
    if close.empty or close.index.has_duplicates:
        raise ValueError('Empty price series or duplicate dates')
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError('Prices must be finite and strictly positive')
    result = pd.DataFrame({'close': close})
    result.index.name = 'date'
    result['log_price'] = np.log(result['close'])
    result['log_return'] = result['log_price'].diff()
    return result


def load_prices(ticker, start, end=None):
    import yfinance as yf
    raw = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True, interval='1d', raise_errors=True)
    if raw.empty:
        raise ValueError(f'No prices returned for {ticker}')
    close = raw['Close'].copy()
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return prepare_prices(close)


def load_csv(path):
    """CSV must contain date and close; close must already be adjusted."""
    raw = pd.read_csv(Path(path), parse_dates=['date']).set_index('date')
    return prepare_prices(raw['close'])
