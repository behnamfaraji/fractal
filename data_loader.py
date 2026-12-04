import numpy as np
import pandas as pd

def load_prices(ticker, period, csv=None, demo=False):
    if demo:
        import zlib
        rng = np.random.default_rng(zlib.crc32(ticker.encode()))
        dates = pd.bdate_range('2021-01-01', '2026-12-03')
        p = pd.Series(100*np.exp(np.cumsum(rng.normal(.0003,.015,len(dates)))), index=dates)
    elif csv:
        data = pd.read_csv(csv, parse_dates=['Date']).set_index('Date')
        p = data['Close']
    else:
        import yfinance as yf
        data = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        p = data['Close'].squeeze(axis=1) if isinstance(data['Close'], pd.DataFrame) else data['Close']
    p = pd.to_numeric(p, errors='coerce').dropna().sort_index()
    if p.empty or (p <= 0).any() or p.index.has_duplicates or not np.isfinite(p).all():
        raise ValueError('Prices must be nonempty, positive, finite and uniquely dated.')
    return p.rename('Close')
