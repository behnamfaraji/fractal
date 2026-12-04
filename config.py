from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    ticker: str = 'GOOGL'
    tickers: tuple = ('GOOGL', 'NVDA', 'AAPL', 'MSFT', 'AMZN', 'SPY')
    period: str = '10y'
    windows: tuple = (60, 126, 252, 504)
    months: int = 3
    smooth: int = 5
    step: int = 5
    lower: float = .45
    upper: float = .55
    v_tol: float = .0002
    a_tol: float = .00005
    common_lags: bool = False
