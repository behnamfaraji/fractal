from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    tickers: tuple = ('AAPL', 'MSFT', 'GOOG', 'AMD', 'NVDA', 'TSLA', 'META', 'AMZN', 'NFLX',
                      'SMH','HTEC','VOO')
    start: str = '2021-01-01'
    end: str = None  # exclusive, None = latest available
    persistence_windows: tuple = (60, 126, 252, 504)
    momentum_windows: tuple = (5, 20, 60, 126, 252)
    hurst_lags: tuple = (1, 2, 3, 5, 7, 10, 15)
    derivative_step: int = 5
    hurst_smoothing: int = 5
    volatility_windows: tuple = (5, 20, 60, 126, 252)
    volatility_persistence_windows: tuple = (60, 126, 252, 504)
    annualization: int = 252
    output_dir: str = 'output'
    # (return horizon, Hurst lookback); short momentum uses longer H history.
    fmi_horizons: tuple = ((5, 60), (20, 126), (60, 252), (126, 252), (252, 504))
    multifractal_windows: tuple = (252, 504, 1008)
    multifractal_q_values: tuple = (0.5, 1, 2, 3, 4, 5)
    open_dashboard: bool = True
    confidence_simulations: int = 4000
    confidence_seed: int = 42
    confidence_alpha: float = 0.05
    confidence_min_r2: float = 0.85
    regime_neutral_z: float = 0.25
    regime_change_fraction: float = 0.10
    composite_momentum: int = 20
    composite_hurst: int = 126
    composite_multifractal: int = 252
    composite_threshold: float = 0.20
    hmm_enabled: bool = True
    hmm_min_train: int = 252
    hmm_train_window: int = 504
    hmm_refit: int = 63
    hmm_iterations: int = 15
    pdf_enabled: bool = True
    report_history: int = 252
