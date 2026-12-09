from pathlib import Path
import argparse
import pandas as pd
from config import Config
from data_loader import load_prices, load_csv
from persistence import compute_persistence
from momentum import compute_momentum
from volatility import compute_volatility
from fractal_momentum import compute_fmi
from multiscale import compute_multiscale
from multifractal import compute_multifractal
from dashboard import write_dashboard
from statistical_tests import compute_confidence
from regime import compute_regimes
from composite_regime import compute_composite
from hmm_regime import compute_hmm
from reporting import write_report


def analyze(prices, cfg):
    x = prices['log_price']
    stages = [prices,
              compute_persistence(x, cfg.persistence_windows, cfg.hurst_lags,
                                  cfg.derivative_step, cfg.hurst_smoothing),
              compute_momentum(x, cfg.momentum_windows, cfg.derivative_step),
              compute_volatility(prices['log_return'], cfg.volatility_windows,
                                 cfg.derivative_step, cfg.annualization,
                                 cfg.volatility_persistence_windows, cfg.hurst_lags,
                                 cfg.hurst_smoothing),
              compute_multifractal(x, cfg.multifractal_windows, cfg.hurst_lags,
                                   cfg.multifractal_q_values, cfg.derivative_step)]
    base = pd.concat(stages, axis=1, verify_integrity=True)
    pairs = tuple((w,h) for w,h in cfg.fmi_horizons if w in cfg.momentum_windows and w in cfg.volatility_windows and h in cfg.persistence_windows)
    base = base.join(compute_fmi(base, pairs, cfg.annualization))
    base = base.join(compute_multiscale(base, cfg.persistence_windows, cfg.momentum_windows, pairs))
    for prefix, windows in [('', cfg.persistence_windows), ('volatility_', cfg.volatility_persistence_windows)]:
        base = base.join(compute_confidence(base, windows, cfg.hurst_lags,
                         cfg.confidence_simulations, cfg.confidence_seed,
                         cfg.confidence_alpha, cfg.confidence_min_r2, prefix))
    base = base.join(compute_regimes(base, cfg.momentum_windows, cfg.persistence_windows,
                     cfg.annualization, cfg.regime_neutral_z, cfg.derivative_step,
                     cfg.regime_change_fraction))
    base = base.join(compute_composite(base,cfg))
    if cfg.hmm_enabled:
        base = base.join(compute_hmm(base,cfg))
    return base


def main():
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-pdf', action='store_true')
    parser.add_argument('--csv', help='Use local adjusted-price CSV instead of Yahoo')
    parser.add_argument('--no-dashboard', action='store_true', help='Write dashboard without opening browser')
    args = parser.parse_args()
    output = Path(__file__).resolve().parent / cfg.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tickers = [Path(args.csv).stem] if args.csv else cfg.tickers
    latest = []
    results = {}
    failures = []
    for ticker in tickers:
        try:
            prices = load_csv(args.csv) if args.csv else load_prices(ticker, cfg.start, cfg.end)
            result = analyze(prices, cfg)
            result.to_csv(output / f'{ticker}_features.csv')
            results[ticker] = result
            row = result.tail(1).assign(ticker=ticker)
            latest.append(row)
            print(f'{ticker}: {len(result)} rows; latest {result.index[-1].date()}')
            missing = [
                col for col in row.columns[row.isna().iloc[0]]
                if not str(col).startswith('regime_previous_')
            ]
            if missing:
                print('Unavailable latest features:', ', '.join(missing))
        except Exception as exc:
            failures.append(ticker)
            print(f'{ticker}: ERROR: {exc}')
    if latest:
        pd.concat(latest).to_csv(output / 'latest_summary.csv')
        dashboard_path = write_dashboard(results, output / 'dashboard.html', cfg, failures, source='Local CSV' if args.csv else 'Yahoo Finance')
        print(f'Dashboard: {dashboard_path}')
        if cfg.pdf_enabled and not args.no_pdf:
            report = write_report(results, output / 'fractal_report.pdf', cfg, source='Local CSV' if args.csv else 'Yahoo Finance', failures=failures)
            print(f'PDF: {report}')
        if cfg.open_dashboard and not args.no_dashboard:
            import webbrowser
            webbrowser.open(dashboard_path.resolve().as_uri())
    if failures:
        raise SystemExit(f'Failed tickers: {", ".join(failures)}')


if __name__ == '__main__':
    main()
