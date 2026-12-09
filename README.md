# Fractal price analysis — version 6

## Run in VS Code
Open this folder in VS Code. Select a Python environment (Python 3.10+ recommended), install dependencies with `python -m pip install -r requirements.txt`, then open `main.py` and click Run Python File. Edit `config.py` to change tickers, dates, windows, lags or smoothing. No API key is required for the Yahoo Finance loader. Network access is needed.

Offline alternative: `python main.py --csv prices.csv` where the CSV contains `date,close` and close is adjusted for corporate actions. Run tests with `python -m pytest -q` from this directory.

## Output
`output/<ticker>_features.csv`: historical daily features; `output/latest_summary.csv`: most recent row per successful ticker. Existing output files with those names are overwritten. Early NaNs are intentional warm-up values. A price horizon of w measures w intervals (w+1 prices); a Hurst window of w uses w prices. Time is measured in trading observations rather than calendar days.

## Definitions
- `hurst_W`: slope of log sample standard deviation of lagged log-price differences versus log lag, using W trailing prices. The same lag range is used for every W for comparability. Max lag <= W/4 is a heuristic, not a guarantee of reliability.
- `hurst_r2_W`: scaling regression fit quality, not a significance test.
- `hurst_smoothed_W`: trailing 5-observation mean by default.
- `hurst_velocity_W`: change in smoothed H over k observations divided by k.
- `hurst_acceleration_W`: change in H velocity over k observations divided by k.
- `price_velocity_W`: (log(P_t)-log(P_(t-W)))/W, log return per trading day.
- `price_acceleration_W`: change in price velocity over k observations divided by k.
- All calculations are trailing only; no centered smoothing, filling or future prices. Raw H estimates are not clipped; invalid fits return NaN. H is an estimated scaling exponent, not a directional forecast. Short windows may be unreliable. Adjusted historical prices can be revised by providers; this is not a point-in-time market data archive.

## Extend
New analysis modules should accept the shared price series/data frame or existing features and return a date-indexed DataFrame with unique column names. Add each to `main.analyze` and configure it in `config.py`. Remaining modules: reporting, predictive modeling and backtesting.

## Verification
Eight synthetic-data tests cover constant growth, random walk scaling, warm-up and no future leakage, and degenerate Hurst fits. Live Yahoo download was not tested in the creation environment; yfinance was not installed there. Missing market sessions are not automatically repaired. No trading performance is claimed.

## Stage 2: volatility dynamics
- `volatility_W`: trailing sample standard deviation of W daily log returns, multiplied by sqrt(annualization), default 252. Decimal units (0.20 = 20% annualized). This conventional scaling is not a fractal-adjusted forecast.
- `volatility_velocity_W`: change in annualized volatility over k trading observations divided by k.
- `volatility_acceleration_W`: change in volatility velocity over k observations divided by k.
- `volatility_hurst_W`, `volatility_hurst_r2_W`, `volatility_hurst_smoothed_W`, `volatility_hurst_velocity_W`, `volatility_hurst_acceleration_W`: existing persistence estimator applied to the cumulative absolute-log-return profile. W profile observations contain W-1 increments. This estimates scaling of aggregated return magnitudes, not Hurst of the rolling volatility level. Missing returns interrupt the profile; no imputation.
- Defaults: volatility windows 5, 20, 60, 126, 252; volatility persistence windows 60, 126, 252, 504. Set `volatility_persistence_windows=()` to disable the extra Hurst calculations. Common lags, derivative step and smoothing are reused.
- Default feature count: 65 derived analysis features plus close, log_price and log_return. Existing feature names and calculations are unchanged.
- Tests additionally cover constant returns, volatility formulas, profile Hurst, missing returns and invalid settings. The pipeline prefix test covers the added features too.
- Short Hurst windows and overlapping increments make estimates noisy; annualization assumes conventional square-root-of-time scaling, and no predictive performance is established.

## Version 3 — FMI, multiscale analysis and dashboard

Run `python main.py` (or Run Python File in VS Code). The existing per-ticker CSV files and latest_summary.csv are generated, plus `output/dashboard.html`, which opens in the default browser. Use `--no-dashboard` to generate the HTML without opening it. The dashboard is offline and contains the calculated history for all successful tickers from the current run. Select ticker, momentum horizon and chart history. Re-run main to refresh prices. It displays ticker symbols, not corporate display names. Failed tickers are excluded and disclosed on the dashboard; the process still reports a nonzero exit if any ticker failed. If all fail, no new dashboard is written. No additional dependencies.

### FMI
`fmi_horizons` contains (momentum horizon, Hurst lookback) pairs. Default: (5,60), (20,126), (60,252), (126,252), (252,504). Daily volatility = annualized rolling volatility / sqrt(annualization). Z = price_velocity * sqrt(momentum horizon) / daily volatility. FMI = Z * (2 * smoothed H - 1). This is experimental, not a calibrated forecast. H outside [0,1] and zero volatility yield missing FMI. Pairs without corresponding base windows are skipped. Use one pair per momentum horizon for the dashboard (the CSV can contain multiple pairs). The normalization uses conventional square-root-of-time scaling as a baseline, not an assumed fractal variance law.

### Multiscale
For smoothed price H, price velocity, and FMI, compute mean, population standard deviation, signed alignment, and shortest-minus-longest spread. Alignment averages signs relative to 0.5 for H and zero otherwise. Equal weights; all selected columns must be available. Mean FMI is the equal-weight composite; no independent evidence is implied by overlapping windows. Momentum dispersion is in daily log-return units. FMI is dimensionless. These are cross-lookback comparisons, not multifractal analysis or cross-lag scaling. Default pipeline adds 10 FMI/normalized momentum columns and 12 multiscale columns, for 87 derived features and 3 input columns.

### Synthetic preview
The separately supplied demo HTML uses generated prices, not real market data. The live Yahoo connection and browser interaction have not been tested in this execution environment. Tests: `python -m pytest -q`.


## Version 4 — statistical confidence and descriptive regime detection

The main pipeline now adds 52 columns (142 total data columns, including 3 inputs): 32 statistical diagnostics (four per window for price and volatility H) and 20 regime columns (four per momentum horizon). Prior numerical feature definitions are unchanged. The dashboard displays the selected ticker/horizon's current state and four narrative panels, along with the confidence table. No new dependencies. Run `python main.py` as before.

### Statistical confidence (`statistical_tests.py`)
For each configured lookback W, simulate 4,000 Gaussian random walks with W observations using a fixed seed. Fit exactly the same log-standard-deviation versus log-lag slope to each simulated path. Reuse this reference across dates and tickers (including integrated absolute-return profiles under the null of IID Gaussian increments). The central 95% null reference range accounts for finite-window estimator behavior, but is **not a confidence interval for true H**. For each observed raw H, compute a two-sided equal-tail Monte Carlo p-value using add-one correction. `hurst_null_low_W`, `hurst_null_high_W`, `hurst_null_p_W`, `hurst_evidence_W` (and corresponding `volatility_` prefixes) are added for each date. Evidence labels require p <= alpha, H on the relevant side of 0.5 and outside the reference range, H within [0,1], and scaling R² >= 0.85. A weak fit, out-of-range estimate or missing data receives its own label; inconclusive does not establish a random walk. R² threshold is a heuristic. Tests are pointwise and unadjusted for multiple comparisons across windows, dates and stocks. Overlapping windows are dependent. The Gaussian null for absolute-return increments is an approximation, not a calibrated IID half-normal null. Heavy tails, short-range autocorrelation and volatility changes can also cause rejection. The evidence is not a confidence percentage or prediction. Diagnostics use raw H, while H derivatives and FMI use smoothed H.

### Regime detection (`regime.py`)
For each momentum horizon W, compute Z = v * sqrt(W) / daily sigma and D = a * derivative_step * sqrt(W) / daily sigma. If |Z| <= 0.25, label weak/sideways momentum. Otherwise the sign of Z determines bullish/bearish; the sign-adjusted D above +0.10 means strengthening, below -0.10 means weakening, otherwise steady. These thresholds are configurable heuristics, not statistically calibrated. A regime transition is a label change from the previous valid consecutive session. Missing inputs and zero volatility yield insufficient data. Volatility state is increasing/decreasing if its k-session change exceeds +/-10% of current annualized volatility, otherwise stable. The narrative combines regime labels with separate H evidence, FMI and signed cross-window agreement; it does not infer price direction from H or FMI alone. No HMM, predictive model or backtesting yet.

### Verification
16 automated tests cover old calculations, no future leakage, simulation/estimator equivalence, evidence labels, regime transitions and multifractal calculations. The demo uses synthetic prices. Live Yahoo downloads have not been verified.

## Version 5 — multifractal analysis

The pipeline now includes `multifractal.py`, which computes generalized Hurst exponents H(q) over configurable q values and lookback windows using the generalized Hurst method. Default q values: 0.5, 1, 2, 3, 4, 5. Default lookbacks: 252, 504 and 1008 trading days.

For each lookback W, the pipeline adds:
- `mf_hq_W_q...`: generalized Hurst exponent for each q value
- `mf_hq_r2_W_q...`: scaling regression R² for each q value
- `mf_mean_h_W`: mean H(q) across q values
- `mf_width_W`: max H(q) − min H(q)
- `mf_width_velocity_W`: width change per trading day over the configured derivative step
- `mf_width_acceleration_W`: acceleration of width change
- `mf_slope_W`: linear slope of H(q) versus q
- `mf_curvature_W`: quadratic curvature of the H(q) profile

The dashboard adds a multifractal lookback selector, a time-series chart for multifractal width, a direct H(q) versus q chart, and a new narrative box describing the current multifractal structure. If the selected stock does not yet have enough history for the chosen lookback, the H(q) chart falls back to the earlier starter example profile so the dashboard remains visually informative. This fallback is only for display; the CSV output still contains only real computed values or missing data.

Because high-order moments are sensitive to limited data and extreme observations, multifractal results should be treated as exploratory diagnostics rather than validated signals.

## Version 6
Historical regime visualization, composite fractal regime with risk/complexity overlays, walk-forward three-state Gaussian HMM and automatic multi-ticker PDF reporting are integrated. Install updated requirements (SciPy and Matplotlib). The default output has 209 columns (206 derived, 3 inputs). The V5 H(q) dashboard naming patch is retained. See USER_GUIDE.md for formulas, settings, workflow and limitations. Tests: `python -m pytest -q` (19 passed). PDF rendering and JavaScript syntax were checked on synthetic data; live Yahoo connectivity and full browser interaction were not verified.
