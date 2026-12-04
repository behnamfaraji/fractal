# Fractal market analysis
Python 3.10+ recommended. Open this folder in VS Code.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --ticker GOOGL --months 3
```
Windows activation: `.venv\Scripts\activate`.
Offline example: `python main.py --demo --output demo_output`.
Local adjusted prices: `python main.py --ticker GOOGL --csv prices.csv` (Date, Close columns).
Use `--common-lags` for consistent lag ranges across windows. Use a different `--output` for each run to avoid overwriting results.

Edit config.py for windows, thresholds and smoothing. main.py orchestrates data_loader, hurst, dynamics, regime, visualization and reporting. Derivatives are calculated on full history before slicing the reporting interval. Output contains daily feature CSVs, summary CSV, price CSV, PNG charts and a multi-page PDF. The PDF summarizes results; CSVs preserve every daily observation. The demo is synthetic and not a market forecast. Live Yahoo downloads require internet and were not tested here. H thresholds and derivative tolerances are heuristic, not validated signals. Short windows are noisy; overlapping estimates are dependent. No investment recommendation is generated.

Tests: `python -m unittest discover -s tests`.

## Multi-company mode
Edit Config.tickers in config.py and run main.py in VS Code (Run Python File or F5). CLI alternative: python main.py --tickers GOOGL NVDA SPY. Single ticker mode remains available. Output includes per-ticker folders, combined_summary.csv and reports/fractal_report.pdf with separate company sections. Failed tickers are noted if at least one succeeds. Repeated runs overwrite matching outputs; choose a fresh output directory to archive runs. Demo data is distinct synthetic data for each ticker.
