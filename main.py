# imports
import argparse
from pathlib import Path
from dataclasses import replace
import pandas as pd
from config import Config
from data_loader import load_prices
from hurst import rolling_hurst
from dynamics import analyze_hurst, summarize
from visualization import create_charts
from reporting import write_combined_report

def analyze_company(config,root,csv=None,demo=False):
    prices=load_prices(config.ticker,config.period,csv,demo)
    end=prices.index.max(); start=end-pd.DateOffset(months=config.months)
    label='SYNTHETIC DEMO - not market data' if demo else f'{config.ticker} | {"local CSV" if csv else "Yahoo Finance"}'
    charts=root/'charts'; data=root/'data'; reports=root/'reports'
    for p in [charts,data,reports]: p.mkdir(parents=True,exist_ok=True)
    h=rolling_hurst(prices,config)
    analyses={w:analyze_hurst(h[w],config).loc[start:end] for w in config.windows}
    summary=summarize(analyses)
    if summary.empty: raise ValueError('Insufficient history for all rolling windows.')
    for w,df in analyses.items(): df.to_csv(data/f'hurst_{w}.csv')
    summary.to_csv(data/'summary.csv',index=False); prices.to_csv(data/'prices.csv')
    paths=create_charts(prices.loc[start:end],analyses,config,charts,label)
    return (summary,paths,config,label,start,end)

def main():
    defaults=Config()
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--ticker')
    group.add_argument('--tickers',nargs='+')
    parser.add_argument('--months',type=int,default=defaults.months)
    parser.add_argument('--csv')
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--common-lags',action='store_true',default=defaults.common_lags)
    parser.add_argument('--output',default=str(Path(__file__).resolve().parent/'output'))
    args=parser.parse_args()
    import re
    tickers=list(dict.fromkeys(t.strip().upper() for t in (args.tickers or ([args.ticker] if args.ticker else defaults.tickers))))
    if not tickers or any(not re.fullmatch(r'[A-Z0-9^.=\-]+',t) or t in ('.','..') for t in tickers): parser.error('Invalid ticker')
    if args.months<1 or (args.csv and (args.demo or len(tickers)!=1)): parser.error('CSV requires one ticker and no demo; months must be positive')
    root=Path(args.output); root.mkdir(parents=True,exist_ok=True)
    sections=[]; failures={}
    for ticker in tickers:
        print('Analyzing',ticker,flush=True)
        cfg=replace(defaults,ticker=ticker,months=args.months,common_lags=args.common_lags)
        try: sections.append(analyze_company(cfg,root/ticker,args.csv,args.demo))
        except Exception as exc:
            failures[ticker]=str(exc); print(ticker,exc)
    if not sections: raise RuntimeError(str(failures))
    pd.concat([s[0].assign(Ticker=s[2].ticker) for s in sections],ignore_index=True).to_csv(root/'combined_summary.csv',index=False)
    reports=root/'reports'; reports.mkdir(exist_ok=True)
    report=reports/'fractal_report.pdf'
    write_combined_report(report,sections,failures,defaults,args.demo)
    print('PDF:',report.resolve())

if __name__=='__main__': main()
