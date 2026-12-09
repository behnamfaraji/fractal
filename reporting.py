"""Multi-equity PDF with one summary and one history page per equity."""
import numpy as np
from pathlib import Path


def write_report(results,path,cfg,source='Yahoo Finance',failures=()):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.dates import DateFormatter, AutoDateLocator
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    mapping={'Bearish — strengthening':-3,'Bearish — steady':-2,'Bearish — weakening':-1,'Weak / sideways momentum':0,'Bullish — weakening':1,'Bullish — steady':2,'Bullish — strengthening':3}
    colors=['#a82c35','#d16b70','#edb3b2','#a5adb7','#b7d8c5','#63a984','#167451']; cmap=ListedColormap(colors); cmap.set_bad('#eeeeee')
    def fmt(x):
        try: return f'{float(x):.3f}' if np.isfinite(float(x)) else 'Unavailable'
        except (ValueError,TypeError): return str(x)
    with PdfPages(path) as pdf:
        for ticker,f in results.items():
            r=f.iloc[-1]; w,h,m=cfg.composite_momentum,cfg.composite_hurst,cfg.composite_multifractal
            fig=Figure(figsize=(8.3,11.7),facecolor='white'); fig.text(.08,.95,'FRACTAL RESEARCH  /  06',color='#087e83',fontsize=11,weight='bold'); fig.text(.08,.905,f'{ticker} | Market state',fontsize=24,weight='bold',color='#172b40'); fig.text(.08,.875,f'{f.index[-1]:%Y-%m-%d}  •  {source}  •  {len(f)} observations',fontsize=10,color='#60758a')
            rows=[('Composite regime',r.get('composite_regime','Unavailable')),('Composite score',fmt(r.get('composite_score'))),('HMM state',r.get('hmm_regime','Disabled')),('HMM state probability',fmt(r.get('hmm_probability'))),('Risk overlay',r.get('composite_risk','Unavailable')),('Momentum regime',r.get(f'regime_{w}','Unavailable')),('Normalized momentum',fmt(r.get(f'momentum_z_{w}_{h}'))),('Smoothed Hurst',fmt(r.get(f'hurst_smoothed_{h}'))),('Hurst evidence',r.get(f'hurst_evidence_{h}','Unavailable')),('FMI',fmt(r.get(f'fmi_{w}_{h}'))),('Multifractal width',fmt(r.get(f'mf_width_{m}')))]
            ax=fig.add_axes([.08,.46,.84,.38]); ax.axis('off'); table=ax.table(cellText=rows,colLabels=['Indicator','Latest value'],cellLoc='left',colLoc='left',bbox=[0,0,1,1]); table.auto_set_font_size(False); table.set_fontsize(10)
            for (i,j),cell in table.get_celld().items(): cell.set_edgecolor('#dce5ec'); cell.set_facecolor('#172b40' if i==0 else ('#f1f5f8' if i%2 else 'white')); cell.get_text().set_color('white' if i==0 else '#172b40')
            ax=fig.add_axes([.15,.17,.72,.22]); q=np.array(cfg.multifractal_q_values,dtype=float); vals=[r.get(f'mf_hq_{m}_q{str(float(v)).replace(".","p")}',np.nan) for v in q]; ax.plot(q,vals,'o-',color='#7854a0'); ax.axhline(.5,color='#a5adb7',ls='--'); ax.set(xlabel='Moment order q',ylabel='H(q)',title=f'Generalized Hurst profile | {m} sessions'); ax.grid(alpha=.18)
            fig.text(.08,.085,'Composite and HMM labels describe observed behavior, not future returns.\nHMM probabilities are model state probabilities, not probabilities of profit.\nMultifractal width has no calibrated significance test.',fontsize=9,color='#60758a',linespacing=1.5); fig.text(.08,.035,'Failed tickers: '+(', '.join(failures) if failures else 'none'),fontsize=8,color='#60758a'); pdf.savefig(fig)
            d=f.tail(cfg.report_history); fig=Figure(figsize=(8.3,11.7)); fig.text(.08,.95,f'{ticker} | Historical regimes',fontsize=22,weight='bold',color='#172b40'); fig.text(.08,.92,'Trailing observations • rule-based, composite and walk-forward HMM',fontsize=10,color='#60758a')
            axes=fig.subplots(4,1,gridspec_kw={'height_ratios':[2,1.4,1,1.3]}); fig.subplots_adjust(left=.20,right=.94,top=.87,bottom=.11,hspace=.65)
            ax=axes[0]; ax.plot(np.arange(len(d)),d.close,color='#172b40',lw=1.2); codes=d[f'regime_{w}'].map(mapping).to_numpy(float)
            for i,v in enumerate(codes):
                if np.isfinite(v): ax.axvspan(i-.5,i+.5,color=colors[int(v)+3],alpha=.18,lw=0)
            ax.set_title(f'Adjusted close / {w}d rule-based regime'); ax.set_ylabel('Price')
            a=axes[1]; matrix=np.array([d[f'regime_{k}'].map(mapping).to_numpy(float) for k in cfg.momentum_windows]); a.imshow(matrix,aspect='auto',interpolation='nearest',cmap=cmap,norm=BoundaryNorm(np.arange(-3.5,4.5),7)); a.set_yticks(range(len(cfg.momentum_windows)),[f'{k}d' for k in cfg.momentum_windows]); a.set_title('Multihorizon momentum regimes')
            a=axes[2]; a.step(np.arange(len(d)),d.composite_regime.map({'Bearish':-1,'Mixed / neutral':0,'Bullish':1}),where='post',color='#087e83'); a.set_yticks([-1,0,1],['Bearish','Mixed','Bullish']); a.set_title('Composite fractal regime')
            a=axes[3];
            for key,c in [('lower','#a82c35'),('middle','#8798a7'),('higher','#167451')]:
                if 'hmm_p_'+key in d: a.plot(np.arange(len(d)),d['hmm_p_'+key],label=key,color=c,lw=1)
            a.set_ylim(0,1); a.set_title('HMM filtered state probabilities'); a.set_ylabel('Probability');
            if 'hmm_p_lower' in d: a.legend(loc='upper right',fontsize=8,ncol=3)
            ticks=np.unique(np.linspace(0,len(d)-1,5).astype(int));
            for ax in axes: ax.set_xlim(-.5,len(d)-.5); ax.set_xticks(ticks,[d.index[i].strftime('%Y-%m') for i in ticks],fontsize=8); ax.grid(alpha=.12)
            fig.text(.08,.045,'Regime colors: dark red = bearish strengthening; gray = weak; dark green = bullish strengthening.\nWhite/gray missing cells and gaps indicate unavailable history. HMM states are relative to training data.',fontsize=8,color='#60758a'); pdf.savefig(fig)
    return path
