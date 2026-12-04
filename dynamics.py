import pandas as pd
from regime import classify_hurst

def analyze_hurst(h, config):
    df = h.rename('H').to_frame()
    df['H_smooth'] = df.H.rolling(config.smooth).mean()
    df['Velocity'] = df.H_smooth.diff(config.step)/config.step
    df['Acceleration'] = df.Velocity.diff(config.step)/config.step
    df['Distance_from_neutral'] = df.H-.5
    df['Regime'], df['Description'] = zip(*(classify_hurst(h,v,a,config) for h,v,a in zip(df.H,df.Velocity,df.Acceleration)))
    return df

def summarize(analyses):
    rows=[]
    for w,df in analyses.items():
        valid=df.dropna(subset=['H'])
        if valid.empty: continue
        x=valid.iloc[-1]
        rows.append(dict(Window=w, Date=valid.index[-1], H=x.H, Velocity=x.Velocity, Acceleration=x.Acceleration, Regime=x.Regime, Description=x.Description, Mean=valid.H.mean(), Minimum=valid.H.min(), Maximum=valid.H.max(), Change=x.H-valid.H.iloc[0], Persistent_pct=100*(valid.Regime=='Persistent').mean(), Neutral_pct=100*(valid.Regime=='Neutral').mean(), Anti_persistent_pct=100*(valid.Regime=='Anti-persistent').mean()))
    return pd.DataFrame(rows)
