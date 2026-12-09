"""Walk-forward diagonal Gaussian HMM, fitted with EM; forward filtering only.
No full-history Viterbi decoding or future-fitted normalization.
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def emission(x,mu,var):
    return -.5*np.sum(np.log(2*np.pi*var)+(x[:,None,:]-mu)**2/var,axis=2)


def fit_hmm(x, iterations=20):
    n,d=x.shape; k=3
    order=np.argsort(x[:,0]); groups=np.array_split(order,k)
    mu=np.array([x[g].mean(0) for g in groups]); var=np.array([x[g].var(0)+.05 for g in groups])
    A=np.full((k,k),.05); np.fill_diagonal(A,.9); pi=np.ones(k)/k
    for _ in range(iterations):
        E=emission(x,mu,var); la=np.log(A); a=np.empty((n,k)); b=np.zeros((n,k))
        a[0]=np.log(pi)+E[0]
        for t in range(1,n): a[t]=E[t]+logsumexp(a[t-1,:,None]+la,axis=0)
        for t in range(n-2,-1,-1): b[t]=logsumexp(la+E[t+1]+b[t+1],axis=1)
        g=a+b; g=np.exp(g-logsumexp(g,axis=1,keepdims=True))
        xi=a[:-1,:,None]+la+E[1:,None,:]+b[1:,None,:]
        xi=np.exp(xi-logsumexp(xi,axis=(1,2),keepdims=True)).sum(0)+.1
        A=xi/xi.sum(1,keepdims=True); pi=(g[0]+.01)/(g[0].sum()+.03)
        mass=g.sum(0)+1e-8; mu=g.T@x/mass[:,None]
        var=np.maximum((g[:,:,None]*(x[:,None,:]-mu)**2).sum(0)/mass[:,None],.03)
    # Re-filter training sequence using final parameters, for next-day initialization.
    E=emission(x,mu,var); p=pi
    for i,e in enumerate(E):
        if i: p=p@A
        lp=np.log(np.maximum(p,1e-300))+e; p=np.exp(lp-logsumexp(lp))
    return mu,var,A,p


def compute_hmm(f,cfg):
    if cfg.hmm_min_train < 3 or cfg.hmm_train_window < cfg.hmm_min_train or cfg.hmm_refit < 1 or cfg.hmm_iterations < 1:
        raise ValueError('Invalid HMM training settings')
    w,h,m=cfg.composite_momentum,cfg.composite_hurst,cfg.composite_multifractal
    keys=[f'momentum_z_{w}_{h}',f'price_acceleration_{w}',f'hurst_smoothed_{h}',f'hurst_velocity_{h}',f'volatility_{w}',f'fmi_{w}_{h}',f'mf_width_{m}','multiscale_momentum_alignment']
    x=f.reindex(columns=keys).to_numpy(float); n=len(x)
    probs=np.full((n,3),np.nan); labels=np.full(n,'Insufficient data',object)
    fit=None; last_fit=-1; run_start=0
    for t in range(n):
        if not np.isfinite(x[t]).all(): fit=None; run_start=t+1; continue
        if t-run_start<cfg.hmm_min_train: continue
        if fit is None or t-last_fit>=cfg.hmm_refit:
            train=x[max(run_start,t-cfg.hmm_train_window):t]; center=train.mean(0); scale=np.maximum(train.std(0),1e-10)
            mu,var,A,p=fit_hmm((train-center)/scale,cfg.hmm_iterations)
            order=np.argsort(mu[:,0]); fit=(center,scale,mu,var,A,order); last_fit=t
        center,scale,mu,var,A,order=fit
        e=emission(((x[t]-center)/scale)[None,:],mu,var)[0]
        lp=np.log(np.maximum(p@A,1e-300))+e; p=np.exp(lp-logsumexp(lp))
        probs[t]=p[order]; labels[t]=['Lower momentum','Middle momentum','Higher momentum'][np.argmax(probs[t])]
    out=pd.DataFrame(probs,index=f.index,columns=['hmm_p_lower','hmm_p_middle','hmm_p_higher'])
    out['hmm_regime']=labels; out['hmm_probability']=out.iloc[:,:3].max(axis=1)
    prev=out.hmm_regime.shift(); out['hmm_changed']=(prev!=out.hmm_regime)&prev.notna()&(prev!='Insufficient data')&(out.hmm_regime!='Insufficient data')
    return out
