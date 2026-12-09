from dataclasses import replace
import numpy as np
import pandas as pd
from config import Config
from composite_regime import compute_composite
from hmm_regime import compute_hmm
from reporting import write_report
from dashboard import write_dashboard
from data_loader import prepare_prices
from main import analyze


def sample(n=140):
    rng=np.random.default_rng(11); z=rng.normal(size=n)
    return pd.DataFrame({'momentum_z_20_126':z,'price_acceleration_20':rng.normal(0,.001,n),'hurst_smoothed_126':.6+rng.normal(0,.04,n),'hurst_velocity_126':rng.normal(0,.002,n),'volatility_20':.25+rng.uniform(0,.1,n),'fmi_20_126':z*.2,'mf_width_252':rng.uniform(.02,.2,n),'multiscale_momentum_alignment':np.sign(z),'hurst_evidence_126':'Persistent evidence'})


def test_composite_and_hmm_prefix_invariance():
    cfg=replace(Config(),hmm_min_train=30,hmm_train_window=60,hmm_refit=15,hmm_iterations=5)
    f=sample(); c=compute_composite(f,cfg); a=compute_hmm(f,cfg); b=compute_hmm(f.iloc[:100],cfg)
    pd.testing.assert_frame_equal(a.iloc[:100],b)
    pd.testing.assert_frame_equal(c.iloc[:100],compute_composite(f.iloc[:100],cfg))
    assert a.hmm_probability.notna().sum()==110
    np.testing.assert_allclose(a.iloc[30:,:3].sum(axis=1),1)
    assert c.composite_score.abs().max()<=1


def test_hmm_missing_resets_training():
    cfg=replace(Config(),hmm_min_train=30,hmm_train_window=60,hmm_refit=15,hmm_iterations=3)
    f=sample(); f.loc[65,'mf_width_252']=np.nan
    out=compute_hmm(f,cfg); assert out.hmm_probability.iloc[65:96].isna().all(); assert np.isfinite(out.hmm_probability.iloc[96])


def test_pipeline_outputs(tmp_path):
    cfg=replace(Config(),hmm_min_train=50,hmm_train_window=100,hmm_iterations=3,confidence_simulations=200)
    p=prepare_prices(pd.Series(100*np.exp(np.cumsum(np.random.default_rng(4).normal(.0005,.01,650))),index=pd.bdate_range('2022-01-01',periods=650)))
    f=analyze(p,cfg); assert f.shape[1]==209; assert f.hmm_probability.notna().any()
    path=write_report({'TEST':f},tmp_path/'report.pdf',cfg,'Synthetic'); assert path.read_bytes().startswith(b'%PDF')
    html=write_dashboard({'TEST':f},tmp_path/'dashboard.html',cfg,source='Synthetic').read_text(); assert 'hmm_p_higher' in html and 'Rule-based regime index' in html
