"""Generate a portable offline HTML dashboard; no server or extra packages."""
import json
from pathlib import Path


def write_dashboard(results, path, cfg, failures=(), source='Yahoo Finance'):
    data = {ticker: {'dates': frame.index.strftime('%Y-%m-%d').tolist(),
                     'series': {c: json.loads(frame[c].to_json(orient='values')) for c in frame.columns}}
            for ticker, frame in results.items()}
    payload = dict(data=data, source=source, failures=list(failures),
                   persistence=list(cfg.persistence_windows), momentum=list(cfg.momentum_windows),
                   volatility=list(cfg.volatility_windows), pairs=list(cfg.fmi_horizons), volatility_persistence=list(cfg.volatility_persistence_windows),
                   multifractal_windows=list(cfg.multifractal_windows), multifractal_q_values=list(cfg.multifractal_q_values),
                   composite_momentum=cfg.composite_momentum, composite_hurst=cfg.composite_hurst, composite_multifractal=cfg.composite_multifractal,
                   alpha=cfg.confidence_alpha, min_r2=cfg.confidence_min_r2, simulations=cfg.confidence_simulations, step=cfg.derivative_step)
    safe = json.dumps(payload, allow_nan=False).replace('<', '\\u003c')
    template = Path(__file__).with_name('dashboard_template.html').read_text(encoding='utf-8')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace('__PAYLOAD__', safe), encoding='utf-8')
    return path
