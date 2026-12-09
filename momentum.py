import pandas as pd


def compute_momentum(log_price, windows, step=5):
    """Trailing average log return/day and its change per trading day."""
    if step < 1 or any(w < 1 for w in windows):
        raise ValueError('Windows and step must be positive')
    out = pd.DataFrame(index=log_price.index)
    for w in windows:
        v = log_price.diff(w)/w
        out[f'price_velocity_{w}'] = v
        out[f'price_acceleration_{w}'] = v.diff(step)/step
    return out
