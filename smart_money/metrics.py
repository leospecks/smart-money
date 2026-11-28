import numpy as np
import pandas as pd


def stats(r: pd.Series, bench: pd.Series | None = None) -> dict:
    r = r.dropna()
    if len(r) < 60 or r.std() == 0:
        return {k: np.nan for k in ["cagr", "vol", "sharpe", "max_dd", "hit_rate_w", "corr_bh", "n_years"]}
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    wk = (1 + r).resample("W-FRI").prod() - 1
    wk = wk[wk != 0]
    out = {
        "cagr": eq.iloc[-1] ** (1 / yrs) - 1,
        "vol": r.std() * np.sqrt(252),
        "sharpe": r.mean() / r.std() * np.sqrt(252),
        "max_dd": (eq / eq.cummax() - 1).min(),
        "hit_rate_w": (wk > 0).mean(),
        "corr_bh": r.corr(bench.reindex(r.index)) if bench is not None else np.nan,
        "n_years": yrs,
    }
    return out


def turnover(pos: pd.Series) -> float:
    """Average annual sum of |change in position| (signal units, before vol scaling)."""
    p = pos.dropna()
    return p.diff().abs().sum() / (len(p) / 252) if len(p) else np.nan
