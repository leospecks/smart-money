"""Vectorised backtest engine.

Timing
------
A COT report holds positions as of Tuesday close. It is published Friday 15:30 ET (Monday on
some holiday weeks). The signal from report date T is entered at the close of the first trading
day on/after T + lag_days (default 6 -> following Monday), and starts earning the next day.

Holding horizon H (weeks)
-------------------------
Implemented as H overlapping weekly tranches, each with 1/H of capital: every week a new tranche
opens with the latest signal and the tranche opened H weeks ago closes. The aggregate position is
therefore the sum of the last H signals / H. This avoids depending on an arbitrary start week.

Sizing
------
Each market is scaled to `vol_target` using trailing realised vol known at the close (lagged one
day relative to the return it is applied to), capped at `max_leverage`. Costs are charged on
changes of notional exposure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COST_BPS, BacktestConfig


def entry_dates(report_dates: pd.DatetimeIndex, trading_days: pd.DatetimeIndex, lag_days: int):
    target = report_dates + pd.Timedelta(days=lag_days)
    pos = trading_days.searchsorted(target, side="left")
    ok = pos < len(trading_days)
    out = pd.Series(pd.NaT, index=report_dates)
    out[ok] = trading_days[pos[ok]]
    return out


def leverage(ret: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    vol = ret.rolling(cfg.vol_lookback, min_periods=cfg.vol_lookback // 2).std() * np.sqrt(252)
    return (cfg.vol_target / vol).clip(upper=cfg.max_leverage)


def daily_position(signal: pd.DataFrame, horizon: int, trading_days: pd.DatetimeIndex, lag_days: int):
    """Weekly signal (index = report date) -> daily target position decided at each day's close."""
    ed = entry_dates(signal.index, trading_days, lag_days)
    sig = signal.copy()
    sig.index = ed.values
    sig = sig[sig.index.notna()]
    sig = sig[~sig.index.duplicated(keep="last")]
    # per market: tranche average over that market's own reports (NaN = flat)
    pos = sig.fillna(0.0).rolling(horizon, min_periods=1).sum() / horizon
    # markets with no report yet stay NaN -> excluded from portfolio until they start
    started = sig.notna().cummax()
    pos = pos.where(started)
    return pos.reindex(trading_days).ffill()


def run(signal: pd.DataFrame, ret: pd.DataFrame, lev: pd.DataFrame, horizon: int,
        cfg: BacktestConfig) -> pd.DataFrame:
    """Return daily net P&L per market (fraction of capital allocated to that market)."""
    pos = daily_position(signal, horizon, ret.index, cfg.lag_days)
    pos = pos.reindex(columns=ret.columns)
    w = pos * lev                                   # notional exposure decided at close t
    gross = w.shift(1) * ret                        # earns return of t+1
    bps = pd.Series(COST_BPS).reindex(ret.columns).fillna(1.0) * cfg.cost_mult
    cost = (w.fillna(0).diff().abs() * bps / 1e4).shift(1)
    pnl = gross - cost.where(gross.notna())
    return pnl


def portfolio(pnl: pd.DataFrame) -> pd.Series:
    """Equal-risk portfolio: average of the per-market vol-targeted P&L over active markets."""
    return pnl.mean(axis=1, skipna=True).dropna()
