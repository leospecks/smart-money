"""Self-checks for the backtest engine. Run: python sanity_checks.py"""
import numpy as np
import pandas as pd

from smart_money import backtest as bt
from smart_money.config import BacktestConfig
from smart_money.metrics import stats
from run_backtest import load_all
from smart_money.signals import make_signal


def main():
    cfg = BacktestConfig()
    nets, ret, _ = load_all(cfg, refresh=False)
    lev = bt.leverage(ret, cfg)
    net = nets["lev_funds"]
    ok = True

    # 1. constant +1 must equal a vol-targeted buy & hold computed independently
    const = make_signal(net, "const")
    free = BacktestConfig(cost_mult=0)
    pnl = bt.run(const, ret, lev, 4, free)
    first = bt.entry_dates(net.index[:1], ret.index, cfg.lag_days).iloc[0]
    manual = (lev.shift(1) * ret).loc[first + pd.Timedelta(days=1):]
    # tranche ramp-up: first 3 weeks are partially invested, skip them.
    # RUSSELL is excluded: its COT history has a 2008-2017 hole, so the tranches re-ramp in 2017.
    cmp_from = first + pd.Timedelta(weeks=4)
    cols = [c for c in ret.columns if c != "RUSSELL"]
    diff = (pnl.loc[cmp_from:, cols] - manual.loc[cmp_from:, cols]).abs().max().max()
    print(f"[1] const signal vs manual buy&hold, max abs daily diff: {diff:.2e}")
    ok &= diff < 1e-12

    # 2. shuffled signal -> Sharpe near 0 (frictionless; with costs it is negative by the cost drag)
    rng = np.random.default_rng(0)
    lvl = make_signal(net, "chg1")
    sh, shc = [], []
    for _ in range(20):
        shuf = lvl.apply(lambda s: pd.Series(rng.permutation(s.values), index=s.index))
        sh.append(stats(bt.portfolio(bt.run(shuf, ret, lev, 1, free)))["sharpe"])
        shc.append(stats(bt.portfolio(bt.run(shuf, ret, lev, 1, cfg)))["sharpe"])
    print(f"[2] shuffled chg1 1w signal: Sharpe mean {np.mean(sh):.3f} sd {np.std(sh):.3f} "
          f"(frictionless); {np.mean(shc):.3f} with costs  -> noise band ~ +/-{2*np.std(sh):.2f}")
    ok &= abs(np.mean(sh)) < 0.1

    # 3. lag must matter: lag 0 (enter Tuesday close, i.e. look-ahead) vs realistic lag
    s0 = stats(bt.portfolio(bt.run(lvl, ret, lev, 1, BacktestConfig(lag_days=0))))["sharpe"]
    s6 = stats(bt.portfolio(bt.run(lvl, ret, lev, 1, cfg)))["sharpe"]
    print(f"[3] chg1 1w Sharpe with lag 0 (look-ahead): {s0:.3f}  vs lag 6: {s6:.3f}")
    ok &= abs(s0 - s6) > 1e-6

    # 4. entry dates are strictly after publication (Friday) for default lag
    ed = bt.entry_dates(net.index, ret.index, cfg.lag_days).dropna()
    gap = (ed.values - ed.index.values).astype("timedelta64[D]").astype(int)
    print(f"[4] days from report date to entry: min {gap.min()}, median {int(np.median(gap))}, max {gap.max()}")
    ok &= gap.min() >= cfg.lag_days

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
