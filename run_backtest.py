"""Backtest: copy the net positions of CFTC TFF trader categories.

Usage:
    python run_backtest.py                 # futures prices, default settings
    python run_backtest.py --source etf    # ETF proxies instead of front-month futures
    python run_backtest.py --refresh       # re-download CFTC + price data
    python run_backtest.py --lag 3 --cost-mult 2
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from smart_money import backtest as bt
from smart_money.config import ACTORS, DIRECTIONS, RESULTS_DIR, SIGNALS, BacktestConfig
from smart_money.data import daily_returns, load_cot, load_prices, net_positions
from smart_money.metrics import stats, turnover
from smart_money.signals import make_signal

DIVERGING = LinearSegmentedColormap.from_list(
    "rb", ["#a8282a", "#ec4647", "#efefef", "#338ced", "#1757ac"])
C_STRAT, C_BENCH, C_TEXT2 = "#257de0", "#f47230", "#666666"


def load_all(cfg: BacktestConfig, refresh: bool):
    cot = load_cot(refresh)
    nets = net_positions(cot)
    px = load_prices(cfg.price_source, refresh)
    etf = load_prices("etf", refresh) if cfg.price_source == "futures" else None
    ret, clipped = daily_returns(px, cfg.price_source, cfg.roll_z_clip, cfg.vol_lookback, etf)
    ret = ret.loc[cfg.start:]
    return nets, ret, clipped


def periods(cfg):
    return {"IS": (cfg.start, pd.Timestamp(cfg.oos_start) - pd.Timedelta(days=1)),
            "OOS": (cfg.oos_start, None), "FULL": (cfg.start, None)}


def evaluate(pnl: pd.DataFrame, bench_pnl: pd.DataFrame, pos_daily: pd.DataFrame, cfg) -> list[dict]:
    rows = []
    port, bport = bt.portfolio(pnl), bt.portfolio(bench_pnl)
    series = {m: (pnl[m], bench_pnl[m], pos_daily[m]) for m in pnl.columns}
    series["PORTFOLIO"] = (port, bport, None)
    for name, (r, b, p) in series.items():
        for per, (a, z) in periods(cfg).items():
            s = stats(r.loc[a:z], b.loc[a:z])
            s["turnover"] = turnover(p.loc[a:z]) if p is not None else np.nan
            s.update(market=name, period=per)
            rows.append(s)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="futures", choices=["futures", "etf"])
    ap.add_argument("--lag", type=int, default=6)
    ap.add_argument("--cost-mult", type=float, default=1.0, help="multiplier on per-market COST_BPS")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    cfg = BacktestConfig(price_source=a.source, lag_days=a.lag, cost_mult=a.cost_mult)
    out_dir = RESULTS_DIR / cfg.price_source
    out_dir.mkdir(parents=True, exist_ok=True)

    nets, ret, clipped = load_all(cfg, a.refresh)
    if clipped.sum():
        print("Roll-gap returns zeroed per market:", clipped[clipped > 0].to_dict())
    lev = bt.leverage(ret, cfg)
    any_net = next(iter(nets.values()))

    # benchmark: always long, same vol targeting / costs / timing
    const = make_signal(any_net, "const")
    bench_pnl = bt.run(const, ret, lev, 1, cfg)
    rows = []
    for r in evaluate(bench_pnl, bench_pnl, bt.daily_position(const, 1, ret.index, cfg.lag_days), cfg):
        rows.append(dict(actor="benchmark", signal="long", direction="follow", horizon="-", **r))

    curves = {}
    for actor in ACTORS:
        for kind in SIGNALS:
            base = make_signal(nets[actor], kind)
            for dname, d in DIRECTIONS.items():
                sig = base * d
                for h in cfg.horizons:
                    pnl = bt.run(sig, ret, lev, h, cfg)
                    pos = bt.daily_position(sig, h, ret.index, cfg.lag_days)
                    curves[(actor, kind, dname, h)] = bt.portfolio(pnl)
                    for r in evaluate(pnl, bench_pnl, pos.reindex(columns=ret.columns), cfg):
                        rows.append(dict(actor=actor, signal=kind, direction=dname, horizon=h, **r))

    grid = pd.DataFrame(rows)
    cols = ["actor", "signal", "direction", "horizon", "market", "period",
            "sharpe", "cagr", "vol", "max_dd", "hit_rate_w", "turnover", "corr_bh", "n_years"]
    grid = grid[cols]
    grid.to_csv(out_dir / "grid.csv", index=False)

    report(grid, curves, bt.portfolio(bench_pnl), cfg, out_dir)


# --------------------------------------------------------------------------- reporting
def heatmap(ax, mat: pd.DataFrame, title: str, vmax=1.0):
    im = ax.imshow(mat.values, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), mat.columns, fontsize=8)
    ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="#191919")
    ax.set_title(title, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def report(grid, curves, bench, cfg, out_dir):
    pd.set_option("display.width", 200)
    port = grid[(grid.market == "PORTFOLIO") & (grid.direction == "follow") & (grid.actor != "benchmark")]
    b = grid[(grid.actor == "benchmark") & (grid.market == "PORTFOLIO")].set_index("period")

    print(f"\n=== Price source: {cfg.price_source} | lag {cfg.lag_days}d | cost x{cfg.cost_mult} | "
          f"IS < {cfg.oos_start} <= OOS ===")
    print("Benchmark (always long, vol-targeted, equal-risk portfolio):")
    print(b[["sharpe", "cagr", "vol", "max_dd"]].round(3).to_string())

    # pivot: rows actor|signal, cols period x horizon, follow direction (fade ~ negative of this)
    pv = port.pivot_table(index=["actor", "signal"], columns=["period", "horizon"], values="sharpe")
    pv = pv.reindex(columns=pd.MultiIndex.from_product([["IS", "OOS", "FULL"], cfg.horizons],
                                                       names=["period", "horizon"]))
    print("\nPortfolio Sharpe, FOLLOW direction (fade ~ -Sharpe minus costs):")
    print(pv[["IS", "OOS"]].round(2).to_string())

    # IS-selected best per actor (both directions), and its OOS result
    allp = grid[(grid.market == "PORTFOLIO") & (grid.actor != "benchmark")]
    is_ = allp[allp.period == "IS"].set_index(["actor", "signal", "direction", "horizon"])
    oos = allp[allp.period == "OOS"].set_index(["actor", "signal", "direction", "horizon"])
    best = is_.groupby(level="actor")["sharpe"].idxmax()
    print(f"\nBest IN-SAMPLE config per actor ({len(is_)} configs tested in total -> heavy selection bias) "
          "and its OUT-OF-SAMPLE result:")
    sel = pd.DataFrame({"IS_sharpe": is_.loc[best.values, "sharpe"].values,
                        "OOS_sharpe": oos.loc[best.values, "sharpe"].values,
                        "OOS_cagr": oos.loc[best.values, "cagr"].values,
                        "OOS_corr_bh": oos.loc[best.values, "corr_bh"].values},
                       index=pd.MultiIndex.from_tuples(best.values, names=is_.index.names))
    print(sel.round(3).to_string())

    # ---- figure 1: portfolio heatmaps IS / OOS
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), sharey=True)
    for ax, per in zip(axes, ["IS", "OOS"]):
        mat = pv[per]
        mat.index = [f"{a} | {s}" for a, s in mat.index]
        im = heatmap(ax, mat, f"{per}  (benchmark Sharpe {b.loc[per, 'sharpe']:.2f})")
    fig.colorbar(im, ax=axes, shrink=0.6, label="Sharpe ratio (follow)")
    fig.suptitle("Equal-risk portfolio Sharpe: follow actor positioning, by signal and holding horizon",
                 x=0.02, ha="left", fontsize=11)
    fig.savefig(out_dir / "heatmap_portfolio.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: per-market heatmaps, full sample, follow
    mk = grid[(grid.direction == "follow") & (grid.period == "FULL") &
              (~grid.market.isin(["PORTFOLIO"])) & (grid.actor != "benchmark")]
    markets = list(dict.fromkeys(mk.market))
    n = len(markets)
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(16, 3.4 * np.ceil(n / ncol)),
                             sharey=True)
    for ax, m in zip(axes.flat, markets):
        mat = mk[mk.market == m].pivot_table(index=["actor", "signal"], columns="horizon", values="sharpe")
        mat = mat.reindex(columns=cfg.horizons)
        mat.index = [f"{a}|{s}" for a, s in mat.index]
        heatmap(ax, mat, m)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Per-market Sharpe (full sample, follow direction)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "heatmap_markets.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 3: equity curves, literal 'copy the level' for each actor vs benchmark
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, actor in zip(axes, ACTORS):
        for h, alpha in zip(cfg.horizons, np.linspace(0.3, 1.0, len(cfg.horizons))):
            c = curves[(actor, "level", "follow", h)]
            ax.plot((1 + c).cumprod(), color=C_STRAT, lw=1.5, alpha=alpha, label=f"copy level, {h}")
        ax.plot((1 + bench).cumprod(), color=C_BENCH, lw=2, label="always long")
        ax.axvspan(pd.Timestamp(cfg.oos_start), bench.index[-1], color="#efefef", zorder=0)
        ax.set_yscale("log")
        ax.set_title(actor, loc="left", fontsize=10)
        ax.grid(alpha=0.25)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("growth of 1 (log)")
    fig.suptitle("Copying the net position (sign) vs always long; shaded = out-of-sample", x=0.02,
                 ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "equity_level.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {out_dir / 'grid.csv'} and 3 charts in {out_dir}")


if __name__ == "__main__":
    main()
