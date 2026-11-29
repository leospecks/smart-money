"""Create the paper figures as PDFs in paper/Pictures.

Figures are typeset with LaTeX (Computer Modern, 10pt, T1 encoding, like the paper body) and
saved at the exact width they are printed at, so `\\includegraphics[width=\\linewidth]` does not
rescale them and the figure text stays 10pt:
    two-column figure* : \\textwidth   = 525.24pt = 7.268in
    single column      : \\columnwidth = 252.66pt = 3.496in
Run after run_backtest.py (it reads results/futures/grid.csv).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from run_backtest import load_all
from smart_money import backtest as bt
from smart_money.config import ACTORS, HORIZONS, RESULTS_DIR, ROOT, BacktestConfig
from smart_money.metrics import stats
from smart_money.signals import make_signal

OUT = ROOT / "paper" / "Pictures"
TEXTWIDTH = 525.23764 / 72.27
COLWIDTH = 252.66035 / 72.27

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}",
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#191919", "text.color": "#191919",
    "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "lines.linewidth": 1.2, "legend.frameon": False,
    "pdf.fonttype": 42,
})

# palette (validated reference palette; categorical in fixed order)
C = {"dealer": "#257de0", "asset_mgr": "#f47230", "lev_funds": "#00b894"}
BENCH = "#191919"
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]  # ordinal: horizons, short -> long
GRAY = "#9c9c9c"
DIVERGING = LinearSegmentedColormap.from_list(
    "rb", ["#a8282a", "#ec4647", "#efefef", "#338ced", "#1757ac"])

SHORT_LABEL = {"dealer": "Dealers", "asset_mgr": "Asset mgr.", "lev_funds": "Lev. funds"}
ACTOR_LABEL = {"dealer": "Dealers", "asset_mgr": "Asset managers", "lev_funds": "Leveraged funds"}
SIG_LABEL = {"level": r"level", "chg1": r"$\Delta_{1}$", "chg4": r"$\Delta_{4}$",
             "z52": r"$z_{52}$", "z156": r"$z_{156}$"}


def save(fig, name):
    fig.savefig(OUT / name)   # no bbox_inches="tight": keep the exact physical size
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------------------------------------
def fig_positioning(nets):
    markets = [("SP500", "E-mini S\\&P 500"), ("UST10Y", "10-year T-note"), ("EUR", "Euro FX")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.3), sharey=True, layout="constrained")
    for ax, (m, title) in zip(axes, markets):
        for a in ACTORS:
            s = nets[a][m].dropna()
            ax.plot(s.index, s.values, color=C[a], lw=1.0, label=ACTOR_LABEL[a])
        ax.axhline(0, color="#666666", lw=0.6)
        ax.set_title(title, loc="left")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(6))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axes[0].set_ylabel("net position / OI")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3)
    save(fig, "positioning.pdf")


def fig_timeline():
    fig, ax = plt.subplots(figsize=(COLWIDTH, 1.25), layout="constrained")
    days = ["Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Mon", "Tue"]
    ax.plot([0, 7], [0, 0], color="#666666", lw=0.8)
    for i, d in enumerate(days):
        ax.plot([i, i], [-0.06, 0.06], color="#666666", lw=0.8)
        ax.text(i, -0.22, d, ha="center", va="top")
    events = [(0, "positions as of", C["dealer"], 1), (3.65, "publication", C["asset_mgr"], 1),
              (6.7, "entry (close)", C["lev_funds"], 1)]
    for x, lab, col, _ in events:
        ax.plot([x], [0], "o", ms=7, color=col, mec="white", mew=1.5, zorder=3)
        ax.annotate(lab, (x, 0.08), (x, 0.55), ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6))
    ax.annotate("", (6.7, -0.75), (0, -0.75),
                arrowprops=dict(arrowstyle="<->", color="#666666", lw=0.6))
    ax.text(3.35, -0.8, r"lag $= 6$ calendar days", ha="center", va="top")
    ax.set_xlim(-0.6, 7.4); ax.set_ylim(-1.25, 1.0)
    ax.axis("off")
    save(fig, "timeline.pdf")


def _heat(ax, mat, vmax=1.0, annotate=True):
    im = ax.imshow(mat.values, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), mat.columns)
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"${v:.2f}$", ha="center", va="center",
                            color="white" if abs(v) > 0.7 * vmax else "#191919")
    return im


def _row_label(actor, sig):
    return f"{ACTOR_LABEL[actor]}, {SIG_LABEL[sig]}"


def fig_heatmap_portfolio(grid):
    p = grid[(grid.market == "PORTFOLIO") & (grid.direction == "follow") & (grid.actor != "benchmark")]
    b = grid[(grid.actor == "benchmark") & (grid.market == "PORTFOLIO")].set_index("period")["sharpe"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 4.2), sharey=True, layout="constrained")
    for ax, per, name in zip(axes, ["IS", "OOS"], ["In-sample 2006--2019", "Out-of-sample 2020--2026"]):
        mat = p[p.period == per].pivot_table(index=["actor", "signal"], columns="horizon", values="sharpe")
        mat = mat.reindex(index=[(a, s) for a in ACTORS for s in SIG_LABEL], columns=HORIZONS)
        mat.index = [_row_label(a, s) for a, s in mat.index]
        im = _heat(ax, mat)
        ax.set_title(f"{name} (always long: ${b[per]:.2f}$)", loc="left")
        ax.set_xlabel("holding horizon $H$")
    fig.colorbar(im, ax=axes, shrink=0.7, label="Sharpe ratio", pad=0.02)
    save(fig, "heatmap_portfolio.pdf")


def fig_heatmap_markets(grid, horizons=("1w", "13w")):
    mk = grid[(grid.direction == "follow") & (grid.period == "FULL") &
              (grid.market != "PORTFOLIO") & (grid.actor != "benchmark")]
    markets = list(dict.fromkeys(mk.market))
    names = {"SP500": "S\&P 500", "NASDAQ": "Nasdaq-100", "RUSSELL": "Russell 2000",
             "UST2Y": "UST 2Y", "UST5Y": "UST 5Y", "UST10Y": "UST 10Y", "UST30Y": "UST 30Y"}
    names = {m: names.get(m, m) for m in markets}
    fig, axes = plt.subplots(len(horizons), 3, figsize=(TEXTWIDTH, 7.4), sharey=True,
                             layout="constrained")
    for r, h in enumerate(horizons):
        for c, a in enumerate(ACTORS):
            ax = axes[r, c]
            d = mk[(mk.actor == a) & (mk.horizon == h)]
            mat = d.pivot_table(index="market", columns="signal", values="sharpe")
            mat = mat.reindex(index=markets, columns=list(SIG_LABEL))
            mat.index = [names[m] for m in mat.index]
            mat.columns = [SIG_LABEL[k] for k in mat.columns]
            im = _heat(ax, mat)
            ax.set_title(f"{ACTOR_LABEL[a]}, $H$ = {h}", loc="left")
    fig.colorbar(im, ax=axes, shrink=0.5, label="Sharpe ratio (full sample)", location="bottom")
    save(fig, "heatmap_markets.pdf")


def fig_equity(curves, bench, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.9), sharey=True, layout="constrained")
    for ax, a in zip(axes, ACTORS):
        ax.axvspan(pd.Timestamp(cfg.oos_start), bench.index[-1], color="#f2f2f2", zorder=0, lw=0)
        for h, col in zip(cfg.horizons, BLUE_RAMP):
            c = curves[(a, h)]
            ax.plot((1 + c).cumprod(), color=col, lw=1.0, label=f"copy, $H$ = {h}")
        ax.plot((1 + bench).cumprod(), color=BENCH, lw=1.3, label="always long")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([0.8, 1.0, 1.2, 1.4])
        ax.set_title(ACTOR_LABEL[a], loc="left")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(6))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    axes[0].set_ylabel("growth of 1")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=4)
    save(fig, "equity_level.pdf")


def fig_is_vs_oos(grid, sd_full, years_full):
    p = grid[(grid.market == "PORTFOLIO") & (grid.direction == "follow") & (grid.actor != "benchmark")]
    piv = p.pivot_table(index=["actor", "signal", "horizon"], columns="period", values=["sharpe", "n_years"])
    fig, ax = plt.subplots(figsize=(COLWIDTH, 3.2), layout="constrained")
    y_is, y_oos = piv[("n_years", "IS")].mean(), piv[("n_years", "OOS")].mean()
    b_is = 2 * sd_full * np.sqrt(years_full / y_is)
    b_oos = 2 * sd_full * np.sqrt(years_full / y_oos)
    ax.add_patch(plt.Rectangle((-b_is, -b_oos), 2 * b_is, 2 * b_oos, color="#efefef", lw=0, zorder=0))
    lim = 1.1
    ax.plot([-lim, lim], [-lim, lim], color=GRAY, lw=0.6, ls="--", zorder=1)
    for a in ACTORS:
        d = piv.xs(a, level="actor")
        ax.scatter(d[("sharpe", "IS")], d[("sharpe", "OOS")], s=22, color=C[a], ec="white", lw=0.8,
                   label=SHORT_LABEL[a], zorder=3)
    ax.axhline(0, color="#666666", lw=0.5); ax.axvline(0, color="#666666", lw=0.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("in-sample Sharpe"); ax.set_ylabel("out-of-sample Sharpe")
    fig.legend(loc="outside upper center", ncol=3, handletextpad=0.1, columnspacing=0.8)
    save(fig, "is_vs_oos.pdf")


def fig_null(null_oos, grid):
    obs = grid[(grid.market == "PORTFOLIO") & (grid.direction == "follow") &
               (grid.actor != "benchmark") & (grid.period == "OOS")]["sharpe"]
    fig, ax = plt.subplots(figsize=(COLWIDTH, 2.4), layout="constrained")
    bins = np.linspace(-1.6, 1.6, 33)
    ax.hist(null_oos, bins=bins, density=True, color="#cccccc", label="shuffled signals")
    ax.hist(obs, bins=bins, density=True, histtype="step", color=C["dealer"], lw=1.4,
            label="tested strategies")
    ax.set_xlabel("out-of-sample Sharpe"); ax.set_ylabel("density")
    fig.legend(loc="outside upper center", ncol=2)
    save(fig, "null_distribution.pdf")


# ------------------------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = BacktestConfig()
    grid = pd.read_csv(RESULTS_DIR / "futures" / "grid.csv")
    nets, ret, _ = load_all(cfg, refresh=False)
    lev = bt.leverage(ret, cfg)

    fig_positioning(nets)
    fig_timeline()
    fig_heatmap_portfolio(grid)
    fig_heatmap_markets(grid)

    bench = bt.portfolio(bt.run(make_signal(nets["dealer"], "const"), ret, lev, 1, cfg))
    curves = {(a, h): bt.portfolio(bt.run(make_signal(nets[a], "level"), ret, lev, h, cfg))
              for a in ACTORS for h in cfg.horizons}
    fig_equity(curves, bench, cfg)

    # null distribution: shuffled weekly 1w signals (frictionless) -> Sharpe noise level
    rng = np.random.default_rng(0)
    free = BacktestConfig(cost_mult=0)
    base = make_signal(nets["lev_funds"], "chg1")
    full, oos = [], []
    for _ in range(300):
        shuf = base.apply(lambda s: pd.Series(rng.permutation(s.values), index=s.index))
        r = bt.portfolio(bt.run(shuf, ret, lev, 1, free))
        full.append(stats(r)["sharpe"])
        oos.append(stats(r.loc[cfg.oos_start:])["sharpe"])
    years_full = len(bench) / 252
    sd_full = float(np.std(full))
    print(f"shuffle: sd full {sd_full:.3f}, sd OOS {np.std(oos):.3f}")
    fig_is_vs_oos(grid, sd_full, years_full)
    fig_null(np.array(oos), grid)


if __name__ == "__main__":
    main()
