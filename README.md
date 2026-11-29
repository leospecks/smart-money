# Smart Money: copying CFTC positioning

This project backtests one idea: take the net positions of a trader category from the weekly
CFTC **Traders in Financial Futures (TFF)** report and hold the same direction for a fixed
horizon.

## Trader categories (TFF)

| Name in code | TFF category |
|---|---|
| `dealer` | Dealer / Intermediary (sell side) |
| `asset_mgr` | Asset Manager / Institutional (pensions, insurers, mutual funds) |
| `lev_funds` | Leveraged Funds (hedge funds, CTAs) |

The TFF report covers financial futures only. Commodities use the Disaggregated report, which
has different categories.

## Markets

| Asset class | Markets |
|---|---|
| Equity indices | ES, NQ, RTY |
| Treasuries | ZT, ZF, ZN, ZB |
| FX | 6E, 6J, 6B, 6A, 6C, 6S |

Russell 2000 data only starts in 2017.

## Design

- **Data.**
  - Positions come from the CFTC Socrata API (`gpe5-46if`, futures only), joined on contract
    code. They are cached in `data/`.
  - Prices come from yfinance, as front-month futures (`=F`) or ETF proxies (`--source etf`).
- **Signals.** For each actor, net = (long − short) / open interest. Each signal is turned into
  a direction of −1 or +1:
  - `level`: the sign of net. This is the literal "copy their position" version.
  - `chg1` / `chg4`: the sign of the 1-week or 4-week change in net.
  - `z52` / `z156`: the sign of a trailing z-score over 52 or 156 weeks. Only past data is used.
  - Each signal runs in two versions: `follow` copies it and `fade` takes the opposite side.
- **Timing.** Positions are as of Tuesday and are published on Friday. A trade is entered at the
  first close on or after report date + 6 days (Monday). Use `--lag` to change this.
- **Horizon H.** H is 1 or 3 trading days, or 1, 4, 13 or 26 weeks.
  - Weekly horizons run as H overlapping weekly tranches with 1/H of capital each, so the
    position is the average of the last H signals.
  - Day horizons open the position at the entry close with full capital, hold it for H trading
    days, then stay flat until the next report is traded. They trade twice a week, so costs
    matter most here. Short holds only make sense close to the release; `--lag 3` (Friday
    close) is an optimistic variant, since rates and FX futures settle before the 15:30 ET
    release.
- **Sizing.**
  - Each market is scaled to 10% volatility, using trailing 60-day vol with a leverage cap of 5x.
  - The portfolio is the equal-risk average of all markets.
  - Per-market costs are about one tick (`COST_BPS`).
- **Benchmark.** Always long, with the same sizing, timing and costs.
- **Validation.** In-sample runs to 2019 and out-of-sample covers 2020 onward. The grid has
  3 actors × 5 signals × 2 directions × 6 horizons = 180 configurations.
- **Roll gaps.** Front-month futures jump when the contract rolls. A large move that the ETF
  proxy does not confirm is treated as a roll gap and set to 0.

## Run

```
pip install -r requirements.txt
python sanity_checks.py              # engine self-checks
python run_backtest.py               # futures prices
python run_backtest.py --source etf  # ETF proxies
python run_backtest.py --refresh     # re-download data
```

Each run writes the following to `results/<source>/`:
- `grid.csv`: every configuration × market × period, with Sharpe, CAGR, vol, max drawdown,
  weekly hit rate, turnover and correlation to the benchmark
- `heatmap_portfolio.png`
- `heatmap_markets.png`
- `equity_level.png`

## Caveats

- **ETF returns.** These are converted to excess returns by subtracting the T-bill rate (`^IRX`).
  Without this step, the vol-targeted leverage would earn coupons it never pays to finance.
- **Futures vs ETF.** For the always-long benchmark, Sharpe agrees between futures and excess
  ETF returns:
  - within about 0.05 for equities
  - within about 0.2 for Treasuries and FX

  Small roll and carry gaps, about 1–2σ, still pass the roll filter, so front-month futures
  returns are only approximately excess returns. Futures are the primary result.
- **Fills.** yfinance closes are settlement-like prints, not executable fills.
- **Noise.** A shuffled signal produces a portfolio Sharpe with a standard deviation of about 0.2
  over the full ~20 years, which gives a 2σ band of about ±0.4. The standard deviation scales
  with 1/√years:
  - in-sample (~13.5 years): about ±0.5
  - out-of-sample (~7 years): about ±0.75

  With 180 configurations tested, the best in-sample cell is heavily selection-biased.

## Paper

`paper/` contains a first draft of the write-up (LaTeX, two-column). To build it:

- Run `python make_paper_figures.py` to regenerate the figures in `paper/Pictures/`. They are
  typeset with LaTeX in Computer Modern at 10pt.
- Compile `paper/main.tex` with `pdflatex -shell-escape` (needed for `minted`), then `bibtex`,
  then `pdflatex` twice more.
