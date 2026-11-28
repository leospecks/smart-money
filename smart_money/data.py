"""Data loading: CFTC TFF positions (Socrata API) and daily prices (yfinance), cached to CSV."""
from __future__ import annotations

import time

import pandas as pd
import requests
import yfinance as yf

from .config import ACTORS, DATA_DIR, MARKETS, TFF_URL

NUM_COLS = ["open_interest_all"] + [c for pair in ACTORS.values() for c in pair]


# --------------------------------------------------------------------------- CFTC
def _fetch_tff(codes: list[str], page: int = 50000) -> pd.DataFrame:
    cols = ["cftc_contract_market_code", "market_and_exchange_names", "report_date_as_yyyy_mm_dd"] + NUM_COLS
    where = "cftc_contract_market_code in(%s)" % ",".join(f"'{c}'" for c in codes)
    rows, offset = [], 0
    while True:
        params = {"$select": ",".join(cols), "$where": where,
                  "$order": "report_date_as_yyyy_mm_dd,cftc_contract_market_code",
                  "$limit": page, "$offset": offset}
        for attempt in range(3):
            try:
                r = requests.get(TFF_URL, params=params, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        batch = r.json()
        rows += batch
        if len(batch) < page:
            break
        offset += page
    df = pd.DataFrame(rows)
    df["report_date"] = pd.to_datetime(df.pop("report_date_as_yyyy_mm_dd")).dt.normalize()
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_cot(refresh: bool = False) -> pd.DataFrame:
    """Long table: one row per (market, report_date) with actor long/short and OI."""
    path = DATA_DIR / "tff_raw.csv"
    if refresh or not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        _fetch_tff([v[0] for v in MARKETS.values()]).to_csv(path, index=False)
    df = pd.read_csv(path, dtype={"cftc_contract_market_code": str}, parse_dates=["report_date"])
    code2name = {v[0]: k for k, v in MARKETS.items()}
    df["market"] = df["cftc_contract_market_code"].map(code2name)
    df = df.dropna(subset=["market"]).drop_duplicates(["market", "report_date"], keep="last")
    return df.sort_values(["market", "report_date"]).reset_index(drop=True)


def net_positions(cot: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """actor -> DataFrame[report_date x market] of (long - short) / open interest."""
    out = {}
    for actor, (lc, sc) in ACTORS.items():
        x = cot.assign(net=(cot[lc] - cot[sc]) / cot["open_interest_all"])
        out[actor] = x.pivot(index="report_date", columns="market", values="net").sort_index()
    return out


# --------------------------------------------------------------------------- prices
def load_prices(source: str = "futures", refresh: bool = False, start: str = "2005-01-01") -> pd.DataFrame:
    """Daily close, columns = market names."""
    idx = 1 if source == "futures" else 2
    path = DATA_DIR / f"prices_{source}.csv"
    if refresh or not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tick2name = {v[idx]: k for k, v in MARKETS.items()}
        px = yf.download(list(tick2name), start=start, progress=False, auto_adjust=True)["Close"]
        px = px.rename(columns=tick2name)
        px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
        px.to_csv(path)
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    return px[[m for m in MARKETS if m in px.columns]].sort_index()


def load_rf(refresh: bool = False, start: str = "2005-01-01") -> pd.Series:
    """Daily risk-free return from the 13-week T-bill yield (^IRX, in percent)."""
    path = DATA_DIR / "rf_irx.csv"
    if refresh or not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        irx = yf.download("^IRX", start=start, progress=False, auto_adjust=True)["Close"]
        irx = irx.squeeze()
        irx.index = pd.to_datetime(irx.index).tz_localize(None).normalize()
        irx.rename("irx").to_csv(path)
    irx = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    return (irx / 100 / 252).rename("rf")


def daily_returns(px: pd.DataFrame, source: str, roll_z_clip: float, vol_lookback: int = 60,
                  etf_px: pd.DataFrame | None = None):
    """Simple daily returns.

    yfinance `=F` series are unadjusted front-month, so contract rolls create artificial jumps
    (mostly carry in bonds/FX). A big futures move is only treated as a roll artifact when the
    ETF proxy did NOT move similarly that day (so genuine crashes such as the 2015 CHF de-peg are
    kept). Flagged returns are set to 0 and counted."""
    ret = px.pct_change(fill_method=None)
    if source == "etf":
        # ETFs are total return (coupons / cash yield). Convert to excess returns so that
        # vol-targeted leverage does not earn unfinanced carry; futures are already excess.
        rf = load_rf().reindex(ret.index).ffill()
        ret = ret.sub(rf, axis=0)
    clipped = pd.Series(0, index=ret.columns, dtype=int)
    if source == "futures" and roll_z_clip and etf_px is not None:
        etf_ret = etf_px.pct_change(fill_method=None).reindex_like(ret)
        sd = ret.rolling(vol_lookback, min_periods=20).std().shift(1)
        big = (ret.abs() > roll_z_clip * sd) & sd.notna()
        mismatch = (ret - etf_ret).abs() > 0.5 * ret.abs()
        mask = big & mismatch & etf_ret.notna()
        clipped = mask.sum()
        ret = ret.mask(mask, 0.0)
    return ret, clipped
