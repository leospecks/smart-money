"""Central configuration for the CFTC 'smart money' copy-trading backtest."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# CFTC Traders in Financial Futures (TFF), futures-only, Socrata dataset.
TFF_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"

# Market universe: name -> (CFTC contract market code, yfinance futures ticker, ETF proxy)
# Codes were verified against the API: continuous 2006-06 .. today (Russell has a gap
# 2008-2017 when the contract lived on ICE; RTY=F prices also only start 2017).
MARKETS = {
    "SP500":   ("13874A", "ES=F",  "SPY"),
    "NASDAQ":  ("209742", "NQ=F",  "QQQ"),
    "RUSSELL": ("239742", "RTY=F", "IWM"),
    "UST2Y":   ("042601", "ZT=F",  "SHY"),
    "UST5Y":   ("044601", "ZF=F",  "IEI"),
    "UST10Y":  ("043602", "ZN=F",  "IEF"),
    "UST30Y":  ("020601", "ZB=F",  "TLT"),
    "EUR":     ("099741", "6E=F",  "FXE"),
    "JPY":     ("097741", "6J=F",  "FXY"),
    "GBP":     ("096742", "6B=F",  "FXB"),
    "AUD":     ("232741", "6A=F",  "FXA"),
    "CAD":     ("090741", "6C=F",  "FXC"),
    "CHF":     ("092741", "6S=F",  "FXF"),
}

# Approx. one-way trading cost in bps of notional (~1 tick: half-spread + slippage + fees).
# E.g. ES tick 0.25pt on ~7000 = 0.36bp; ZT tick 1/256pt on ~103 = 0.04bp; 6E tick ~0.45bp.
# Conservative, since yfinance closes are not tradeable fills.
COST_BPS = {
    "SP500": 0.4, "NASDAQ": 0.4, "RUSSELL": 0.6,
    "UST2Y": 0.25, "UST5Y": 0.35, "UST10Y": 0.5, "UST30Y": 0.8,
    "EUR": 0.5, "JPY": 0.6, "GBP": 0.6, "AUD": 0.8, "CAD": 0.8, "CHF": 0.8,
}

# TFF trader categories -> (long column, short column)
ACTORS = {
    "dealer":    ("dealer_positions_long_all", "dealer_positions_short_all"),   # intermediaries
    "asset_mgr": ("asset_mgr_positions_long", "asset_mgr_positions_short"),     # institutional
    "lev_funds": ("lev_money_positions_long", "lev_money_positions_short"),     # hedge funds / CTAs
}

# Signal definitions (see signals.py)
SIGNALS = ["level", "chg1", "chg4", "z52", "z156"]
DIRECTIONS = {"follow": 1, "fade": -1}
# holding period: 'Nd' = N trading days after entry (then flat), 'Nw' = N overlapping weekly tranches
HORIZONS = ["1d", "3d", "1w", "4w", "13w", "26w"]


@dataclass
class BacktestConfig:
    start: str = "2006-06-01"
    oos_start: str = "2020-01-01"          # everything before = in-sample
    price_source: str = "futures"          # "futures" (yfinance =F) or "etf"
    lag_days: int = 6                      # entry = first close on/after report_date + lag_days
                                           # (Tue report -> Mon close; publication is Fri 15:30 ET,
                                           #  sometimes Mon on holiday weeks)
    vol_target: float = 0.10               # annualised vol target per market
    vol_lookback: int = 60                 # trading days for realised vol
    max_leverage: float = 5.0
    cost_mult: float = 1.0                 # multiplier on COST_BPS (0 = frictionless, 2 = stress)
    roll_z_clip: float = 4.0               # futures only: a move beyond this many trailing sigmas
                                           # that the ETF proxy did not confirm = roll gap -> 0
    horizons: list = field(default_factory=lambda: list(HORIZONS))
