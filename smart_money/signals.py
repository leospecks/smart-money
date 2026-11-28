"""Turn weekly net positions into weekly trade signals in {-1, 0, +1}.

All transforms are causal: each value only uses reports up to and including that week.
Signal NaN (warm-up) is treated as flat (0).
"""
import numpy as np
import pandas as pd


def _zscore(net: pd.DataFrame, window: int) -> pd.DataFrame:
    mu = net.rolling(window, min_periods=window).mean()
    sd = net.rolling(window, min_periods=window).std()
    return (net - mu) / sd


def make_signal(net: pd.DataFrame, kind: str) -> pd.DataFrame:
    """net: DataFrame[report_date x market] of (long-short)/OI for one actor.

    level : sign of the net position itself (literal "copy their position")
    chg1  : sign of the 1-week change in net (copy what they just did)
    chg4  : sign of the 4-week change in net
    z52   : sign of the trailing 52-week z-score (positioned longer than usual -> long)
    z156  : same with a 3-year window
    """
    out = {}
    for m in net.columns:
        s = net[m].dropna()  # per-market so diffs/rolling skip that market's missing weeks
        if kind == "level":
            x = s
        elif kind.startswith("chg"):
            x = s.diff(int(kind[3:]))
        elif kind.startswith("z"):
            x = _zscore(s.to_frame(), int(kind[1:])).iloc[:, 0]
        elif kind == "const":
            x = pd.Series(1.0, index=s.index)
        else:
            raise ValueError(kind)
        out[m] = np.sign(x)
    return pd.DataFrame(out).reindex(net.index)
