"""Level-Berechnung: PROT, EXT AVG / STD-1/2/3, Vortags-IVB, Breiten-Perzentil.

Look-ahead-Schutz: Statistiken einer Session nutzen ausschließlich *abgeschlossene*
Sessions mit Datum strikt vor der Session (merge_asof mit allow_exact_matches=False).
"""
from __future__ import annotations

import bisect

import numpy as np
import pandas as pd

from .config import LevelParams

STD_KS = (1, 2, 3)


def _rolling_moments(v: pd.Series, mask: pd.Series, n: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Rollierende Summe, Quadratsumme und Anzahl über n Sessions (nur Werte mit mask)."""
    x = v.where(mask, 0.0).fillna(0.0)
    c = (mask & v.notna()).astype(float)
    return (x.rolling(n, min_periods=n).sum(), (x * x).rolling(n, min_periods=n).sum(),
            c.rolling(n, min_periods=n).sum())


def _mean_std(s: pd.Series, ss: pd.Series, c: pd.Series, ddof: int) -> tuple[pd.Series, pd.Series]:
    mean = s / c.where(c > 0)
    var = (ss - c * mean * mean) / (c - ddof).where(c - ddof > 0)
    return mean, np.sqrt(var.clip(lower=0))


def extension_stats(sessions: pd.DataFrame, p: LevelParams) -> pd.DataFrame:
    """Statistik der letzten N abgeschlossenen Sessions *bis einschließlich* jeder abgeschlossenen Session.

    Index = Datum der letzten Session im Fenster.
    """
    c = sessions[sessions["complete"]]
    suf = "w" if p.ext_unit == "width" else "usd"
    up, dn = c[f"ext_up_{suf}"], c[f"ext_dn_{suf}"]
    mu = pd.Series(True, index=c.index) if p.ext_include_zero else up > 0
    md = pd.Series(True, index=c.index) if p.ext_include_zero else dn > 0
    s_u, ss_u, n_u = _rolling_moments(up, mu, p.lookback)
    s_d, ss_d, n_d = _rolling_moments(dn, md, p.lookback)
    out = pd.DataFrame(index=c.index)
    if p.ext_pool == "pooled":
        m, sd = _mean_std(s_u + s_d, ss_u + ss_d, n_u + n_d, p.ext_ddof)
        out["avg_up"] = out["avg_dn"] = m
        out["std_up"] = out["std_dn"] = sd
        out["n_up"] = out["n_dn"] = n_u + n_d
    else:
        out["avg_up"], out["std_up"] = _mean_std(s_u, ss_u, n_u, p.ext_ddof)
        out["avg_dn"], out["std_dn"] = _mean_std(s_d, ss_d, n_d, p.ext_ddof)
        out["n_up"], out["n_dn"] = n_u, n_d
    return out


def _expanding_pct_rank(values: pd.Series, valid: pd.Series) -> pd.Series:
    """Perzentil (0–100) jedes Werts unter allen *früheren* gültigen Werten."""
    hist: list[float] = []
    res = []
    for v, ok in zip(values.to_numpy(), valid.to_numpy()):
        if len(hist) and np.isfinite(v):
            lo = bisect.bisect_left(hist, v)
            hi = bisect.bisect_right(hist, v)
            res.append(100.0 * (lo + hi) / 2 / len(hist))
        else:
            res.append(np.nan)
        if ok and np.isfinite(v):
            bisect.insort(hist, v)
    return pd.Series(res, index=values.index)


def compute_levels(sessions: pd.DataFrame, p: LevelParams) -> pd.DataFrame:
    """Ergänzt die Session-Tabelle um alle Levels (ohne Blick in die Zukunft)."""
    df = sessions.copy()
    w = df["ivb_width"]

    # PROT
    df["prot_up"] = df["ivb_high"] + p.prot_factor * w
    df["prot_dn"] = df["ivb_low"] - p.prot_factor * w

    # EXT-Statistik der vorherigen N abgeschlossenen Sessions
    st = extension_stats(df, p).reset_index().rename(columns={"session": "stat_through"})
    st = st.sort_values("stat_through")
    left = df.reset_index()[["session"]].sort_values("session")
    merged = pd.merge_asof(left, st, left_on="session", right_on="stat_through",
                           allow_exact_matches=False, direction="backward").set_index("session")
    for col in ["avg_up", "avg_dn", "std_up", "std_dn", "n_up", "n_dn", "stat_through"]:
        df[col] = merged[col]
    scale = w if p.ext_unit == "width" else 1.0
    df["ext_avg_up"] = df["ivb_high"] + df["avg_up"] * scale
    df["ext_avg_dn"] = df["ivb_low"] - df["avg_dn"] * scale
    for k in STD_KS:
        df[f"std{k}_up"] = df["ext_avg_up"] + k * df["std_up"] * scale
        df[f"std{k}_dn"] = df["ext_avg_dn"] - k * df["std_dn"] * scale

    # Vortags-IVB = vorherige Session in der Tabelle
    for c in ["ivb_high", "ivb_mid", "ivb_low"]:
        df[f"pd_{c}"] = df[c].shift(1)
    above = df["ivb_low"] > df["pd_ivb_high"]
    below = df["ivb_high"] < df["pd_ivb_low"]
    df["pd_position"] = np.select([above, below], ["darüber", "darunter"], "überlappend")
    df.loc[df["pd_ivb_high"].isna(), "pd_position"] = None

    # Breiten-Perzentil (relativ zum Preis), nur frühere abgeschlossene Sessions
    df["width_pctile"] = _expanding_pct_rank(df["ivb_width_pct"], df["complete"])
    df["width_quintile"] = np.where(df["width_pctile"].notna(),
                                    np.minimum(df["width_pctile"] // 20 + 1, 5), np.nan)
    return df


LEVEL_COLUMNS = [
    "ivb_high", "ivb_mid", "ivb_low", "ivb_width", "prot_up", "prot_dn",
    "ext_avg_up", "ext_avg_dn", "std1_up", "std1_dn", "std2_up", "std2_dn", "std3_up", "std3_dn",
    "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low",
]
