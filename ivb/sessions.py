"""Session-Schnitt, IVB und Extensions.

Konventionen (alle Kerzen 1m, Zeitstempel = Open-Zeit):
* Session-Minute m = Minuten seit Session-Open in Session-Zeit (NY-Lokalzeit oder fest UTC).
* Session = Kerzen mit 0 <= m < Session-Länge (09:30-Kerze bis 15:59-Kerze).
* IVB = Kerzen mit 0 <= m < ivb_minutes (09:30 … 09:44).
* Extension = maximale Ausdehnung über IVB-High / unter IVB-Low ab IVB-Ende bis Session-Ende
  (Dochte), 0 wenn die Seite nicht verlassen wurde.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SessionParams


def _hm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def session_bounds(p: SessionParams) -> tuple[str, int, int]:
    """(Zeitzone, Open-Minute des Tages, Session-Länge in Minuten)."""
    if p.mode == "fixed_utc":
        tz, o, c = "UTC", _hm(p.fixed_utc_open), _hm(p.fixed_utc_close)
    else:
        tz, o, c = p.tz, _hm(p.open), _hm(p.close)
    return tz, o, c - o


def session_open_utc(day: pd.Timestamp | str, p: SessionParams) -> pd.Timestamp:
    """UTC-Zeitpunkt des Session-Opens für ein Session-Datum (DST-korrekt)."""
    tz, o, _ = session_bounds(p)
    d = pd.Timestamp(day).normalize().tz_localize(None)
    return (d + pd.Timedelta(minutes=o)).tz_localize(tz).tz_convert("UTC")


def tag_session_minutes(df: pd.DataFrame, p: SessionParams) -> pd.DataFrame:
    """Gibt nur Session-Kerzen zurück, ergänzt um ``session`` (Datum) und ``m`` (Session-Minute)."""
    tz, o, length = session_bounds(p)
    local = df["ts"].dt.tz_convert(tz)
    mod = local.dt.hour.to_numpy() * 60 + local.dt.minute.to_numpy()
    m = mod - o
    mask = (m >= 0) & (m < length)
    out = df.loc[mask].copy()
    out["session"] = local[mask].dt.tz_localize(None).dt.normalize().to_numpy()
    out["m"] = m[mask].astype(np.int32)
    if p.weekdays_only:
        out = out[out["session"].dt.weekday < 5]
    return out


def build_sessions(df: pd.DataFrame, p: SessionParams) -> pd.DataFrame:
    """Eine Zeile pro Session mit IVB, Extensions und Basisdaten (ohne Levels)."""
    _, _, length = session_bounds(p)
    s = tag_session_minutes(df, p)
    if s.empty:
        return pd.DataFrame()
    ivb = s[s["m"] < p.ivb_minutes]
    post = s[s["m"] >= p.ivb_minutes]

    g = s.groupby("session", sort=True)
    base = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "n_bars": g["m"].size(),
        "last_m": g["m"].max(),
    })
    gi = ivb.groupby("session")
    base["ivb_high"] = gi["high"].max()
    base["ivb_low"] = gi["low"].min()
    base["ivb_n"] = gi["m"].size()
    gp = post.groupby("session")
    base["post_high"] = gp["high"].max()
    base["post_low"] = gp["low"].min()
    # Zeitpunkt (Session-Minute) des Extremums nach IVB
    if len(post):
        ih = post.loc[post.groupby("session")["high"].idxmax(), ["session", "m"]].set_index("session")["m"]
        il = post.loc[post.groupby("session")["low"].idxmin(), ["session", "m"]].set_index("session")["m"]
        base["post_high_m"] = ih
        base["post_low_m"] = il

    base = base[base["ivb_n"].notna()].copy()
    base["ivb_n"] = base["ivb_n"].astype(int)
    base["ivb_mid"] = (base["ivb_high"] + base["ivb_low"]) / 2
    base["ivb_width"] = base["ivb_high"] - base["ivb_low"]
    base["ivb_width_pct"] = base["ivb_width"] / base["ivb_mid"] * 100
    base["ivb_complete"] = base["ivb_n"] == p.ivb_minutes
    base["complete"] = base["ivb_complete"] & (base["n_bars"] == length)
    base["ext_up_usd"] = (base["post_high"] - base["ivb_high"]).clip(lower=0).fillna(0.0)
    base["ext_dn_usd"] = (base["ivb_low"] - base["post_low"]).clip(lower=0).fillna(0.0)
    w = base["ivb_width"].where(base["ivb_width"] > 0)
    base["ext_up_w"] = base["ext_up_usd"] / w
    base["ext_dn_w"] = base["ext_dn_usd"] / w
    base["weekday"] = base.index.weekday
    base["open_utc"] = [session_open_utc(d, p) for d in base.index]
    base.index.name = "session"
    return base
