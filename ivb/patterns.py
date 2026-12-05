"""Muster an Levels: Abpraller mit Toleranz und Bestätigung, gemessen gegen Zufallslevels.

Ein Muster (Beispiel Widerstand, Short):
1. **Annäherung:** Der Preis kommt von unten (vorheriger 1m-Close unter der Zone) und berührt die
   Zone ``Level × (1 − Toleranz)`` – erste Berührung nach IVB-Ende.
2. **Bestätigung:** innerhalb von ``wait`` Minuten schließt eine Kerze des gewählten Zeitrahmens
   (1m/5m/15m, an Session-Open ausgerichtet) wieder unter der Zone. Ohne Bestätigung: Limit-Entry
   an der Zone in der Berührungsminute.
3. **Trade:** Entry = Close der Bestätigungskerze, SL = höchstes Hoch seit Berührung (mind. Zone oben)
   + Puffer × IVB-Breite. Ziele 1R und 2R. SL und Ziel in derselben Minute = SL. Offen bei
   Session-Ende → Bewertung zum Close.

Unterstützung (Long) ist gespiegelt (Preise × −1).
Vergleich: dasselbe Muster an Zufallslevels ``Level ± δ × IVB-Breite`` (δ = 0,25 / 0,5), gleiche
Sessions. Liegt die Trefferquote am echten Level nicht klar darüber, hat das Level keinen Vorteil.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .scenarios import Matrices, NA, _first_true, _last_true

CONTROL_OFFSETS = (-0.5, -0.25, 0.25, 0.5)


@dataclass(frozen=True)
class PatternParams:
    mode: str = "res"          # res = Widerstand (Short) | sup = Unterstützung (Long)
    tol_pct: float = 0.0       # Zone: Level ± tol_pct % vom Preis
    confirm_tf: int = 5        # 0 = keine Bestätigung, sonst 1/5/15 Minuten
    wait: int = 30             # max. Minuten von Berührung bis Bestätigung
    buffer_w: float = 0.05     # SL-Puffer in IVB-Breiten
    start_m: int = 15          # erste Minute (IVB-Ende)
    end_m: int = 360           # letzte Minute für Berührung
    cost_pct: float = 0.05     # Kosten hin+zurück in % vom Preis


def _flip(mx: Matrices) -> Matrices:
    return Matrices(mx.index, -mx.open, -mx.low, -mx.high, -mx.close)


def pattern_events(mx: Matrices, level: np.ndarray, width: np.ndarray, p: PatternParams) -> pd.DataFrame:
    """Ein Ereignis je Session (erste Berührung). Spalten mit NaN, wenn kein Muster."""
    if p.mode == "sup":
        mx, level = _flip(mx), -level
    n, L = mx.high.shape
    cols = np.arange(L)[None, :]
    tol = np.abs(level) * p.tol_pct / 100
    z_lo, z_hi = level - tol, level + tol
    prev = np.concatenate([np.full((n, 1), np.nan), mx.close[:, :-1]], axis=1)
    window = (cols >= p.start_m) & (cols < p.end_m)
    touch = (mx.high >= z_lo[:, None]) & (prev < z_lo[:, None]) & window & np.isfinite(level)[:, None]
    t = _first_true(touch)
    ok = t >= 0
    tt = np.where(ok, t, 0)[:, None]

    # Bestätigung
    if p.confirm_tf == 0:
        c = np.where(ok, t, NA)
        entry = np.where(ok, np.maximum(mx.open[np.arange(n), tt[:, 0]], z_lo), np.nan)
    else:
        grid = ((cols + 1) % p.confirm_tf == 0)
        conf = grid & (cols >= tt) & (cols <= tt + p.wait) & (mx.close < z_lo[:, None]) & ok[:, None]
        c = _first_true(conf)
        entry = np.where(c >= 0, mx.close[np.arange(n), np.maximum(c, 0)], np.nan)
    has = c >= 0
    cc = np.where(has, c, 0)[:, None]
    seg = (cols >= tt) & (cols <= cc)
    ext = np.where(seg, mx.high, -np.inf).max(axis=1)
    stop = np.maximum(ext, z_hi) + p.buffer_w * width
    risk = stop - entry
    has &= np.isfinite(risk) & (risk > 0)

    # Verlauf nach Entry (ohne Confirm: ab Entry-Minute nur SL, Ziel ab nächster Minute)
    after = cols > cc
    sl_from = cols >= cc if p.confirm_tf == 0 else after
    t_sl = _first_true((mx.high >= stop[:, None]) & sl_from & has[:, None])
    res = {}
    last = _last_true(np.isfinite(mx.close))
    last_close = mx.close[np.arange(n), np.maximum(last, 0)]
    for k in (1, 2):
        tgt = entry - k * risk
        t_tp = _first_true((mx.low <= tgt[:, None]) & after & has[:, None])
        win = (t_tp >= 0) & ((t_sl < 0) | (t_tp < t_sl))
        loss = (t_sl >= 0) & ((t_tp < 0) | (t_sl <= t_tp))
        open_r = (entry - last_close) / risk
        r = np.where(win, k, np.where(loss, -1.0, open_r))
        cost_r = np.abs(entry) * p.cost_pct / 100 / risk
        res[f"out{k}"] = np.where(win, "Ziel", np.where(loss, "SL", "offen"))
        res[f"R{k}"] = r - cost_r
        res[f"R{k}_brutto"] = r
    # MFE/MAE bis Session-Ende bzw. bis SL (in R)
    upto = after & ((cols < t_sl[:, None]) | (t_sl[:, None] < 0))
    mfe = (entry - np.where(upto, mx.low, np.inf).min(axis=1)) / risk
    out = pd.DataFrame({"t_touch": np.where(ok, t, NA), "t_entry": np.where(has, c, NA), "entry": entry,
                        "stop": stop, "risk_w": risk / width, **res, "mfe_R": mfe}, index=mx.index)
    if p.mode == "sup":
        out["entry"], out["stop"] = -out["entry"], -out["stop"]
    return out[has]


def summarize(ev: pd.DataFrame) -> dict:
    n = len(ev)
    if n == 0:
        return {"n": 0}
    return {"n": n, "k1": int((ev["out1"] == "Ziel").sum()), "k2": int((ev["out2"] == "Ziel").sum()),
            "R1": ev["R1"].mean(), "R2": ev["R2"].mean(), "R1_brutto": ev["R1_brutto"].mean(),
            "mfe": ev["mfe_R"].median(), "risk_w": ev["risk_w"].median()}


def with_controls(mx: Matrices, level: np.ndarray, width: np.ndarray, p: PatternParams,
                  offsets=CONTROL_OFFSETS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Ereignisse am Level, gepoolte Ereignisse an den Zufallslevels)."""
    real = pattern_events(mx, level, width, p)
    ctrl = [pattern_events(mx, level + d * width, width, p).assign(offset=d) for d in offsets]
    return real, pd.concat(ctrl) if ctrl else pd.DataFrame()


def edge_table(real: pd.DataFrame, ctrl: pd.DataFrame) -> pd.DataFrame:
    """Kennzahlen Level vs. Zufall nebeneinander."""
    from .stats import wilson
    rows = []
    for name, e in (("am Level", real), ("Zufallslevels", ctrl)):
        s = summarize(e)
        n = s["n"]
        lo1, hi1 = wilson(s.get("k1", 0), n)
        lo2, hi2 = wilson(s.get("k2", 0), n)
        rows.append({"": name, "Fälle": n,
                     "1R vor SL %": s.get("k1", 0) / n * 100 if n else np.nan, "1R KI": f"{lo1 * 100:.0f}–{hi1 * 100:.0f}" if n else "–",
                     "2R vor SL %": s.get("k2", 0) / n * 100 if n else np.nan, "2R KI": f"{lo2 * 100:.0f}–{hi2 * 100:.0f}" if n else "–",
                     "Ø R (Ziel 1R)": s.get("R1", np.nan), "Ø R (Ziel 2R)": s.get("R2", np.nan),
                     "Ø R brutto (1R)": s.get("R1_brutto", np.nan),
                     "Median MFE R": s.get("mfe", np.nan), "Median Risiko (Breiten)": s.get("risk_w", np.nan)})
    return pd.DataFrame(rows)


def edge_score(real: pd.DataFrame, ctrl: pd.DataFrame, k: int = 1) -> tuple[float, float]:
    """Differenz der Trefferquoten (Level − Zufall) in Prozentpunkten und z-Wert."""
    n1, n2 = len(real), len(ctrl)
    if n1 < 5 or n2 < 5:
        return np.nan, np.nan
    p1 = (real[f"out{k}"] == "Ziel").mean()
    p2 = (ctrl[f"out{k}"] == "Ziel").mean()
    pp = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    return (p1 - p2) * 100, (p1 - p2) / se if se > 0 else np.nan


# --------------------------------------------------------------------------- Halten Levels? (ohne Trade-Logik)

def hold_rate(mx: Matrices, level: np.ndarray, width: np.ndarray, mode: str, r_w: float = 0.25,
              start_m: int = 15) -> tuple[int, int]:
    """Erste Berührung (Annäherung von der richtigen Seite): dreht der Preis ``r_w`` Breiten zurück,
    bevor er ``r_w`` Breiten durch das Level läuft? Rückgabe (gehalten, entschieden)."""
    if mode == "sup":
        mx, level = _flip(mx), -level
    n, L = mx.high.shape
    cols = np.arange(L)[None, :]
    prev = np.concatenate([np.full((n, 1), np.nan), mx.close[:, :-1]], axis=1)
    touch = (mx.high >= level[:, None]) & (prev < level[:, None]) & (cols >= start_m) & np.isfinite(level)[:, None]
    t = _first_true(touch)
    ok = t >= 0
    tt = np.where(ok, t, 0)[:, None]
    r = r_w * width
    rev = _first_true((mx.low <= (level - r)[:, None]) & (cols > tt) & ok[:, None])
    cont = _first_true((mx.high >= (level + r)[:, None]) & (cols >= tt) & ok[:, None])
    held = ok & (rev >= 0) & ((cont < 0) | (rev < cont))
    broke = ok & (cont >= 0) & ((rev < 0) | (cont <= rev))
    return int(held.sum()), int((held | broke).sum())


def level_vs_random(mx: Matrices, lv: pd.DataFrame, days, r_w: float = 0.25) -> pd.DataFrame:
    """„Funktionieren die Levels?“ – Halte-Quote am Level gegen Zufallslevels gleicher Sessions."""
    from .stats import wilson
    sub = mx.rows(days)
    L = lv.loc[days]
    w = (L["ivb_high"] - L["ivb_low"]).to_numpy(float)
    spec = [("ivb_high", "res"), ("ivb_low", "sup"), ("prot_up", "res"), ("prot_dn", "sup"),
            ("ext_avg_up", "res"), ("ext_avg_dn", "sup"), ("std1_up", "res"), ("std1_dn", "sup"),
            ("pd_ivb_high", "res"), ("pd_ivb_low", "sup")]
    from .charts import LEVEL_STYLE
    rows = []
    for col, mode in spec:
        lvl = L[col].to_numpy(float)
        h, d = hold_rate(sub, lvl, w, mode, r_w)
        hc = dc = 0
        for off in CONTROL_OFFSETS:
            a, b = hold_rate(sub, lvl + off * w, w, mode, r_w)
            hc, dc = hc + a, dc + b
        lo, hi = wilson(h, d)
        p1, p2 = (h / d if d else np.nan), (hc / dc if dc else np.nan)
        se = np.sqrt(p2 * (1 - p2) / d) if d and dc and 0 < p2 < 1 else np.nan
        rows.append({"Level": LEVEL_STYLE[col][0], "Rolle": "Widerstand" if mode == "res" else "Unterstützung",
                     "Berührungen": d, "hält %": p1 * 100, "KI 95 %": f"{lo * 100:.0f}–{hi * 100:.0f}" if d else "–",
                     "Zufall hält %": p2 * 100, "Vorteil pp": (p1 - p2) * 100,
                     "z": (p1 - p2) / se if se and se > 0 else np.nan})
    return pd.DataFrame(rows)


LEVEL_ROLES = {"ivb_high": "res", "ivb_low": "sup", "ivb_mid": "res", "prot_up": "res", "prot_dn": "sup",
               "ext_avg_up": "res", "ext_avg_dn": "sup", "std1_up": "res", "std1_dn": "sup",
               "pd_ivb_high": "res", "pd_ivb_mid": "res", "pd_ivb_low": "sup"}


def scan(mx: Matrices, lv: pd.DataFrame, days, split: pd.Timestamp, base: PatternParams,
         levels=None, tfs=(0, 1, 5, 15), tols=(0.0, 0.05, 0.1)) -> pd.DataFrame:
    """Alle Kombinationen Level × Bestätigung × Toleranz, getrennt nach In-/Out-of-Sample."""
    from dataclasses import replace
    levels = levels or ["ivb_high", "ivb_low", "prot_up", "prot_dn", "ext_avg_up", "ext_avg_dn",
                        "std1_up", "std1_dn", "pd_ivb_high", "pd_ivb_low"]
    days = pd.DatetimeIndex(days)
    sub = mx.rows(days)
    L = lv.loc[days]
    w = (L["ivb_high"] - L["ivb_low"]).to_numpy(float)
    is_mask = days <= split
    rows = []
    for col in levels:
        for tf in tfs:
            for tol in tols:
                p = replace(base, mode=LEVEL_ROLES[col], confirm_tf=tf, tol_pct=tol)
                real, ctrl = with_controls(sub, L[col].to_numpy(float), w, p)
                row = {"level": col, "tf": tf, "tol": tol}
                for ph, m in (("IS", is_mask), ("OOS", ~is_mask)):
                    dsel = days[m]
                    r, c = real[real.index.isin(dsel)], ctrl[ctrl.index.isin(dsel)]
                    d, z = edge_score(r, c)
                    row.update({f"{ph} n": len(r), f"{ph} 1R %": (r["out1"] == "Ziel").mean() * 100 if len(r) else np.nan,
                                f"{ph} Vorteil pp": d, f"{ph} z": z,
                                f"{ph} Ø R brutto": r["R1_brutto"].mean() if len(r) else np.nan,
                                f"{ph} Ø R": r["R1"].mean() if len(r) else np.nan})
                rows.append(row)
    return pd.DataFrame(rows)
