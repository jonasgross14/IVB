"""Backtest der Regeln B, C, D auf 1m-Kerzen.

Regeln
* **B** (Ausbruch): nach Akzeptanz Limit-Entry beim ersten Retest von PROT, SL am IVB-Rand
  (oder IVB-Mitte), TP EXT AVG.
* **C** (Gescheiterter Ausbruch): nach PROT-Stich *ohne* Akzeptanz Entry zum Close der ersten
  15m-Kerze zurück in der IVB, gegen die Ausbruchsrichtung. SL jenseits des Ausbruch-Extrems,
  TP IVB-Mitte oder Gegenseite.
* **D** (Fade): Limit-Entry bei Berührung von EXT AVG gegen die Bewegung, SL jenseits STD-1,
  TP PROT oder IVB-Rand.

Ausführung
* Limit-Fills bei Berührung zum Level (bzw. zum Open, falls die Kerze schon jenseits öffnet).
* In der Entry-Minute zählt nur der SL (Reihenfolge innerhalb der Kerze unbekannt → konservativ).
* SL und TP in derselben Minute → SL.
* Glattstellung zum Close der letzten Session-Minute. Keine Entries nach ``last_entry_m``.
* Eine Position zur Zeit (über alle gewählten Regeln), je Regel und Seite höchstens ein Trade pro Session.
* Kosten (Gebühr + Slippage) je Seite in % vom Preis, umgerechnet in R.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .scenarios import Matrices


@dataclass(frozen=True)
class BTParams:
    rules: tuple[str, ...] = ("B", "C", "D")
    b_stop: str = "edge"           # edge | mid
    c_target: str = "mid"          # mid | opposite
    d_target: str = "prot"         # prot | edge
    min_rr: float = 2.0
    min_rr_enabled: bool = True
    fee_pct: float = 0.015
    slippage_pct: float = 0.01
    last_entry_m: int = 360


def _simulate(o, h, l, c, entry_m: int, entry: float, sl: float, tp: float, long: bool,
              start_check_tp: int) -> tuple[int, float, str]:
    """Ausstieg suchen. Rückgabe (Exit-Minute, Exit-Preis, Grund)."""
    n = len(c)
    for m in range(entry_m, n):
        if not np.isfinite(h[m]):
            continue
        sl_hit = l[m] <= sl if long else h[m] >= sl
        tp_hit = (h[m] >= tp if long else l[m] <= tp) and m >= start_check_tp
        if sl_hit:
            px = min(o[m], sl) if long else max(o[m], sl)
            if m == entry_m:
                px = sl
            return m, px, "SL"
        if tp_hit:
            px = max(o[m], tp) if long else min(o[m], tp)
            if m == entry_m:
                px = tp
            return m, px, "TP"
    last = n - 1
    while last > entry_m and not np.isfinite(c[last]):
        last -= 1
    return last, c[last], "Session-Ende"


def _limit_fill(o, h, l, level: float, start: int, end: int, from_above: bool) -> tuple[int, float] | None:
    """Erste Minute in [start, end), in der ein Limit bei ``level`` gefüllt wird."""
    for m in range(start, end):
        if not np.isfinite(h[m]):
            continue
        if from_above and l[m] <= level:
            return m, min(o[m], level)
        if not from_above and h[m] >= level:
            return m, max(o[m], level)
    return None


def candidates(day, row: pd.Series, ev: pd.Series, o, h, l, c, p: BTParams, ivb: int) -> list[dict]:
    """Mögliche Trades einer Session (ohne Rücksicht auf offene Positionen)."""
    out = []
    end = min(p.last_entry_m, len(c))
    hi, lo, mid = row["ivb_high"], row["ivb_low"], row["ivb_mid"]
    for side in ("up", "dn"):
        up = side == "up"
        # ---------------- B
        if "B" in p.rules and ev[f"t_acc_{side}"] >= 0 and np.isfinite(row[f"ext_avg_{side}"]):
            prot = row[f"prot_{side}"]
            f = _limit_fill(o, h, l, prot, int(ev[f"t_acc_{side}"]) + 1, end, from_above=up)
            if f:
                sl = (hi if up else lo) if p.b_stop == "edge" else mid
                out.append(dict(rule="B", side=side, long=up, m=f[0], entry=f[1], sl=sl,
                                tp=row[f"ext_avg_{side}"], tp_from=f[0] + 1))
        # ---------------- C
        if "C" in p.rules and ev[f"t_prot_{side}"] >= 0 and ev[f"t_acc_{side}"] < 0 and ev[f"t_back15_{side}"] >= 0:
            m = int(ev[f"t_back15_{side}"])
            if m < end - 1:
                seg = slice(ivb, m + 1)
                ext = np.nanmax(h[seg]) if up else np.nanmin(l[seg])
                tp = mid if p.c_target == "mid" else (lo if up else hi)
                out.append(dict(rule="C", side=side, long=not up, m=m + 1, entry=c[m], sl=ext, tp=tp,
                                tp_from=m + 1, market=True))
        # ---------------- D
        if "D" in p.rules and ev[f"t_ext_avg_{side}"] >= 0 and np.isfinite(row[f"std1_{side}"]):
            m = int(ev[f"t_ext_avg_{side}"])
            if m < end:
                lvl = row[f"ext_avg_{side}"]
                px = max(o[m], lvl) if up else min(o[m], lvl)
                tp = row[f"prot_{side}"] if p.d_target == "prot" else (hi if up else lo)
                out.append(dict(rule="D", side=side, long=not up, m=m, entry=px, sl=row[f"std1_{side}"],
                                tp=tp, tp_from=m + 1))
    return out


def run(mx: Matrices, lv: pd.DataFrame, ev: pd.DataFrame, p: BTParams, ivb: int = 15,
        days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    days = ev.index[ev["complete"].to_numpy(bool)] if days is None else days
    pos = mx.index.get_indexer(days)
    cost = (p.fee_pct + p.slippage_pct) / 100
    trades = []
    for d, i in zip(days, pos):
        if i < 0:
            continue
        o, h, l, c = mx.open[i], mx.high[i], mx.low[i], mx.close[i]
        row, e = lv.loc[d], ev.loc[d]
        busy_until = -1
        for t in sorted(candidates(d, row, e, o, h, l, c, p, ivb), key=lambda x: x["m"]):
            if t["m"] <= busy_until:
                continue
            risk = abs(t["entry"] - t["sl"])
            if not np.isfinite(risk) or risk <= 0:
                continue
            # SL muss auf der richtigen Seite liegen, TP ebenfalls
            if t["long"] and not (t["sl"] < t["entry"] < t["tp"]):
                continue
            if not t["long"] and not (t["tp"] < t["entry"] < t["sl"]):
                continue
            rr = abs(t["tp"] - t["entry"]) / risk
            if p.min_rr_enabled and rr < p.min_rr:
                continue
            if t.get("market"):
                xm, xp, why = _simulate(o, h, l, c, t["m"], t["entry"], t["sl"], t["tp"], t["long"], t["m"])
            else:
                xm, xp, why = _simulate(o, h, l, c, t["m"], t["entry"], t["sl"], t["tp"], t["long"], t["tp_from"])
            gross = (xp - t["entry"]) if t["long"] else (t["entry"] - xp)
            fees = (t["entry"] + xp) * cost
            trades.append({"session": d, "rule": t["rule"], "side": "Long" if t["long"] else "Short",
                           "entry_m": t["m"], "exit_m": xm, "entry": t["entry"], "sl": t["sl"], "tp": t["tp"],
                           "exit": xp, "exit_reason": why, "crv": rr,
                           "R": (gross - fees) / risk, "R_brutto": gross / risk})
            busy_until = xm
    return pd.DataFrame(trades)


def metrics(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"Trades": 0}
    r = tr["R"].to_numpy()
    eq = np.cumsum(r)
    dd = (np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()
    streak = best = 0
    for x in r:
        streak = streak + 1 if x < 0 else 0
        best = max(best, streak)
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {"Trades": len(r), "Trefferquote %": (r > 0).mean() * 100, "Ø R": r.mean(),
            "Summe R": r.sum(), "Profit-Faktor": gains / losses if losses > 0 else np.inf,
            "Max. Drawdown R": dd, "Längste Verlustserie": best}
