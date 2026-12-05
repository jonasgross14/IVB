"""Stop und Ziel aus den Daten statt angenommen.

Für jedes Signal der Regeln B, C, D (nur der Einstieg – Stop und Ziel der Regeln werden ignoriert)
wird der weitere Verlauf bis Session-Ende in IVB-Breiten vermessen:

* MFE – größte Bewegung *für* den Trade, MAE – größte Bewegung *gegen* den Trade.
* Für ein Raster aus Stop- und Zielabständen (in IVB-Breiten) wird jeder Trade nachgespielt:
  was zuerst erreicht wird, zählt; beides in derselben Minute = Stop; in der Füll-Minute eines
  Limits zählt nur der Stop (Reihenfolge in der Kerze unbekannt); sonst Ausstieg zum Session-Ende.
  Ergebnis in R nach Kosten (1 R = Stopabstand).

Gegen Schönrechnen: das beste Paar wird nur auf den älteren Sessions gewählt („Lernen“) und auf den
jüngsten Sessions geprüft („Test“), die bei der Wahl nicht verwendet wurden.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .backtest import BTParams, candidates
from .scenarios import Matrices

STOPS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)        # IVB-Breiten
TARGETS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)    # IVB-Breiten
MIN_LEARN = 50                                     # so viele Lern-Trades braucht ein Paar mindestens


def key(st: float, tg: float) -> str:
    """Spaltenname eines Stop×Ziel-Paars."""
    return f"{st}|{tg}"


def signals(mx: Matrices, lv: pd.DataFrame, ev: pd.DataFrame, days, ivb: int = 15,
            last_entry_m: int = 360) -> list[dict]:
    """Alle Einstiege der Regeln B, C, D (jedes Signal einzeln, ohne Positions-Sperre)."""
    p = replace(BTParams(), min_rr_enabled=False, last_entry_m=last_entry_m)
    out = []
    for d, i in zip(days, mx.index.get_indexer(days)):
        if i < 0:
            continue
        o, h, l, c = mx.open[i], mx.high[i], mx.low[i], mx.close[i]
        row = lv.loc[d]
        w = float(row["ivb_high"] - row["ivb_low"])
        if not w > 0:
            continue
        for t in candidates(d, row, ev.loc[d], o, h, l, c, p, ivb):
            if not np.isfinite(t["entry"]):
                continue
            out.append({"session": d, "rule": t["rule"], "long": t["long"], "m": int(t["m"]),
                        "entry": float(t["entry"]), "w": w, "limit": not t.get("market", False), "i": int(i)})
    return out


def _paths(mx: Matrices, s: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Je Minute ab Einstieg: Bewegung gegen (über Open und Extrem) und für den Trade, in Breiten."""
    i, m, e, w = s["i"], s["m"], s["entry"], s["w"]
    o, h, l, c = (x[i, m:] for x in (mx.open, mx.high, mx.low, mx.close))
    ok = np.isfinite(h)
    o, h, l, c = o[ok], h[ok], l[ok], c[ok]
    if s["long"]:
        adv, fav, opn, last = (e - l) / w, (h - e) / w, (e - o) / w, (c[-1] - e) / w if len(c) else 0.0
    else:
        adv, fav, opn, last = (h - e) / w, (e - l) / w, (o - e) / w, (e - c[-1]) / w if len(c) else 0.0
    if s["limit"] and len(fav):
        fav = fav.copy()
        fav[0] = -np.inf          # Füll-Minute: nur der Stop zählt
    return adv, fav, opn, last


def outcomes(mx: Matrices, sig: list[dict], cost_pct: float) -> pd.DataFrame:
    """Je Signal MFE/MAE bis Session-Ende und R für jedes Stop×Ziel-Paar."""
    rows = []
    cost = cost_pct / 100
    for s in sig:
        adv, fav, opn, last = _paths(mx, s)
        if not len(adv):
            continue
        r = {"session": s["session"], "rule": s["rule"], "mae": float(np.max(adv)),
             "mfe": float(np.max(fav[np.isfinite(fav)], initial=0.0))}
        cadv, cfav = np.maximum.accumulate(adv), np.maximum.accumulate(fav)
        for st in STOPS:
            hit_s = np.flatnonzero(cadv >= st)
            ks = hit_s[0] if len(hit_s) else len(adv)
            # Stop gerissen: Ausführung zum Stop oder schlechter, wenn die Minute schon jenseits öffnet
            loss = -max(st, opn[ks]) / st if ks < len(adv) else None
            fee = 2 * s["entry"] * cost / (st * s["w"])
            for tg in TARGETS:
                hit_t = np.flatnonzero(cfav >= tg)
                kt = hit_t[0] if len(hit_t) else len(adv)
                if ks <= kt and loss is not None:
                    R = loss
                elif kt < len(adv):
                    R = tg / st
                else:
                    R = last / st
                r[key(st, tg)] = R - fee
        rows.append(r)
    return pd.DataFrame(rows)


def grid(o: pd.DataFrame) -> pd.DataFrame:
    """Ø R je Stop (Zeilen) × Ziel (Spalten)."""
    return pd.DataFrame({tg: [o[key(st, tg)].mean() for st in STOPS] for tg in TARGETS}, index=list(STOPS))


def best_pair(o: pd.DataFrame) -> tuple[float, float] | None:
    if len(o) < MIN_LEARN:
        return None
    g = grid(o)
    st, tg = np.unravel_index(np.nanargmax(g.to_numpy()), g.shape)
    return STOPS[st], TARGETS[tg]
