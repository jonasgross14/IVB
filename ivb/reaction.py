"""Hält ein Level oder wird es gebrochen? – je Level und Session, mit Vergleich gegen Stellen daneben.

Regel (symmetrisch, damit Zufall bei etwa 50 % läge):

1. **Berührung:** erste Minute ab IVB-Ende, in der das Level zwischen Tief/Hoch (inkl. vorherigem Close)
   liegt – wie die Berührungszeiten in :mod:`ivb.scenarios`. Die Seite, von der der Preis kommt, ergibt sich
   aus dem Close davor (darunter → Widerstand, darüber → Unterstützung).
2. **Gehalten (✓):** Der Preis läuft danach ``REV`` IVB-Breiten vom Level zurück, bevor er ``REV`` Breiten
   jenseits des Levels war.
3. **Gebrochen (✗):** umgekehrt. Beides in derselben Minute zählt als gebrochen.
4. **Offen:** bis Session-Ende keins von beiden.

Vergleich: dieselbe Regel an Stellen ``Level ± 0,25 / 0,5 Breiten`` in denselben Sessions. Hält das echte
Level nicht häufiger als die Stellen daneben, hat es keinen Vorteil.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REV = 0.5
KEYS = ("ivb_high", "ivb_low", "prot_up", "prot_dn", "ext_avg_up", "ext_avg_dn", "std1_up", "std1_dn",
        "std2_up", "std2_dn", "std3_up", "std3_dn", "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low")
GROUPS = {"IVB-Rand": ("ivb_high", "ivb_low"), "PROT": ("prot_up", "prot_dn"), "EXT AVG": ("ext_avg_up", "ext_avg_dn"),
          "STD-1": ("std1_up", "std1_dn"), "STD-2/3": ("std2_up", "std2_dn", "std3_up", "std3_dn"),
          "Vortags-IVB": ("pd_ivb_high", "pd_ivb_mid", "pd_ivb_low")}
OFFSETS = (-0.5, -0.25, 0.25, 0.5)


def react(H: np.ndarray, L: np.ndarray, C: np.ndarray, v: float, w: float, ivb: int, rev: float = REV) -> tuple[int, int, int]:
    """(Berührungsminute, Ergebnis, Entscheidungsminute) – Ergebnis 1 gehalten, −1 gebrochen, 0 offen;
    ohne Berührung (−1, 0, −1). Nur vorhandene Minuten (NaN beendet die Suche wie ein Session-Ende)."""
    if not (np.isfinite(v) and w > 0):
        return -1, 0, -1
    bad = np.flatnonzero(~np.isfinite(C[ivb:]))
    n = ivb + (bad[0] if len(bad) else len(C) - ivb)        # nur bis zur ersten fehlenden Minute
    if n <= ivb:
        return -1, 0, -1
    prev = C[ivb - 1:n - 1] if ivb else np.r_[C[0], C[:n - 1]]
    hit = np.flatnonzero((np.minimum(L[ivb:n], prev) <= v) & (v <= np.maximum(H[ivb:n], prev)))
    if not len(hit):
        return -1, 0, -1
    t = ivb + int(hit[0])
    up = C[t - 1] <= v  # von unten → Widerstand
    far, back = (v + rev * w, v - rev * w) if up else (v - rev * w, v + rev * w)
    br = np.flatnonzero(H[t:n] >= far if up else L[t:n] <= far)
    hd = np.flatnonzero(L[t + 1:n] <= back if up else H[t + 1:n] >= back)
    mb = t + int(br[0]) if len(br) else n
    mh = t + 1 + int(hd[0]) if len(hd) else n
    if mb == n and mh == n:
        return t, 0, -1
    return (t, -1, mb) if mb <= mh else (t, 1, mh)


def session_reactions(H, L, C, lv: dict, ivb: int) -> dict:
    """{Level: (Berührung, Ergebnis, Entscheidung)} für eine Session; ``lv`` mit IVB-High/Low und Levels."""
    w = lv["ivb_high"] - lv["ivb_low"]
    out = {}
    for k in KEYS:
        v = lv.get(k)
        if v is None or not np.isfinite(v):
            continue
        out[k] = react(H, L, C, float(v), w, ivb)
    return out


def table(mx, lv: pd.DataFrame, days, ivb: int) -> pd.DataFrame:
    """Eine Zeile je Session × Level × Versatz (0 = echtes Level): Berührung und Ergebnis."""
    rows = []
    for d in days:
        i = mx.index.get_loc(d)
        H, L, C = mx.high[i], mx.low[i], mx.close[i]
        r = lv.loc[d]
        w = r["ivb_high"] - r["ivb_low"]
        for k in KEYS:
            v = r.get(k)
            if v is None or not np.isfinite(v):
                continue
            for off in (0.0, *OFFSETS):
                t, res, _ = react(H, L, C, float(v) + off * w, w, ivb)
                if t >= 0:
                    rows.append({"d": d, "k": k, "off": off, "res": res})
    return pd.DataFrame(rows, columns=["d", "k", "off", "res"])


def summary(R: pd.DataFrame) -> pd.DataFrame:
    """Je Level-Gruppe: wie oft gehalten am Level und daneben (offene Fälle zählen nicht)."""
    out = []
    for g, keys in GROUPS.items():
        x = R[R["k"].isin(keys) & (R["res"] != 0)]
        a, b = x[x["off"] == 0], x[x["off"] != 0]
        if a.empty:
            continue
        pa, pb = (a["res"] > 0).mean(), (b["res"] > 0).mean() if len(b) else np.nan
        se = np.sqrt(pb * (1 - pb) / len(a)) if len(b) and 0 < pb < 1 else np.nan
        out.append({"Level": g, "entschieden": len(a), "gehalten am Level": pa * 100, "gehalten daneben": pb * 100,
                    "Unterschied": (pa - pb) * 100, "z": (pa - pb) / se if se and np.isfinite(se) else np.nan})
    return pd.DataFrame(out)
