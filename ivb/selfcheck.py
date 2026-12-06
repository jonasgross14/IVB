"""Selbstkontrolle der Chart-Prognosen – ohne Blick in die Zukunft, genau wie im Browser gerechnet.

* Korridor: Für jede Session und mehrere Uhrzeiten werden die Quantile 10/25/75/90 % aus den
  `FAN_N` Sessions davor gebildet (Bewegung ab jetzt in IVB-Breiten). Gemessen wird, wie oft der
  tatsächliche Verlauf im dunklen (Soll 50 %) bzw. hellen Band (Soll 80 %) lag.
* Vergleichssessions: aus den letzten ``SIM_WIN`` Sessions die ``QUOTE_N`` bzw. ``FAN_N`` mit der ähnlichsten
  relativen IVB-Breite (Breite / Median der ``WIDTH_N`` Sessions davor, verglichen auf log-Skala). Schmale
  IVB laufen in Breiten gerechnet deutlich weiter als breite.
* Level-Quoten: Für jede MMT-Session, Uhrzeit und noch nicht erreichte Level wird die Quote gebildet
  wie in „Nächste Levels" – aus den letzten `QUOTE_N` Sessions oder nur aus früheren MMT-Sessions –
  und mit dem verglichen, was danach passierte. Die bessere Quelle wird Standard auf der Seite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FAN_N = 100                       # Korridor: so viele Sessions davor (alle Tage)
SIM_WIN = 300                     # Vergleichssessions: aus so vielen jüngsten Sessions …
WIDTH_N = 20                      # … die mit der ähnlichsten IVB-Breite (relativ zum Median dieser Sessions davor)
SNAP = (30, 60, 120, 180, 240, 300)  # Uhrzeiten = Minuten nach Session-Start
QUOTE_N = 100                     # Quoten: so viele Sessions davor (alle Tage)
MMT_MIN = 30                      # erst ab so vielen MMT-Sessions darf „nur MMT" Standard werden
MIN_N = 5                         # ab so vielen Vergleichsfällen zeigt die Seite eine Quote
LEVEL_KEYS_SKIP = ("acc_up", "acc_dn")


def _arr(path: list[list]) -> np.ndarray:
    A = np.full((len(path), 78), np.nan)
    for i, p in enumerate(path):
        for j, v in enumerate(p[:78]):
            if v is not None:
                A[i, j] = v / 100
    return A


def rel_width(W) -> np.ndarray:
    """log(Breite / Median der WIDTH_N Breiten davor); 0 solange es zu wenige Sessions davor gibt."""
    W = np.asarray(W, float)
    out = np.zeros(len(W))
    for i in range(WIDTH_N, len(W)):
        m = np.median(W[i - WIDTH_N:i])
        if W[i] > 0 and m > 0:
            out[i] = np.log(W[i] / m)
    return out


def near(cand: list[int], i: int, lr: np.ndarray | None, k: int) -> list[int]:
    """Aus den Kandidaten (jüngste zuerst) die k mit der ähnlichsten relativen IVB-Breite; ohne ``lr`` die k jüngsten."""
    if lr is None:
        return cand[:k]
    c = np.asarray(cand, int)
    return c[np.argsort(np.abs(lr[c] - lr[i]), kind="stable")[:k]].tolist() if len(c) else []


def fan_coverage(path: list[list], test: list[int], n_prev: int = FAN_N, lr: np.ndarray | None = None) -> dict:
    """Trefferquote der Bänder und Pinball-Verlust (kleiner = besser); ``lr`` = relative Breiten für die Auswahl."""
    A = _arr(path)
    qs = np.array([.1, .25, .75, .9])
    pin = []
    h50 = h80 = tot = 0
    for i in test:
        for M in SNAP:
            k0 = M // 5 - 1
            if np.isnan(A[i, k0]):
                continue
            cand = [x for x in range(i - 1, -1, -1) if not np.isnan(A[x, k0])][:SIM_WIN if lr is not None else n_prev]
            prev = near(cand, i, lr, n_prev)
            if len(prev) < 3:
                continue
            for j in range(k0 + 1, 78):
                if np.isnan(A[i, j]):
                    continue
                v = A[prev, j] - A[prev, k0]
                v = v[~np.isnan(v)]
                if len(v) < 3:
                    continue
                x = A[i, j] - A[i, k0]
                q = np.quantile(v, qs)
                q10, q25, q75, q90 = q
                h50 += q25 <= x <= q75
                h80 += q10 <= x <= q90
                pin.append(np.mean(np.maximum(qs * (x - q), (qs - 1) * (x - q))))
                tot += 1
    return {"dunkel": h50 / tot * 100 if tot else np.nan, "hell": h80 / tot * 100 if tot else np.nan, "n": tot,
            "pinball": float(np.mean(pin)) if pin else np.nan}


def level_forecasts(T: dict, path: list[list], ismmt: list[int], basis: str = "last", lr: np.ndarray | None = None,
                    tage: list[int] | None = None) -> pd.DataFrame:
    """Alle Quoten, die die Seite an den MMT-Tagen (oder ``tage``) zu den Uhrzeiten SNAP gezeigt hätte, mit Ergebnis.

    basis = "last": QUOTE_N Sessions davor (alle Tage; mit ``lr`` die ähnlichsten der letzten SIM_WIN, sonst die
    jüngsten), "mmt": nur frühere MMT-Sessions (mit ``lr`` ab mehr als QUOTE_N die ähnlichsten QUOTE_N).
    """
    A = _arr(path)
    keys = [k for k in T if k not in LEVEL_KEYS_SKIP]
    Tn = {k: np.array(v) for k, v in T.items()}
    mm = [i for i, f in enumerate(ismmt) if f]
    rows = []
    for i in (mm if tage is None else tage):
        pos = int(np.searchsorted(mm, i))
        for M in SNAP:
            k0 = M // 5 - 1
            if np.isnan(A[i, k0]):
                continue
            if basis == "mmt":
                an = [x for x in mm[:pos][::-1] if not np.isnan(A[x, k0])]
                an = near(an, i, lr, QUOTE_N) if len(an) > QUOTE_N else an
            else:
                an = [x for x in range(i - 1, -1, -1) if not np.isnan(A[x, k0])][:SIM_WIN if lr is not None else QUOTE_N]
                an = near(an, i, lr, QUOTE_N)
            for k in keys:
                t = Tn[k][i]
                if 0 <= t < M:          # schon erreicht
                    continue
                tt = Tn[k][an]
                pool = tt[~((tt >= 0) & (tt < M))]
                if len(pool) < MIN_N:
                    continue
                rows.append({"tag": i, "M": M, "level": k, "p": float((pool >= M).mean()), "n": len(pool),
                             "eingetreten": int(t >= M)})
    return pd.DataFrame(rows)


def level_table(f: pd.DataFrame) -> pd.DataFrame:
    bins = [0, .1, .3, .5, .7, .9, 1.0001]
    labs = ["0–10 %", "10–30 %", "30–50 %", "50–70 %", "70–90 %", "90–100 %"]
    f = f.assign(b=pd.cut(f["p"], bins, right=False, labels=labs))
    g = f.groupby("b", observed=False).agg(Quoten=("p", "size"), angezeigt=("p", "mean"), eingetreten=("eingetreten", "mean"))
    g["angezeigt"] *= 100
    g["eingetreten"] *= 100
    return g.reset_index().rename(columns={"b": "angezeigte Quote"})


def brier(f: pd.DataFrame) -> tuple[float, float]:
    """Brier-Score der Quoten und einer einfachen Vergleichsquote (Gesamt-Trefferrate aller früheren Fälle)."""
    if f.empty:
        return np.nan, np.nan
    b = float(((f["p"] - f["eingetreten"]) ** 2).mean())
    base = f["eingetreten"].expanding().mean().shift().fillna(.5)
    return b, float(((base - f["eingetreten"]) ** 2).mean())


def carry_vs_formula(levels: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """Wie nah kommen eigene Formel und Fortschreibung an die MMT-Faktoren eines Tages?

    ``levels`` = eigene Levels *ohne* MMT-Ersatz. Fortschreibung = jüngste MMT-Faktoren der Vortage
    (höchstens CARRY_DAYS alt). Fehler in IVB-Breiten, je Faktor gemittelt.
    """
    from .validation import last_factors, mmt_factors
    rows = []
    for d in sorted(ref):
        if d not in levels.index:
            continue
        hi, lo = levels.at[d, "ivb_high"], levels.at[d, "ivb_low"]
        w = hi - lo
        if not w > 0:
            continue
        truth = mmt_factors(ref[d], hi, lo)
        own = {"prot": (levels.at[d, "prot_up"] - hi) / w, "avg": (levels.at[d, "ext_avg_up"] - hi) / w,
               "std": (levels.at[d, "std1_up"] - levels.at[d, "ext_avg_up"]) / w}
        prev = last_factors(ref, levels, d)
        for k, v in truth.items():
            rows.append({"tag": d, "faktor": k, "formel": abs(own[k] - v),
                         "fort": abs(prev[k][0] - v) if k in prev else np.nan})
    return pd.DataFrame(rows)


def compare_bases(f_last: pd.DataFrame, f_mmt: pd.DataFrame, n_mmt: int) -> dict:
    """Brier-Score beider Quellen auf denselben Quoten und die Empfehlung für den Standard."""
    key = ["tag", "M", "level"]
    if f_last.empty or f_mmt.empty:
        return {"n": 0, "last": np.nan, "mmt": np.nan, "best": "last"}
    m = f_last.merge(f_mmt, on=key, suffixes=("_l", "_m"))
    bl = float(((m["p_l"] - m["eingetreten_l"]) ** 2).mean())
    bm = float(((m["p_m"] - m["eingetreten_m"]) ** 2).mean())
    return {"n": len(m), "last": bl, "mmt": bm, "best": "mmt" if n_mmt >= MMT_MIN and bm < bl else "last"}
