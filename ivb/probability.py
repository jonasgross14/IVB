"""Wahrscheinlichkeiten rund um die IVB – ohne Trades, ohne Stop-Annahmen.

Alles in IVB-Breiten und nur aus IVB und Kursverlauf; die IVB stimmt mit MMT exakt überein,
deshalb gilt das für die ganze Historie.

* **Erster Ausbruch:** erste Minute ab IVB-Ende mit High über IVB-High bzw. Low unter IVB-Low.
* **Rückkehr:** erste 1m-Kerze danach, die *in* der IVB schließt.
* **Tiefe vor der Rückkehr:** größte Ausdehnung jenseits des Ausbruchsrands bis zur Rückkehr.
* **Gegenseite:** der andere IVB-Rand wird danach berührt.
* **Wendepunkte:** Zickzack auf 1m-High/Low (ab Session-Beginn, gezählt ab IVB-Ende); ein Hoch/Tief zählt, sobald der Preis
  danach mindestens ``PIVOT_REV`` Breiten und ``PIVOT_PCT`` % in die andere Richtung lief.
* **Umkehrquote** eines Bereichs: Anteil der Sessions, die dort gedreht haben, unter allen, die ihn erreicht haben.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .scenarios import Matrices

PIVOT_REV = 0.5                            # Umkehr in IVB-Breiten, ab der ein Wendepunkt zählt
PIVOT_PCT = 0.3                            # … und mindestens so viel % vom Preis
DEPTHS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
BUCKETS = ((0, .25), (.25, .5), (.5, 1), (1, 2), (2, np.inf))
AGAIN = 0.25                               # „erneut raus“: mindestens so viele Breiten jenseits des Rands
CURVE_X = np.round(np.arange(0, 4.01, 0.1), 2)


def session_paths(mx: Matrices, hi: np.ndarray, lo: np.ndarray, ivb: int = 15) -> pd.DataFrame:
    """Eine Zeile je Session: erster Ausbruch, Rückkehr, Gegenseite, Ausdehnungen, Close-Lage."""
    rows = []
    n = mx.length
    for i in range(len(mx.index)):
        H, L, C = mx.high[i], mx.low[i], mx.close[i]
        w = hi[i] - lo[i]
        if not (w > 0) or not np.isfinite(H[ivb:]).all():
            rows.append({"ok": False})
            continue
        up = np.flatnonzero(H[ivb:] > hi[i])
        dn = np.flatnonzero(L[ivb:] < lo[i])
        fu = up[0] + ivb if len(up) else n
        fd = dn[0] + ivb if len(dn) else n
        if fu == n and fd == n:
            rows.append({"ok": True, "side": "keiner"})
            continue
        if fu == fd:   # beide Ränder in derselben Minute: die weitere Ausdehnung entscheidet
            is_up = (H[fu] - hi[i]) >= (lo[i] - L[fd])
        else:
            is_up = fu < fd
        b = fu if is_up else fd
        if is_up:
            beyond = (H[b:] - hi[i]) / w
            opp_beyond = (lo[i] - L[b:]) / w
        else:
            beyond = (lo[i] - L[b:]) / w
            opp_beyond = (H[b:] - hi[i]) / w
        inside = np.flatnonzero((C[b:] <= hi[i]) & (C[b:] >= lo[i]))
        r = inside[0] if len(inside) else None
        depth = float(np.max(beyond[: (r + 1) if r is not None else None]))
        again = bool(r is not None and np.any(beyond[r + 1:] >= AGAIN))
        cl = C[n - 1]
        sgn = 1 if is_up else -1
        close = ("Ausbruchsseite" if sgn * (cl - (hi[i] if is_up else lo[i])) > 0 else
                 "Gegenseite" if sgn * ((lo[i] if is_up else hi[i]) - cl) > 0 else "IVB")
        rows.append({"ok": True, "side": "oben" if is_up else "unten", "m": int(b), "returned": r is not None,
                     "depth": depth, "ext": float(np.max(beyond)), "opp": bool(np.any(opp_beyond > 0)),
                     "opp_ext": float(max(0.0, np.max(opp_beyond))), "again": again, "close": close})
    return pd.DataFrame(rows, index=mx.index)


def after_depth(p: pd.DataFrame) -> pd.DataFrame:
    """Ausbruch hat x Breiten erreicht, ohne Rückkehr in die IVB – was passiert danach?"""
    e = p[p["side"].isin(["oben", "unten"])]
    out = []
    for x in DEPTHS:
        g = e[e["depth"] >= x] if x > 0 else e
        if g.empty:
            continue
        out.append({"x": x, "n": len(g), "Rückkehr in die IVB": g["returned"].mean(),
                    "Gegenseite der IVB erreicht": g["opp"].mean(), "1 Breite weiter": (g["ext"] >= x + 1).mean(),
                    "Close jenseits Ausbruchsseite": (g["close"] == "Ausbruchsseite").mean(),
                    "Close in der IVB": (g["close"] == "IVB").mean(),
                    "Close jenseits Gegenseite": (g["close"] == "Gegenseite").mean()})
    return pd.DataFrame(out)


def after_return(p: pd.DataFrame) -> pd.DataFrame:
    """Der Preis ist zurück in der IVB – je nach Tiefe des Ausbruchs davor."""
    e = p[p["side"].isin(["oben", "unten"]) & p["returned"].fillna(False).astype(bool)]
    out = []
    for a, b in BUCKETS:
        g = e[(e["depth"] >= a) & (e["depth"] < b)]
        if g.empty:
            continue
        out.append({"a": a, "b": b, "n": len(g), "Gegenseite der IVB erreicht": g["opp"].mean(),
                    "erneut raus auf der Ausbruchsseite": g["again"].mean(),
                    "Close jenseits Ausbruchsseite": (g["close"] == "Ausbruchsseite").mean(),
                    "Close in der IVB": (g["close"] == "IVB").mean(),
                    "Close jenseits Gegenseite": (g["close"] == "Gegenseite").mean()})
    return pd.DataFrame(out)


def reach_curve(p: pd.DataFrame) -> pd.DataFrame:
    """P(Ausdehnung ≥ x) auf der Ausbruchs- und der Gegenseite."""
    e = p[p["side"].isin(["oben", "unten"])]
    ge = lambda v, x: (v >= x) if x > 0 else (v > 0)  # noqa: E731  (bei 0: Rand überschritten)
    return pd.DataFrame({"x": CURVE_X, "Ausbruchsseite": [ge(e["ext"], x).mean() for x in CURVE_X],
                         "Gegenseite": [ge(e["opp_ext"], x).mean() for x in CURVE_X]})


def reach_conditional(p: pd.DataFrame, froms=(0.5, 1.0, 1.5, 2.0), tos=(1.0, 1.5, 2.0, 3.0, 4.0)) -> pd.DataFrame:
    """P(Ausdehnung ≥ b | ≥ a) auf der Ausbruchsseite; Zeilen a, Spalten b."""
    e = p[p["side"].isin(["oben", "unten"])]
    return pd.DataFrame({b: [((e["ext"] >= b).sum() / (e["ext"] >= a).sum()) if b > a and (e["ext"] >= a).any()
                             else np.nan for a in froms] for b in tos}, index=list(froms))


def pivots(mx: Matrices, hi: np.ndarray, lo: np.ndarray, ivb: int = 15, rev: float = PIVOT_REV,
           rev_pct: float = PIVOT_PCT) -> list[np.ndarray]:
    """Bestätigte Wendepunkte je Session, als Lage zur IVB: 0 = IVB-Low, 1 = IVB-High (in IVB-Breiten).

    Ein Hoch/Tief zählt, sobald der Preis danach mindestens ``rev`` Breiten *und* ``rev_pct`` % vom Preis
    in die Gegenrichtung lief (die %-Schwelle verhindert Rauschen bei sehr schmalen IVBs).
    """
    out = []
    for i in range(len(mx.index)):
        w = hi[i] - lo[i]
        H, L = mx.high[i], mx.low[i]
        ok = np.isfinite(H) & np.isfinite(L)
        idx, H, L = np.flatnonzero(ok), H[ok], L[ok]
        if not (w > 0) or len(H) < 2:
            out.append(np.array([]))
            continue
        th = max(rev * w, rev_pct / 100 * (hi[i] + lo[i]) / 2)
        pts = []
        trend = 0                  # +1 sucht ein Hoch, −1 ein Tief, 0 noch offen
        hx, lx, hk, lk = H[0], L[0], idx[0], idx[0]
        # Zickzack schon ab Session-Beginn, damit der Stand bei IVB-Ende kein Scheinwendepunkt wird;
        # gezählt werden nur Wendepunkte ab IVB-Ende.
        for k, h, l in zip(idx[1:], H[1:], L[1:]):
            if trend >= 0 and h > hx:
                hx, hk = h, k
            if trend <= 0 and l < lx:
                lx, lk = l, k
            if trend >= 0 and hx - l >= th:          # Hoch bestätigt
                if hk >= ivb:
                    pts.append(hx)
                trend, lx, lk = -1, l, k
            elif trend <= 0 and h - lx >= th:        # Tief bestätigt
                if lk >= ivb:
                    pts.append(lx)
                trend, hx, hk = 1, h, k
        out.append((np.array(pts) - lo[i]) / w)
    return out


def turn_rates(piv: list[np.ndarray], mx: Matrices, hi: np.ndarray, lo: np.ndarray, ivb: int = 15,
               x0: float = -3.0, x1: float = 4.0, step: float = 0.1) -> pd.DataFrame:
    """Je Bereich (Lage zur IVB): wie oft lief der Preis hindurch und wie oft drehte er dort?

    Umkehrquote = Sessions mit Wendepunkt im Bereich / Sessions, die den Bereich erreicht haben.
    """
    edges = np.round(np.arange(x0, x1 + step / 2, step), 2)
    nb = len(edges) - 1
    seen, turned = np.zeros(nb), np.zeros(nb)
    for i, pv in enumerate(piv):
        w = hi[i] - lo[i]
        if not (w > 0):
            continue
        H, L = mx.high[i, ivb:], mx.low[i, ivb:]
        if not np.isfinite(H).any():
            continue
        top, bot = (np.nanmax(H) - lo[i]) / w, (np.nanmin(L) - lo[i]) / w
        seen += (edges[1:] > bot) & (edges[:-1] <= top)
        if len(pv):
            k = np.unique(np.clip(np.searchsorted(edges, pv, side="right") - 1, -1, nb))
            k = k[(k >= 0) & (k < nb)]
            turned[k] += 1
    return pd.DataFrame({"von": edges[:-1], "bis": edges[1:], "erreicht": seen, "gedreht": turned,
                         "Umkehrquote": np.where(seen > 0, turned / np.maximum(seen, 1), np.nan)})


def turn_near_level(piv: list[np.ndarray], mx: Matrices, hi: np.ndarray, lo: np.ndarray, level: np.ndarray,
                    upper: bool, ivb: int = 15, half: float = 0.65, step: float = 0.1) -> pd.DataFrame:
    """Umkehrquote je Abstand zum Level (in IVB-Breiten; positiv = jenseits des Levels, von der IVB weg)."""
    edges = np.round(np.arange(-half, half + step / 2, step), 2)
    nb = len(edges) - 1
    seen, turned = np.zeros(nb), np.zeros(nb)
    sg = 1 if upper else -1
    for i, pv in enumerate(piv):
        w = hi[i] - lo[i]
        if not (w > 0) or not np.isfinite(level[i]):
            continue
        H, L = mx.high[i, ivb:], mx.low[i, ivb:]
        if not np.isfinite(H).any():
            continue
        a, b = sorted((sg * (np.nanmax(H) - level[i]) / w, sg * (np.nanmin(L) - level[i]) / w))
        seen += (edges[1:] > a) & (edges[:-1] <= b)
        if len(pv):
            x = sg * (pv * w + lo[i] - level[i]) / w
            k = np.unique(np.searchsorted(edges, x, side="right") - 1)
            k = k[(k >= 0) & (k < nb)]
            turned[k] += 1
    mid = np.round((edges[:-1] + edges[1:]) / 2, 2)
    return pd.DataFrame({"x": mid, "erreicht": seen, "gedreht": turned,
                         "Umkehrquote": np.where(seen > 0, turned / np.maximum(seen, 1), np.nan)})


def at_vs_beside(t: pd.DataFrame, near: float = 0.06, far: tuple[float, float] = (0.25, 0.66)) -> dict:
    """Umkehrquote direkt am Level gegen etwas daneben, mit z-Wert (Zwei-Anteile-Test)."""
    a = t[t["x"].abs() < near]
    b = t[(t["x"].abs() >= far[0]) & (t["x"].abs() < far[1])]
    n1, k1, n2, k2 = a["erreicht"].sum(), a["gedreht"].sum(), b["erreicht"].sum(), b["gedreht"].sum()
    p1, p2 = (k1 / n1 if n1 else np.nan), (k2 / n2 if n2 else np.nan)
    pp = (k1 + k2) / (n1 + n2) if n1 + n2 else np.nan
    se = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2)) if n1 and n2 else np.nan
    return {"n": int(n1), "am Level": p1, "daneben": p2, "z": (p1 - p2) / se if se else np.nan}


# ---------------------------------------------------------------------------------------------------------
# Live: Quoten passend zur aktuellen Lage in der laufenden Session
#
# Zustände (nur aus Minuten vor dem Stand):
#   vor     – noch kein Ausbruch aus der IVB
#   raus    – ausgebrochen, noch nicht zurück (Tiefe = größte Ausdehnung bisher)
#   zurück  – nach dem Ausbruch wieder in der IVB, Gegenseite noch nicht berührt (Tiefe = vor der Rückkehr)
#   beide   – beide Seiten der IVB berührt
# Je Zustand, Tiefe und Tageszeit: was bis Session-Ende passierte. Gezählt wird jeder 5-min-Stand (so ist
# die Quote genau die Antwort auf „ich bin jetzt in diesem Zustand“); n = Zahl der Sessions dahinter.

LIVE_STEP = 5
TIME_EDGES = (15, 60, 150, 270, 390)          # Minuten nach Session-Start
LIVE_COLS = ("n", "out", "ret", "opp", "more", "A", "I", "G")


def _bucket(x: float) -> int:
    for j, (a, b) in enumerate(BUCKETS):
        if a <= x < b:
            return j
    return len(BUCKETS) - 1


def live_states(mx: Matrices, hi: np.ndarray, lo: np.ndarray, ivb: int = 15, step: int = LIVE_STEP) -> pd.DataFrame:
    """Je Session und Stand (alle ``step`` Minuten): Zustand und was danach bis Session-Ende passierte.

    Ausgänge relativ zur Ausbruchsseite: A = Close jenseits der Ausbruchsseite, I = in der IVB,
    G = jenseits der Gegenseite. Im Zustand „vor“ absolut: A = über, G = unter der IVB.
    """
    rows = []
    n = mx.length
    for i in range(len(mx.index)):
        H, L, C = mx.high[i], mx.low[i], mx.close[i]
        w = hi[i] - lo[i]
        if not (w > 0) or not np.isfinite(H[ivb:]).all():
            continue
        cl = C[n - 1]
        up = np.flatnonzero(H[ivb:] > hi[i])
        dn = np.flatnonzero(L[ivb:] < lo[i])
        fu = up[0] + ivb if len(up) else n
        fd = dn[0] + ivb if len(dn) else n
        abs_close = 0 if cl > hi[i] else 2 if cl < lo[i] else 1
        if fu == n and fd == n:
            b = n
        else:
            is_up = (H[fu] - hi[i]) >= (lo[i] - L[fd]) if fu == fd else fu < fd
            b = fu if is_up else fd
            sg = 1 if is_up else -1
            beyond = np.zeros(n)
            opp = np.zeros(n)
            beyond[b:] = ((H[b:] - hi[i]) if is_up else (lo[i] - L[b:])) / w
            opp[b:] = ((lo[i] - L[b:]) if is_up else (H[b:] - hi[i])) / w
            ins = np.flatnonzero((C[b:] <= hi[i]) & (C[b:] >= lo[i]))
            r = ins[0] + b if len(ins) else n
            oo = np.flatnonzero(opp[b:] > 0)
            om = oo[0] + b if len(oo) else n
            cmax = np.maximum.accumulate(beyond)              # bis einschließlich Minute m
            smax = np.maximum.accumulate(beyond[::-1])[::-1]  # ab Minute m
            depth = cmax[r] if r < n else cmax[-1]            # vor der Rückkehr
            rel = 0 if sg * (cl - (hi[i] if is_up else lo[i])) > 0 else \
                2 if sg * ((lo[i] if is_up else hi[i]) - cl) > 0 else 1
        for m in range(ivb, n, step):
            tb = int(np.searchsorted(TIME_EDGES, m, side="right") - 1)
            row = {"s": i, "t": tb, "out": np.nan, "ret": np.nan, "opp": np.nan, "more": np.nan}
            if b >= m:
                row.update(st="vor", d=-1, out=float(b < n), c=abs_close)
            elif om < m:
                row.update(st="beide", d=-1, c=rel)
            elif r < m:
                row.update(st="zurück", d=_bucket(depth), opp=float(om < n), c=rel)
            else:
                dsf = cmax[m - 1]
                row.update(st="raus", d=_bucket(dsf), ret=float(r < n), opp=float(om < n),
                           more=float(smax[m] >= dsf + 1), c=rel)
            rows.append(row)
    R = pd.DataFrame(rows)
    for j, k in enumerate("AIG"):
        R[k] = (R["c"] == j).astype(float)
    return R


def live_table(R: pd.DataFrame) -> dict:
    """Quoten je Feld „Zustand|Tiefe|Tageszeit“ (Tageszeit * = alle) für den Browser."""
    out = {}
    vals = ["out", "ret", "opp", "more", "A", "I", "G"]
    for by_t in (True, False):
        keys = ["st", "d", "t"] if by_t else ["st", "d"]
        g = R.groupby(keys)
        agg, cnt = g[vals].mean(), g["s"].nunique()
        for idx, row in agg.iterrows():
            st, d = idx[0], idx[1]
            k = f"{st}|{d}|{idx[2] if by_t else '*'}"
            out[k] = [int(cnt[idx])] + [None if not np.isfinite(v) else round(float(v), 3) for v in row[vals]]
    return out


def live_check(R: pd.DataFrame, test_from: int) -> pd.DataFrame:
    """Gelernt auf den Sessions vor ``test_from``, geprüft danach: Brier gegen die pauschale Quote
    (gleiche Tageszeit, ohne Zustand). Geprüft wird jeder 30-min-Stand."""
    tr, te = R[R["s"] < test_from], R[(R["s"] >= test_from)]
    te = te.groupby("s").nth(slice(None, None, 6)) if len(te) else te
    tab = live_table(tr)

    def look(r, col):
        for t in (r["t"], "*"):
            v = tab.get(f"{r['st']}|{r['d']}|{t}")
            if v and v[0] >= 30:
                return v[1 + ["out", "ret", "opp", "more", "A", "I", "G"].index(col)]
        return np.nan

    rows = []
    for col, lab, mask in (("ret", "Rückkehr in die IVB", te["st"] == "raus"),
                           ("opp", "Gegenseite erreicht", te["st"].isin(["raus", "zurück"])),
                           ("A", "Close jenseits der Ausbruchsseite", te["st"] != "vor")):
        x = te[mask]
        p = np.array([look(r, col) for _, r in x.iterrows()], float)
        y = x[col].to_numpy(float)
        base = tr[tr["st"].isin(x["st"].unique())].groupby("t")[col].mean()
        pb = x["t"].map(base).to_numpy(float)
        ok = np.isfinite(p) & np.isfinite(pb)
        rows.append({"Quote": lab, "Stände": int(ok.sum()), "eingetreten": y[ok].mean(),
                     "Brier live": np.mean((p[ok] - y[ok]) ** 2), "Brier pauschal": np.mean((pb[ok] - y[ok]) ** 2)})
    return pd.DataFrame(rows)
