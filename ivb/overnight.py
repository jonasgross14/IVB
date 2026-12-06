"""Die Nacht zwischen zwei Sessions: Korridor bis zur nächsten Eröffnung und Vorschau auf die nächste Session.

Nachts taugt die IVB-Breite nicht als Maßstab (die Nachtspanne streut in IVB-Breiten deutlich stärker
als in Prozent). Deshalb wird in Basispunkten (bp, 0,01 %) relativ zum Session-Close gerechnet und jede
Nacht auf die Schwankung der Nächte davor normiert:

* **Skala** einer Nacht = Median der Nachtspannen (Hoch − Tief in bp) der ``SCALE_N`` Nächte davor.
* **Vergleichsnächte:** die letzten ``NIGHT_N`` Nächte vor einer Session gleicher Art (Werktag bzw.
  Wochenende) – am Wochenende ist die IVB etwa halb so breit und der Markt ruhiger.
* **Korridor:** Bewegung ab jetzt aus diesen Vergleichsnächten, je Nacht mit
  Skala(heute) / Skala(damals) umgerechnet, davon die Quantile 10/25/75/90 %.
* **Vorschau:** dieselbe Umrechnung für Hoch/Tief der nächsten Session und die Breite der nächsten IVB.

Alles ohne Blick in die Zukunft; geprüft wird es in :func:`fan_check`, :func:`touch_check` und
:func:`width_check` auf den jüngsten Nächten, die bei der Rechnung nicht verwendet wurden.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP = 15            # Minuten je Schritt
NIGHT_MIN = 1050     # Session-Ende bis nächste Eröffnung (16:00 → 9:30 New York)
NSTEPS = NIGHT_MIN // STEP
SCALE_N = 20         # Nächte für die Skala
NIGHT_N = 100        # Nächte für Korridor und Vorschau
TEST_N = 365         # so viele jüngste Nächte prüft die Selbstkontrolle
STARTS = (0, 24, 48)  # Startpunkte der Prüfung: Session-Ende, +6 h, +12 h


def nights(df: pd.DataFrame, sess: pd.DataFrame, length: int, ivb: int, open_of) -> pd.DataFrame:
    """Eine Zeile je Nacht (benannt nach der Session davor), Werte in bp relativ zum Session-Close.

    p: Session-Close (0) und Close am Ende jedes 15-min-Schritts (NSTEPS + 1 Werte), r: Nachtspanne, h/l: Hoch/Tief der nächsten
    Session, w: Breite der nächsten IVB, we: nächste Session am Wochenende, scale: Median von r der SCALE_N
    gültigen Nächte davor. ``open_of(Tag)`` liefert den Session-Open in UTC. Nächte, in denen die Uhr
    umgestellt wird (Nacht ≠ NIGHT_MIN Minuten), fehlen.
    """
    s = df.set_index("ts")[["high", "low", "close"]].sort_index()
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    t0 = s.index[0].floor("D")
    grid = pd.date_range(t0, s.index[-1], freq="min")
    s = s.reindex(grid)
    H, L, C = (s[c].to_numpy(float) for c in ("high", "low", "close"))
    Cf = s["close"].ffill().to_numpy(float)
    n = len(grid)
    rows = {}
    for d in sess.index:
        o = int((open_of(d) - t0) / pd.Timedelta(minutes=1))
        a = o + length
        b = int((open_of(d + pd.Timedelta(days=1)) - t0) / pd.Timedelta(minutes=1))
        e = b + length
        if b - a != NIGHT_MIN or o < 0 or e > n or not np.isfinite(C[a - 1]):
            continue
        hn, ln = H[a:b], L[a:b]
        if np.isfinite(hn).sum() < 0.95 * NIGHT_MIN or np.isfinite(H[b:e]).sum() < 0.95 * length \
                or not np.isfinite(H[b:b + ivb]).all():
            continue
        c = C[a - 1]
        bp = lambda x: (x / c - 1) * 1e4  # noqa: E731
        p = np.concatenate([[0.0], bp(Cf[a + STEP - 1:b:STEP])])   # p[0] = Session-Close, p[j] = nach j Schritten
        hi, lo = sess.at[d, "ivb_high"], sess.at[d, "ivb_low"]
        rows[d] = {"c": c, "p": p, "r": (np.nanmax(hn) - np.nanmin(ln)) / c * 1e4,
                   "h": bp(np.nanmax(H[b:e])), "l": bp(np.nanmin(L[b:e])),
                   "w": (np.max(H[b:b + ivb]) - np.min(L[b:b + ivb])) / c * 1e4,
                   "we": (d + pd.Timedelta(days=1)).weekday() >= 5, "ivh": bp(hi), "ivm": bp((hi + lo) / 2), "ivl": bp(lo)}
    N = pd.DataFrame.from_dict(rows, orient="index")
    N["scale"] = N["r"].shift(1).rolling(SCALE_N, min_periods=SCALE_N).median()
    return N[N["scale"].notna()]


def _prev(N: pd.DataFrame, t: int, n_prev: int = NIGHT_N) -> np.ndarray:
    """Die letzten ``n_prev`` Nächte vor Nacht ``t``, deren nächste Session dieselbe Art hat (Werktag/Wochenende)."""
    we = N["we"].to_numpy(bool)
    return np.flatnonzero(we[:t] == we[t])[-n_prev:]


def _first(N: pd.DataFrame, test_n: int) -> int:
    """Erste geprüfte Nacht: die jüngsten ``test_n``, aber erst wenn beide Arten ``NIGHT_N`` Vergleichsnächte haben."""
    we = N["we"].to_numpy(bool)
    ok = max(np.flatnonzero(we)[NIGHT_N - 1], np.flatnonzero(~we)[NIGHT_N - 1]) + 1 if we.sum() >= NIGHT_N and (~we).sum() >= NIGHT_N else len(N)
    return max(ok, len(N) - test_n)


def _paths(N: pd.DataFrame) -> np.ndarray:
    return np.vstack(N["p"].to_numpy())


def fan_check(N: pd.DataFrame, scaled: bool = True, test_n: int = TEST_N, starts=STARTS) -> dict:
    """Wie oft lag der tatsächliche Nachtverlauf im dunklen (Soll 50 %) bzw. hellen Band (Soll 80 %)?"""
    P, S = _paths(N), N["scale"].to_numpy()
    h50 = h80 = tot = 0
    width, pin = [], []
    qs = np.array([.1, .25, .75, .9])
    for t in range(_first(N, test_n), len(N)):
        pv = _prev(N, t)
        f = S[t] / S[pv] if scaled else np.ones(len(pv))
        for k in starts:
            for j in range(k + 1, NSTEPS + 1):
                v = (P[pv, j] - P[pv, k]) * f
                x = P[t, j] - P[t, k]
                q = np.quantile(v, qs)
                q10, q25, q75, q90 = q
                h50 += q25 <= x <= q75
                h80 += q10 <= x <= q90
                pin.append(np.mean(np.maximum(qs * (x - q), (qs - 1) * (x - q))))
                tot += 1
            v = (P[pv, -1] - P[pv, k]) * f
            width.append(np.quantile(v, .75) - np.quantile(v, .25))
    return {"dunkel": h50 / tot * 100, "hell": h80 / tot * 100, "n": tot, "breite": float(np.mean(width)) / 100,
            "pinball": float(np.mean(pin))}


def best_scaling(N: pd.DataFrame) -> tuple[bool, dict, dict]:
    """Mit oder ohne Normierung auf die Schwankung? Gewählt wird, was zuletzt besser traf (Pinball-Verlust)."""
    a, b = fan_check(N, True), fan_check(N, False)
    return a["pinball"] <= b["pinball"], a, b


def touch_prob(N: pd.DataFrame, t: int, k: int, level_bp_now: float, pv: np.ndarray, scaled: bool = True,
               P: np.ndarray | None = None) -> float:
    """Quote, dass die nächste Session ein Level berührt (Level in bp vom aktuellen Preis)."""
    P = _paths(N) if P is None else P
    S = N["scale"].to_numpy()
    f = S[t] / S[pv] if scaled else np.ones(len(pv))
    base = P[pv, k]
    lo = (N["l"].to_numpy()[pv] - base) * f
    hi = (N["h"].to_numpy()[pv] - base) * f
    return float(np.mean((lo <= level_bp_now) & (level_bp_now <= hi)))


CHECK_AT = ((0, "bei Session-Ende"), (24, "6 h danach"), (48, "12 h danach"), (64, "1,5 h vor Eröffnung"))


def touch_check(N: pd.DataFrame, scaled: bool = True, test_n: int = TEST_N, at=CHECK_AT) -> pd.DataFrame:
    """Brier der Quoten „Vortags-IVB wird in der nächsten Session berührt“ gegen die pauschale Quote,
    zu mehreren Zeitpunkten der Nacht (je näher die Eröffnung, desto mehr weiß man)."""
    P = _paths(N)
    keys = ("ivh", "ivm", "ivl")
    hit = {key: ((N["l"] <= N[key]) & (N[key] <= N["h"])).to_numpy() for key in keys}
    out = []
    for k, lab in at:
        bq = bp = 0.0
        n = 0
        for t in range(_first(N, test_n), len(N)):
            pv = _prev(N, t)
            now = P[t, k]
            for key in keys:
                p = touch_prob(N, t, k, N[key].iloc[t] - now, pv, scaled, P)
                y = hit[key][t]
                bq += (p - y) ** 2
                bp += (hit[key][pv].mean() - y) ** 2
                n += 1
        out.append({"Zeitpunkt": lab, "Quoten": n, "Brier Quote": bq / n, "Brier pauschal": bp / n})
    return pd.DataFrame(out)


def width_check(N: pd.DataFrame, scaled: bool = True, test_n: int = TEST_N) -> dict:
    """Wie oft lag die Breite der nächsten IVB in der angezeigten 50-%-Spanne?"""
    W, S, WE = N["w"].to_numpy(), N["scale"].to_numpy(), N["we"].to_numpy(bool)
    hit, ty = [], []
    for t in range(_first(N, test_n), len(N)):
        pv = _prev(N, t)
        q25, q75 = np.quantile(W[pv] * (S[t] / S[pv] if scaled else 1), [.25, .75])
        hit.append(q25 <= W[t] <= q75)
        ty.append(WE[t])
    hit, ty = np.array(hit, bool), np.array(ty, bool)
    pc = lambda m: hit[m].mean() * 100 if m.any() else np.nan  # noqa: E731
    return {"Treffer": pc(np.ones_like(hit)), "n": len(hit), "Werktag": pc(~ty), "Wochenende": pc(ty)}


def export(N: pd.DataFrame, tail: int = SCALE_N + 10) -> dict:
    """Für den Browser (bp × 10 als ganze Zahlen): die letzten ``NIGHT_N`` Nächte jeder Art und die jüngsten ``tail``
    Nächte am Stück (für die Skala)."""
    we = N["we"].to_numpy(bool)
    keep = set(np.flatnonzero(we)[-NIGHT_N:]) | set(np.flatnonzero(~we)[-NIGHT_N:]) | set(range(max(0, len(N) - tail), len(N)))
    T = N.iloc[sorted(keep)]
    i10 = lambda v: [int(round(x * 10)) for x in v]  # noqa: E731
    return {"step": STEP, "steps": NSTEPS, "n": NIGHT_N, "sn": SCALE_N,
            "d": [f"{d:%Y-%m-%d}" for d in T.index], "r": i10(T["r"]), "s": i10(T["scale"]),
            "h": i10(T["h"]), "l": i10(T["l"]), "w": i10(T["w"]), "we": [int(x) for x in T["we"]],
            "p": [i10(p) for p in T["p"]]}
