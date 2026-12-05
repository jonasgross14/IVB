"""Ereignisse je Session (Berührungen, Akzeptanz, Rücklauf, Szenario) und Status zu einer Uhrzeit.

Alles läuft auf Minuten-Matrizen (Sessions × Session-Minuten), damit die ganze Historie
in einem Rutsch und ohne Python-Schleife je Minute berechnet wird.

Zeit-Konvention: Ereigniszeit = Index der 1m-Kerze (Session-Minute m), in der das Ereignis
eintritt. Ein Ereignis ist zum Snapshot ``M`` bekannt, wenn ``t < M`` (Kerzen 0 … M-1 sind fertig).
Akzeptanz wird mit der letzten Minute der K-ten 15m-Kerze datiert (Close dieser Kerze).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ScenarioParams, SessionParams
from .sessions import session_bounds, tag_session_minutes

SIDES = ("up", "dn")
EXT_LADDER = ("ext_avg", "std1", "std2", "std3")
TOUCH_LEVELS = ["ivb_mid", "prot_up", "prot_dn",
                *[f"{k}_{s}" for k in EXT_LADDER for s in SIDES],
                "pd_ivb_high", "pd_ivb_mid", "pd_ivb_low"]

SCENARIOS = {
    "A": "A · Rotation",
    "B": "B · Ausbruch mit Akzeptanz",
    "C": "C · Gescheiterter Ausbruch",
    "D": "D · Überdehnung (STD-2+)",
    "E": "E · Beide Seiten",
    "F": "F · Akzeptanz gescheitert",
    "G": "G · Unentschieden",
}
LADDER_NAMES = {0: "–", 1: "EXT AVG", 2: "STD-1", 3: "STD-2", 4: "STD-3"}
NA = -1  # "kein Ereignis" in Integer-Spalten


@dataclass
class Matrices:
    """Minuten-Matrizen (Zeilen = Sessions in ``index``, Spalten = Session-Minute)."""
    index: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    @property
    def length(self) -> int:
        return self.high.shape[1]

    def rows(self, days) -> "Matrices":
        pos = self.index.get_indexer(pd.DatetimeIndex(days))
        return Matrices(pd.DatetimeIndex(days), self.open[pos], self.high[pos], self.low[pos], self.close[pos])


def build_matrices(df1m: pd.DataFrame, sp: SessionParams, days: pd.DatetimeIndex | None = None) -> Matrices:
    """1m-Kerzen → Matrizen. Fehlende Minuten = NaN."""
    _, _, length = session_bounds(sp)
    t = tag_session_minutes(df1m, sp)
    idx = pd.DatetimeIndex(sorted(t["session"].unique())) if days is None else pd.DatetimeIndex(days)
    r = idx.get_indexer(t["session"])
    ok = r >= 0
    r, m = r[ok], t["m"].to_numpy()[ok]
    mats = []
    for col in ("open", "high", "low", "close"):
        a = np.full((len(idx), length), np.nan)
        a[r, m] = t[col].to_numpy()[ok]
        mats.append(a)
    return Matrices(idx, *mats)


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Index der ersten True-Spalte je Zeile, sonst NA."""
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1), NA)


def _last_true(mask: np.ndarray) -> np.ndarray:
    n = mask.shape[1]
    any_ = mask.any(axis=1)
    return np.where(any_, n - 1 - mask[:, ::-1].argmax(axis=1), NA)


def first_touch(mx: Matrices, level: np.ndarray, start: int) -> np.ndarray:
    """Erste Minute ab ``start``, in der der Preis das Level berührt.

    Berührung = Level liegt in der Spanne der Kerze, erweitert um den vorherigen Close
    (fängt Sprünge zwischen zwei Kerzen ab).
    """
    prev = np.concatenate([mx.close[:, :1], mx.close[:, :-1]], axis=1)
    lo = np.fmin(mx.low, prev)
    hi = np.fmax(mx.high, prev)
    lv = level.reshape(-1, 1)
    hit = (lo <= lv) & (hi >= lv)
    hit[:, :start] = False
    hit &= np.isfinite(lv)
    return _first_true(hit)


def _accept_time(close15: np.ndarray, level: np.ndarray, k: int, up: bool, ivb: int, tf: int) -> np.ndarray:
    beyond = close15 > level.reshape(-1, 1) if up else close15 < level.reshape(-1, 1)
    beyond &= np.isfinite(close15)
    n = beyond.shape[1]
    if n < k:
        return np.full(len(level), NA)
    c = np.cumsum(np.pad(beyond.astype(int), ((0, 0), (1, 0))), axis=1)
    run = (c[:, k:] - c[:, :-k]) == k          # Fenster endet bei 15m-Kerze j = k-1 …
    j = _first_true(run)
    return np.where(j >= 0, ivb + (j + k) * tf - 1, NA)


def session_events(mx: Matrices, lv: pd.DataFrame, sc: ScenarioParams, ivb_minutes: int = 15) -> pd.DataFrame:
    """Ereigniszeiten und Szenario je Session. ``lv`` muss die Level-Spalten für ``mx.index`` enthalten."""
    lv = lv.reindex(mx.index)
    n, length = mx.high.shape
    out = pd.DataFrame(index=mx.index)
    for col in TOUCH_LEVELS:
        out[f"t_{col}"] = first_touch(mx, lv[col].to_numpy(float), ivb_minutes) if col in lv else NA

    hi_ivb, lo_ivb = lv["ivb_high"].to_numpy(float), lv["ivb_low"].to_numpy(float)
    tf = sc.accept_tf_minutes
    n15 = (length - ivb_minutes) // tf
    cols15 = ivb_minutes + np.arange(1, n15 + 1) * tf - 1
    close15 = mx.close[:, cols15]
    out["t_acc_up"] = _accept_time(close15, lv["prot_up"].to_numpy(float), sc.accept_bars, True, ivb_minutes, tf)
    out["t_acc_dn"] = _accept_time(close15, lv["prot_dn"].to_numpy(float), sc.accept_bars, False, ivb_minutes, tf)

    # Ausbruch aus der IVB (Docht) und Closes innerhalb der IVB
    post = np.zeros(length, bool)
    post[ivb_minutes:] = True
    out["t_out_up"] = _first_true((mx.high > hi_ivb[:, None]) & post)
    out["t_out_dn"] = _first_true((mx.low < lo_ivb[:, None]) & post)
    inside = (mx.close <= hi_ivb[:, None]) & (mx.close >= lo_ivb[:, None]) & post
    out["t_last_in"] = _last_true(inside)          # letzte 1m-Close in der IVB

    # Rücklauf nach Akzeptanz
    def reentry_after(t: np.ndarray, side: str) -> np.ndarray:
        res = np.full(n, NA)
        if sc.reentry == "touch":
            edge = hi_ivb if side == "up" else lo_ivb
            m = (mx.low <= edge[:, None]) if side == "up" else (mx.high >= edge[:, None])
        elif sc.reentry == "close_15m":
            m = np.zeros_like(inside)
            m[:, cols15] = inside[:, cols15]
        else:
            m = inside
        cols = np.arange(length)[None, :]
        m = m & (cols > t[:, None]) & (t[:, None] >= 0)
        f = _first_true(m)
        res[:] = f
        return res

    out["t_ret_up"] = reentry_after(out["t_acc_up"].to_numpy(), "up")
    out["t_ret_dn"] = reentry_after(out["t_acc_dn"].to_numpy(), "dn")

    # C: nach PROT-Stich ein 15m-Close zurück in der IVB
    in15 = inside[:, cols15]
    for side in SIDES:
        tp = out[f"t_prot_{side}"].to_numpy()
        m = in15 & (cols15[None, :] > tp[:, None]) & (tp[:, None] >= 0)
        j = _first_true(m)
        out[f"t_back15_{side}"] = np.where(j >= 0, cols15[np.maximum(j, 0)], NA)

    # Extrem der Session nach IVB (für Backtest-Regel C)
    out["complete"] = lv["complete"].to_numpy(bool) if "complete" in lv else True
    out["scenario"] = classify(out)
    out["ext_level_up"] = _ladder_reached(out, "up", length)
    out["ext_level_dn"] = _ladder_reached(out, "dn", length)
    return out


def _ladder_reached(ev: pd.DataFrame, side: str, M: int) -> np.ndarray:
    lvl = np.zeros(len(ev), int)
    for i, k in enumerate(EXT_LADDER, start=1):
        t = ev[f"t_{k}_{side}"].to_numpy()
        lvl = np.where((t >= 0) & (t < M), i, lvl)
    return lvl


def classify(ev: pd.DataFrame) -> np.ndarray:
    """Szenario-Baum (Priorität von oben nach unten):

    E beide Seiten PROT berührt · A keine Seite · D Seite + STD-2 erreicht ·
    B Akzeptanz ohne Rücklauf · F Akzeptanz, danach Rücklauf ·
    C ohne Akzeptanz, 15m-Close zurück in der IVB · G sonst.
    """
    up = ev["t_prot_up"].to_numpy() >= 0
    dn = ev["t_prot_dn"].to_numpy() >= 0
    s = np.where(up, "up", "dn")

    def pick(col_up, col_dn):
        return np.where(up, ev[col_up].to_numpy(), ev[col_dn].to_numpy())

    std2 = pick("t_std2_up", "t_std2_dn") >= 0
    acc = pick("t_acc_up", "t_acc_dn") >= 0
    ret = pick("t_ret_up", "t_ret_dn") >= 0
    back = pick("t_back15_up", "t_back15_dn") >= 0
    del s
    return np.select(
        [up & dn, ~up & ~dn, std2, acc & ~ret, acc & ret, back],
        ["E", "A", "D", "B", "F", "C"], "G")


# --------------------------------------------------------------------------- Status zur Uhrzeit

def status_at(ev: pd.DataFrame, M: int) -> pd.DataFrame:
    """Status jeder Session nach ``M`` fertigen Session-Minuten (nur bis dahin bekannte Ereignisse)."""
    def known(col):
        t = ev[col].to_numpy()
        return (t >= 0) & (t < M)

    up, dn = known("t_prot_up"), known("t_prot_dn")
    side = np.select([up & dn, up, dn], ["beide", "oben", "unten"], "keine")
    acc_up, acc_dn = known("t_acc_up"), known("t_acc_dn")
    acc = np.where(side == "oben", acc_up, np.where(side == "unten", acc_dn, acc_up | acc_dn))
    lu, ld = _ladder_reached(ev, "up", M), _ladder_reached(ev, "dn", M)
    ladder = np.where(side == "oben", lu, np.where(side == "unten", ld, np.maximum(lu, ld)))
    return pd.DataFrame({"side": side, "acc": acc, "ladder": ladder}, index=ev.index)


def status_text(row) -> str:
    if row["side"] == "keine":
        return "PROT nicht gebrochen"
    s = {"oben": "PROT UP gebrochen", "unten": "PROT DN gebrochen", "beide": "PROT beidseitig gebrochen"}[row["side"]]
    s += " · Akzeptanz" if row["acc"] else " · keine Akzeptanz"
    if row["ladder"] > 0:
        s += f" · bis {LADDER_NAMES[int(row['ladder'])]}"
    return s


# --------------------------------------------------------------------------- Bedingte Quoten

OUTCOME_LEVELS = [("ext_avg", "EXT AVG"), ("std1", "STD-1"), ("std2", "STD-2")]


def conditional(ev: pd.DataFrame, M: int) -> dict:
    """Quoten über die Sessions in ``ev`` (bereits gefilterte Vergleichsfälle), Blick ab Minute M."""
    n = len(ev)
    res: dict = {"n": n}
    if n == 0:
        return res
    sc = ev["scenario"].value_counts()
    res["scenarios"] = {k: sc.get(k, 0) / n for k in SCENARIOS}
    for key, _ in OUTCOME_LEVELS:
        for side in SIDES:
            t = ev[f"t_{key}_{side}"].to_numpy()
            reached = t >= 0
            later = t >= M
            res[f"p_{key}_{side}"] = reached.mean()
            res[f"med_{key}_{side}"] = float(np.median(t[later] - M)) if later.any() else np.nan
    res["p_return"] = (ev["t_last_in"].to_numpy() >= M).mean()
    return res


def touch_probability(ev: pd.DataFrame, col: str, M: int) -> tuple[float, float, int]:
    """P(Level bis Session-Ende berührt), Median Minuten bis dahin (ab M), Fallzahl."""
    if len(ev) == 0 or f"t_{col}" not in ev:
        return np.nan, np.nan, 0
    t = ev[f"t_{col}"].to_numpy()
    later = t >= M
    return float((t >= 0).mean()), float(np.median(t[later] - M)) if later.any() else np.nan, len(ev)


def fan(mx: Matrices, lv: pd.DataFrame, days, M: int, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> pd.DataFrame | None:
    """Perzentile des weiteren Kursverlaufs (in IVB-Breiten, relativ zum Close bei M-1)."""
    if len(days) == 0 or M < 1 or M >= mx.length:
        return None
    sub = mx.rows(days)
    w = (lv.loc[days, "ivb_high"] - lv.loc[days, "ivb_low"]).to_numpy(float)[:, None]
    base = sub.close[:, M - 1:M]
    rel = (sub.close[:, M - 1:] - base) / w
    ok = np.isfinite(rel).all(axis=1)
    if ok.sum() < 5:
        return None
    q = np.nanquantile(rel[ok], qs, axis=0)
    return pd.DataFrame(q.T, columns=[f"q{int(x * 100)}" for x in qs], index=np.arange(M - 1, mx.length))
